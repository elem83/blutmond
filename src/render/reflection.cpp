#include "render/reflection.hpp"

#include "frame/view_keys.hpp"
#include "gfx/pipelines.hpp"
#include "shared/reflection.inl"
#include "shared/shading.inl"

#include <algorithm>
#include <cassert>
#include <string>

namespace {

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

}  // namespace

Reflection::Reflection(frame::CreateMode mode, VkExtent2D extent, uint32_t scale)
    : ctx_(nullptr), bindless_(nullptr), scale_(std::clamp(scale, 1U, 2U)), renderExtent_(extent) {
    assert(mode == frame::CreateMode::Declare);
}

Reflection::Reflection(const Context& ctx, Bindless& bindless, VkExtent2D extent, uint32_t scale)
    : ctx_(&ctx), bindless_(&bindless), scale_(std::clamp(scale, 1U, 2U)), renderExtent_(extent) {
    const vkw::ShaderModule module = loadShader(ctx, "reflection");
    trace_ = createComputePipeline(ctx, bindless, module.get(), "reflectionTrace", false);
    temporal_ = createComputePipeline(ctx, bindless, module.get(), "reflectionTemporal", false);
    spatial_ = createComputePipeline(ctx, bindless, module.get(), "reflectionSpatial", false);
    upsample_ = createComputePipeline(ctx, bindless, module.get(), "reflectionUpsample", false);
    const VkSamplerCreateInfo sci{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                  .magFilter = VK_FILTER_LINEAR,
                                  .minFilter = VK_FILTER_LINEAR,
                                  .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                  .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .maxLod = 0.0F};
    sampler_ = vkw::create<vkw::Sampler>(ctx.device.get(), sci, vkCreateSampler);
    samplerSlot_ = bindless.addSampler(sampler_.get());
    createImages(extent);
}

Reflection::~Reflection() {
    if (bindless_ != nullptr) {
        releaseSlots();
    }
}

void Reflection::createImages(VkExtent2D extent) {
    renderExtent_ = extent;
    const VkExtent2D working = workingExtent();
    for (uint32_t i = 0; i < 2; ++i) {
        history_[i] = createImage(*ctx_, {.format = kReflectionFormat,
                                          .extent = {.width = working.width, .height = working.height, .depth = 1},
                                          .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
        historySampled_[i] = bindless_->addSampled(history_[i].view.get()).value_or(0);
        historyStorage_[i] = bindless_->addStorage(history_[i].view.get()).value_or(0);
    }
}

void Reflection::releaseSlots() {
    for (uint32_t i = 0; i < 2; ++i) {
        bindless_->remove(historySampled_[i]);
        bindless_->removeStorage(historyStorage_[i]);
        historySampled_[i] = 0;
        historyStorage_[i] = 0;
    }
}

void Reflection::resize(VkExtent2D extent) {
    releaseSlots();
    createImages(extent);
}

auto Reflection::historyDesc() const -> rg::TextureDesc {
    const VkExtent2D work = workingExtent();
    return rg::TextureDesc{
        .size = rg::SizeSpec::absolute(work.width, work.height),
        .format = kReflectionFormat,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
}

auto Reflection::resourceSlot(const uint32_t index) const -> frame::ResourceSlot {
    const uint32_t i = index % 2U;
    return {.image = history_[i].handle(),
            .view = history_[i].view.get(),
            .sampledSlot = historySampled_[i],
            .storageSlot = historyStorage_[i]};
}

auto Reflection::rawDesc() const -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::divided(scale_),
        .format = kReflectionFormat,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
}

auto Reflection::spatialDesc() const -> rg::TextureDesc {
    return rawDesc();
}

auto Reflection::outputDesc() const -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::relative(1.0F, 1.0F),
        .format = kReflectionFormat,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
}

auto Reflection::record(rg::RenderGraph& graph, const ReflectionRgInputs& in, const ReflectionSettings& settings,
                        const frame::HistoryFrame history, VkDeviceAddress globals) -> rg::TextureHandle {
    const VkExtent2D work = workingExtent();
    rg::RenderGraph& g = graph;
    const rg::TextureHandle raw = g.createTexture(rawDesc(), "reflection.raw");
    const rg::TextureHandle spatial0 = settings.denoise ? g.createTexture(spatialDesc(), "reflection.spatial0")
                                                       : rg::TextureHandle{};
    const rg::TextureHandle spatial1 = settings.denoise ? g.createTexture(spatialDesc(), "reflection.spatial1")
                                                       : rg::TextureHandle{};
    const rg::TextureHandle output = g.createTexture(outputDesc(), "reflection.output");

    ReflectionPush base{};
    base.globals = {globals};
    base.size_x = work.width;
    base.size_y = work.height;
    base.scale = scale_;
    base.max_steps = settings.maxSteps;
    base.roughness_cut = settings.roughnessCut;
    base.max_distance = std::max(settings.maxDistance, 1.0F);
    base.blend = settings.blend;
    base.ao_scale = 1;
    base.rays = std::clamp(settings.rays, 1U, 8U);
    base.sampler_slot = samplerSlot_;

    const uint32_t groupsX = (work.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (work.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;

    const auto runtimePush = [base](const rg::PassContext& ctx) {
        ReflectionPush push = base;
        if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
            push.globals = {rt->reflection.globals};
            push.ao_scale = rt->shading.aoScale;
        }
        return push;
    };
    const auto addDispatch = [&](const char* name, rg::PassUsageVisitor usages, vkw::Pipeline& pipeline,
                                 uint32_t dx, uint32_t dy, const auto& makePush) {
        g.addPass(name, std::move(usages),
                  [this, pipe = pipeline.get(), dx, dy, makePush](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                      const ReflectionPush push = makePush(ctx);
                      const VkDescriptorSet set = bindless_->set();
                      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1,
                                              &set, 0, nullptr);
                      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                      vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
                      vkCmdDispatch(cmd, dx, dy, 1);
                  });
    };
    const auto sampled = [](rg::PassUsageVisitor& usages, rg::TextureHandle handle) {
        usages.texture(handle, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    };
    const auto storage = [](rg::PassUsageVisitor& usages, rg::TextureHandle handle) {
        usages.texture(handle, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, kColorAll);
    };

    // Raw trace / SSR.
    {
        rg::PassUsageVisitor usages;
        sampled(usages, in.visbuffer);
        sampled(usages, in.depth);
        sampled(usages, in.velocity);
        usages.buffer(in.meshlets, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        if (in.ao) {
            sampled(usages, *in.ao);
        }
        if (in.taaRead) {
            sampled(usages, *in.taaRead);
        }
        storage(usages, raw);
        addDispatch("reflection_trace", std::move(usages), trace_, groupsX, groupsY,
                    [runtimePush, in, raw, settings, taa = in.taaRead](const rg::PassContext& ctx) {
                        ReflectionPush push = runtimePush(ctx);
                        push.head = {ctx.bufferAddress(in.meshlets)};
                        push.visbuffer_slot = ctx.sampledSlot(in.visbuffer);
                        push.depth_slot = ctx.sampledSlot(in.depth);
                        push.ao_slot = in.ao ? ctx.sampledSlot(*in.ao) : 0U;
                        push.color_slot = taa ? ctx.sampledSlot(*taa) : 0U;
                        push.out_slot = ctx.storageSlot(raw);
                        push.mode = REFLECTION_MODE_TRACE;
                        push.flags = settings.trace ? REFLECTION_FLAG_TRACE : 0U;
                        if (settings.dualLobe) {
                            push.flags |= REFLECTION_FLAG_DUAL_LOBE;
                        }
                        if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>();
                            rt != nullptr && rt->viewResources != nullptr) {
                            if (rt->viewResources->historyValid(frame::view_keys::kTaaHistory)) {
                                push.flags |= REFLECTION_FLAG_HISTORY_VALID;
                            }
                        }
                        return push;
                    });
    }

    rg::TextureHandle final = raw;
    if (settings.denoise) {
        // Temporal accumulation: raw -> history.write.
        {
            rg::PassUsageVisitor usages;
            sampled(usages, raw);
            sampled(usages, in.velocity);
            sampled(usages, history.read);
            storage(usages, history.write);
            addDispatch("reflection_temporal", std::move(usages), temporal_, groupsX, groupsY,
                        [runtimePush, raw, history, velocity = in.velocity](const rg::PassContext& ctx) {
                            ReflectionPush push = runtimePush(ctx);
                            push.src_slot = ctx.sampledSlot(raw);
                            push.velocity_slot = ctx.sampledSlot(velocity);
                            push.history_slot = ctx.sampledSlot(history.read);
                            push.out_slot = ctx.storageSlot(history.write);
                            push.mode = REFLECTION_MODE_TEMPORAL;
                            push.flags = 0U;
                            if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>();
                                rt != nullptr && rt->viewResources != nullptr &&
                                rt->viewResources->historyValid(frame::view_keys::kReflectionHistory)) {
                                push.flags |= REFLECTION_FLAG_HISTORY_VALID;
                            }
                            return push;
                        });
        }
        // Three a-trous passes: history.write -> spatial0 -> spatial1 -> spatial0.
        const std::array<rg::TextureHandle, 3> srcs{history.write, spatial0, spatial1};
        const std::array<rg::TextureHandle, 3> dsts{spatial0, spatial1, spatial0};
        for (uint32_t i = 0; i < 3; ++i) {
            const uint32_t step = 1U << i;
            rg::PassUsageVisitor usages;
            sampled(usages, srcs[i]);
            sampled(usages, in.depthHalf);
            sampled(usages, in.normalHalf);
            storage(usages, dsts[i]);
            const std::string name = "reflection_spatial" + std::to_string(i);
            addDispatch(name.c_str(), std::move(usages), spatial_, groupsX, groupsY,
                        [runtimePush, src = srcs[i], dst = dsts[i], in, step](const rg::PassContext& ctx) {
                            ReflectionPush push = runtimePush(ctx);
                            push.src_slot = ctx.sampledSlot(src);
                            push.depth_half_slot = ctx.sampledSlot(in.depthHalf);
                            push.normal_half_slot = ctx.sampledSlot(in.normalHalf);
                            push.out_slot = ctx.storageSlot(dst);
                            push.mode = REFLECTION_MODE_SPATIAL;
                            push.step = step;
                            return push;
                        });
            final = dsts[i];
        }
    }

    // Upsample to full resolution.
    {
        const uint32_t outX = (renderExtent_.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
        const uint32_t outY = (renderExtent_.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
        rg::PassUsageVisitor usages;
        sampled(usages, final);
        sampled(usages, in.depth);
        sampled(usages, in.normalHalf);
        storage(usages, output);
        addDispatch("reflection_upsample", std::move(usages), upsample_, outX, outY,
                    [runtimePush, final, output, in, this](const rg::PassContext& ctx) {
                        ReflectionPush push = runtimePush(ctx);
                        push.src_slot = ctx.sampledSlot(final);
                        push.depth_slot = ctx.sampledSlot(in.depth);
                        push.normal_half_slot = ctx.sampledSlot(in.normalHalf);
                        push.out_slot = ctx.storageSlot(output);
                        push.size_x = renderExtent_.width;
                        push.size_y = renderExtent_.height;
                        push.mode = REFLECTION_MODE_UPSAMPLE;
                        return push;
                    });
    }
    return output;
}
