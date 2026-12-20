#include "render/reflection.hpp"

#include "frame/view_keys.hpp"
#include "render/shader_system.hpp"
#include "gfx/pipelines.hpp"
#include "shared/reflection.inl"
#include "shared/shading.inl"

#include <algorithm>
#include <cassert>
#include <string>

namespace {

constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;

}  // namespace

Reflection::Reflection(frame::CreateMode mode, gfx::Extent2D extent, uint32_t scale)
    : ctx_(nullptr), bindless_(nullptr), scale_(std::clamp(scale, 1U, 2U)), renderExtent_(extent) {
    assert(mode == frame::CreateMode::Declare);
}

Reflection::Reflection(const Context& ctx, Bindless& bindless, gfx::Extent2D extent, uint32_t scale)
    : ctx_(&ctx), bindless_(&bindless), scale_(std::clamp(scale, 1U, 2U)), renderExtent_(extent) {
    const ShaderModule module = loadShader(ctx, "reflection");
    trace_ = createComputePipeline(ctx, bindless, module, "reflectionTrace", false);
    temporal_ = createComputePipeline(ctx, bindless, module, "reflectionTemporal", false);
    spatial_ = createComputePipeline(ctx, bindless, module, "reflectionSpatial", false);
    upsample_ = createComputePipeline(ctx, bindless, module, "reflectionUpsample", false);
    const SamplerDesc sci{
                                  .magFilter = gfx::Filter::Linear,
                                  .minFilter = gfx::Filter::Linear,
                                  .mipmapMode = gfx::MipmapMode::Nearest,
                                  .addressU = gfx::AddressMode::ClampToEdge,
                                  .addressV = gfx::AddressMode::ClampToEdge,
                                  .addressW = gfx::AddressMode::ClampToEdge,
                                  .maxLod = 0.0F};
    sampler_ = createSampler(ctx, sci);
    samplerSlot_ = bindless.addSampler(sampler_);
    createImages(extent);
}

Reflection::~Reflection() {
    if (bindless_ != nullptr) {
        releaseSlots();
    }
}

void Reflection::createImages(gfx::Extent2D extent) {
    renderExtent_ = extent;
    const gfx::Extent2D working = workingExtent();
    for (uint32_t i = 0; i < 2; ++i) {
        history_[i] = createImage(*ctx_, {.format = kReflectionFormat,
                                          .extent = {.width = working.width, .height = working.height, .depth = 1},
                                          .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled |
                                                   gfx::ImageUsage::TransferSrc});
        historySampled_[i] = bindless_->addSampled(history_[i].view).value_or(0);
        historyStorage_[i] = bindless_->addStorage(history_[i].view).value_or(0);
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

void Reflection::resize(gfx::Extent2D extent) {
    releaseSlots();
    createImages(extent);
}

auto Reflection::setMaterialShader(const Context& ctx, Bindless& bindless, const ShaderModule& module,
                                   const ShaderEffect* effect) -> bool {
    if (!module) {
        return false;
    }
    Pipeline pipeline = createComputePipeline(ctx, bindless, module, "reflectionTrace", false);
    if (!pipeline) {
        return false;
    }
    traceCustom_ = std::move(pipeline);
    artistEffect_ = effect;
    return true;
}

void Reflection::clearMaterialShader() {
    traceCustom_ = {};
    artistEffect_ = nullptr;
}

auto Reflection::historyDesc() const -> rg::TextureDesc {
    const gfx::Extent2D work = workingExtent();
    return rg::TextureDesc{
        .size = rg::SizeSpec::absolute(work.width, work.height),
        .format = kReflectionFormat,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
    };
}

auto Reflection::resourceSlot(const uint32_t index) const -> frame::ResourceSlot {
    const uint32_t i = index % 2U;
    return {.image = &history_[i],
            .view = history_[i].view,
            .sampledSlot = historySampled_[i],
            .storageSlot = historyStorage_[i]};
}

auto Reflection::rawDesc() const -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::divided(scale_),
        .format = kReflectionFormat,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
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
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
    };
}

auto Reflection::record(rg::RenderGraph& graph, const ReflectionRgInputs& in, const ReflectionSettings& settings,
                        const frame::HistoryFrame history, DeviceRef<GlobalData> globals) -> rg::TextureHandle {
    const gfx::Extent2D work = workingExtent();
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
    if (artistEffect_ != nullptr) {
        base.artist_params_slot = artistEffect_->paramSlot();
        base.artist_params_offset = artistEffect_->paramOffsetFloats();
        base.artist_sampler_slot = artistEffect_->artistSamplerSlot();
    }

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
    const auto addDispatch = [&](const char* name, rg::PassUsageVisitor usages, Pipeline& pipeline,
                                 uint32_t dx, uint32_t dy, const auto& makePush) {
        g.addPass(name, std::move(usages),
                  [this, pipe = pipeline, dx, dy, makePush](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                      const ReflectionPush push = makePush(ctx);
                      cmd.bindBindless(gfx::BindPoint::Compute);
                      cmd.bindPipeline(pipe);
                      cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
                      cmd.dispatch(dx, dy, 1);
                  });
    };
    const auto sampled = [](rg::PassUsageVisitor& usages, rg::TextureHandle handle) {
        usages.texture(handle, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kColorAll);
    };
    const auto storage = [](rg::PassUsageVisitor& usages, rg::TextureHandle handle) {
        usages.texture(handle, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                       gfx::ImageState::General, kColorAll);
    };

    // Raw trace / SSR.
    {
        rg::PassUsageVisitor usages;
        sampled(usages, in.visbuffer);
        sampled(usages, in.depth);
        sampled(usages, in.velocity);
        usages.buffer(in.meshlets, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
        if (in.ao) {
            sampled(usages, *in.ao);
        }
        if (in.taaRead) {
            sampled(usages, *in.taaRead);
        }
        storage(usages, raw);
        addDispatch("reflection_trace", std::move(usages), artistEffect_ != nullptr ? traceCustom_ : trace_, groupsX, groupsY,
                    [runtimePush, in, raw, settings, taa = in.taaRead](const rg::PassContext& ctx) {
                        ReflectionPush push = runtimePush(ctx);
                        push.head = in.meshletHead;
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
