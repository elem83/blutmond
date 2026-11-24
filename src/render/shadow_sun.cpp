#include "render/shadow_sun.hpp"

#include "frame/scene_keys.hpp"


#include "gfx/pipelines.hpp"
#include "shared/shading.inl"

#include <algorithm>
#include <cassert>
#include <string>

namespace {

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

}  // namespace

ShadowSun::ShadowSun(const Context& ctx, Bindless& bindless, VkExtent2D extent, uint32_t scale, ShadowMode mode)
    : ctx_(&ctx), bindless_(&bindless), scale_(std::clamp(scale, 1U, 2U)), mode_(mode) {
    const vkw::ShaderModule module = loadShader(ctx, "shadow_sun");
    if (mode_ == ShadowMode::Spatial) {
        trace_ = createComputePipeline(ctx, bindless, module.get(), "shadowTraceSpatial", false);
        blur_ = createComputePipeline(ctx, bindless, module.get(), "shadowBlur", false);
    } else {
        trace_ = createComputePipeline(ctx, bindless, module.get(), "shadowTrace", false);
        temporal_ = createComputePipeline(ctx, bindless, module.get(), "shadowTemporal", false);
        atrous_ = createComputePipeline(ctx, bindless, module.get(), "shadowAtrous", false);
    }
    createTargets(extent);
}

ShadowSun::ShadowSun(frame::CreateMode mode, VkExtent2D extent, uint32_t scale, ShadowMode shadowMode)
    : ctx_(nullptr), bindless_(nullptr), scale_(std::clamp(scale, 1U, 2U)), mode_(shadowMode) {
    assert(mode == frame::CreateMode::Declare);
    const VkExtent2D size = shadowExtent(extent, scale_);
    raw_.image.desc = {.format = kShadowRawFormat,
                       .extent = {.width = size.width, .height = size.height, .depth = 1},
                       .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    filtered_[0].image.desc = raw_.image.desc;
    filtered_[0].image.desc.format = kShadowAccumFormat;
    filtered_[1].image.desc = filtered_[0].image.desc;
    if (mode_ == ShadowMode::Spatial) {
        const VkExtent2D flagExtent{.width = (size.width + 7U) / 8U, .height = (size.height + 7U) / 8U};
        flags_.image.desc = {.format = kShadowFlagFormat,
                             .extent = {.width = flagExtent.width, .height = flagExtent.height, .depth = 1},
                             .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    } else {
        for (Target& t : history_) {
            t.image.desc = filtered_[0].image.desc;
        }
    }
}

ShadowSun::~ShadowSun() {
    if (bindless_ != nullptr) {  // declare mode owns no slots
        releaseSlots();
    }
}

void ShadowSun::createTargets(VkExtent2D fullExtent) {
    const VkExtent2D extent = shadowExtent(fullExtent, scale_);
    const auto make = [&](Target& t, VkFormat format) {
        t.image = createImage(*ctx_, {.format = format,
                                      .extent = {.width = extent.width, .height = extent.height, .depth = 1},
                                      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
        t.storage = bindless_->addStorage(t.image.view.get()).value_or(0);
        t.sampled = bindless_->addSampled(t.image.view.get()).value_or(0);
    };
    make(raw_, kShadowRawFormat);
    if (mode_ == ShadowMode::Spatial) {
        // One flag per 8 x 8 texels (the trace group): the extent of this image is the group grid.
        const VkExtent2D flagExtent{.width = (extent.width + 7U) / 8U, .height = (extent.height + 7U) / 8U};
        flags_.image = createImage(
            *ctx_,
            {.format = kShadowFlagFormat,
             .extent = {.width = flagExtent.width, .height = flagExtent.height, .depth = 1},
             .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
        flags_.storage = bindless_->addStorage(flags_.image.view.get()).value_or(0);
        flags_.sampled = bindless_->addSampled(flags_.image.view.get()).value_or(0);
    }
    if (mode_ == ShadowMode::Temporal) {
        for (Target& t : history_) {
            make(t, kShadowAccumFormat);
        }
    }
    for (uint32_t i = 0; i < filteredCount(); ++i) {
        make(filtered_[i], kShadowAccumFormat);
    }
    use_ = {};
    finalImage_ = &filtered_[0].image;
}

void ShadowSun::releaseSlots() {
    const auto release = [&](Target& t) {
        if (t.sampled == 0 && t.storage == 0) {
            return;  // never created (the history images of the spatial mode)
        }
        bindless_->removeStorage(t.storage);
        bindless_->remove(t.sampled);
        t.storage = 0;
        t.sampled = 0;
    };
    release(raw_);
    release(flags_);
    for (Target& t : history_) {
        release(t);
    }
    for (Target& t : filtered_) {
        release(t);
    }
}

void ShadowSun::resize(VkExtent2D extent) {
    releaseSlots();
    createTargets(extent);
}

auto ShadowSun::record(rg::RenderGraph& graph, const ShadowRgInputs& in, VkDeviceAddress globals,
                       uint32_t filterIterations, const std::function<void(uint32_t)>& stageDone) -> rg::TextureHandle {
    filterIterations = std::min(filterIterations, 8U);
    const rg::TextureHandle depth = in.depth;
    ShadowPush base{};
    base.globals = {globals};
    base.scale = scale_;

    const auto sampledReadT = [](rg::PassUsageVisitor& u, rg::TextureHandle h, VkImageSubresourceRange range) {
        u.texture(h, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
    };
    const auto storageWriteT = [](rg::PassUsageVisitor& u, rg::TextureHandle h) {
        u.texture(h, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
                  kColorAll);
    };
    const auto tlasReadB = [](rg::PassUsageVisitor& u, rg::BufferHandle h) {
        u.buffer(h, rg::UsageMode::Read, kCompute, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    };
    const VkExtent3D size = raw_.image.desc.extent;
    const uint32_t groupsX = (size.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (size.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    enum class PassKind : uint8_t { Trace, BlurH, BlurV, TemporalTrace, Temporal, Atrous };
    const auto addPass = [this, &graph, groupsX, groupsY, normal = in.normal, velocity = in.velocity,
                          targets = in.targets, depth](const char* name, rg::PassUsageVisitor usages,
                                                const ShadowPush& push, vkw::Pipeline& pipe, PassKind kind,
                                                const uint32_t iteration = 0) {
        const VkPipeline pipeline = pipe.get();
        graph.addPass(name, std::move(usages),
                      [this, push, groupsX, groupsY, pipeline, normal, velocity, targets, depth, kind,
                       iteration](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          ShadowPush pc = push;
                          const frame::FrameRuntime* rt0 = ctx.frame<frame::FrameRuntime>();
                          const frame::FrameRuntime* rt = rt0;
                          pc.depth_slot = ctx.sampledSlot(depth);
                          switch (kind) {
                              case PassKind::Trace:
                                  pc.out_slot = ctx.storageSlot(targets.raw);
                                  pc.flags_storage_slot = ctx.storageSlot(targets.flags);
                                  break;
                              case PassKind::BlurH:
                                  pc.in_slot = ctx.sampledSlot(targets.raw);
                                  pc.out_slot = ctx.storageSlot(targets.filtered[1]);
                                  pc.flags_sampled_slot = ctx.sampledSlot(targets.flags);
                                  break;
                              case PassKind::BlurV:
                                  pc.in_slot = ctx.sampledSlot(targets.filtered[1]);
                                  pc.out_slot = ctx.storageSlot(targets.filtered[0]);
                                  pc.flags_sampled_slot = ctx.sampledSlot(targets.flags);
                                  break;
                              case PassKind::TemporalTrace:
                                  pc.out_slot = ctx.storageSlot(targets.raw);
                                  pc.history_slot = ctx.sampledSlot(targets.history.read);
                                  break;
                              case PassKind::Temporal:
                                  pc.in_slot = ctx.sampledSlot(targets.raw);
                                  pc.history_slot = ctx.sampledSlot(targets.history.read);
                                  pc.out_slot = ctx.storageSlot(targets.history.write);
                                  break;
                              case PassKind::Atrous:
                                  pc.in_slot = iteration == 0U
                                                   ? ctx.sampledSlot(targets.history.write)
                                                   : ctx.sampledSlot(targets.filtered[(iteration - 1U) & 1U]);
                                  pc.out_slot = ctx.storageSlot(targets.filtered[iteration & 1U]);
                                  break;
                          }
                          if (rt != nullptr) {
                              pc.globals = {rt->shadow.globals};
                              pc.scale = rt->shadow.scale;
                              const frame::FrameResources* resources = rt->sceneResources;
                              if (resources != nullptr && resources->contains(frame::scene_keys::kShadowHistory) &&
                                  resources->historyValid(frame::scene_keys::kShadowHistory)) {
                                  pc.flags |= SHADOW_PUSH_HISTORY_VALID;
                              } else {
                                  pc.flags &= ~SHADOW_PUSH_HISTORY_VALID;
                              }
                          }
                          pc.normal_slot = ctx.sampledSlot(normal);
                          pc.velocity_slot = ctx.sampledSlot(velocity);
                          const VkDescriptorSet set = bindless_->set();
                          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1,
                                                  &set, 0, nullptr);
                          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                          vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(pc),
                                             &pc);
                          vkCmdDispatch(cmd, groupsX, groupsY, 1);
                      });
    };

    if (mode_ == ShadowMode::Spatial) {
        ShadowPush push = base;
        {
            rg::PassUsageVisitor u;
            sampledReadT(u, in.depth, kDepthAll);
            sampledReadT(u, in.normal, kColorAll);
            tlasReadB(u, in.tlas);
            storageWriteT(u, in.targets.raw);
            storageWriteT(u, in.targets.flags);
            addPass("shadow_trace", std::move(u), push, trace_, PassKind::Trace);
        }
        if (stageDone) {
            stageDone(0);
            stageDone(1);
        }
        ShadowPush blurH = base;
        blurH.iteration = 0;
        {
            rg::PassUsageVisitor u;
            sampledReadT(u, in.targets.raw, kColorAll);
            sampledReadT(u, in.depth, kDepthAll);
            sampledReadT(u, in.normal, kColorAll);
            sampledReadT(u, in.targets.flags, kColorAll);
            storageWriteT(u, in.targets.filtered[1]);
            addPass("shadow_blur_h", std::move(u), blurH, blur_, PassKind::BlurH);
        }
        ShadowPush blurV = base;
        blurV.iteration = 1;
        {
            rg::PassUsageVisitor u;
            sampledReadT(u, in.targets.filtered[1], kColorAll);
            sampledReadT(u, in.normal, kColorAll);
            sampledReadT(u, in.targets.flags, kColorAll);
            storageWriteT(u, in.targets.filtered[0]);
            addPass("shadow_blur_v", std::move(u), blurV, blur_, PassKind::BlurV);
        }
        if (stageDone) {
            stageDone(2);
        }
        use_ = {.valid = true, .res = 0, .sampledSlot = filtered_[0].sampled, .scale = scale_};
        finalImage_ = &filtered_[0].image;
        return in.targets.filtered[0];
    }

    {
        ShadowPush push = base;
        rg::PassUsageVisitor u;
        sampledReadT(u, in.depth, kDepthAll);
        sampledReadT(u, in.normal, kColorAll);
        sampledReadT(u, in.velocity, kColorAll);
        sampledReadT(u, in.targets.history.read, kColorAll);
        tlasReadB(u, in.tlas);
        storageWriteT(u, in.targets.raw);
        addPass("shadow_trace", std::move(u), push, trace_, PassKind::TemporalTrace);
    }
    if (stageDone) {
        stageDone(0);
    }
    {
        ShadowPush push = base;
        rg::PassUsageVisitor u;
        sampledReadT(u, in.targets.raw, kColorAll);
        sampledReadT(u, in.targets.history.read, kColorAll);
        sampledReadT(u, in.velocity, kColorAll);
        sampledReadT(u, in.depth, kDepthAll);
        storageWriteT(u, in.targets.history.write);
        addPass("shadow_temporal", std::move(u), push, temporal_, PassKind::Temporal);
    }
    if (stageDone) {
        stageDone(1);
    }
    rg::TextureHandle source = in.targets.history.write;
    uint32_t finalIndex = 0;
    for (uint32_t i = 0; i < filterIterations; ++i) {
        const uint32_t dst = i & 1U;
        ShadowPush push = base;
        push.step = 1U << i;
        push.iteration = i;
        rg::PassUsageVisitor u;
        sampledReadT(u, source, kColorAll);
        sampledReadT(u, in.normal, kColorAll);
        storageWriteT(u, in.targets.filtered[dst]);
        const std::string name = "shadow_atrous" + std::to_string(i);
        addPass(name.c_str(), std::move(u), push, atrous_, PassKind::Atrous, i);
        source = in.targets.filtered[dst];
        finalIndex = dst;
    }
    if (stageDone) {
        stageDone(2);
    }
    use_ = {.valid = true, .res = 0, .sampledSlot = filtered_[finalIndex].sampled, .scale = scale_};
    finalImage_ = &filtered_[finalIndex].image;
    return source;
}
