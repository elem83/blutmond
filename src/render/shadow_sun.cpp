#include "render/shadow_sun.hpp"

#include "frame/scene_keys.hpp"


#include "gfx/pipelines.hpp"
#include "render/shader_system.hpp"
#include "shared/shading.inl"

#include <algorithm>
#include <cassert>
#include <string>

namespace {

constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;

}  // namespace

ShadowSun::ShadowSun(const Context& ctx, Bindless& bindless, gfx::Extent2D extent, uint32_t scale, ShadowMode mode)
    : ctx_(&ctx), bindless_(&bindless), scale_(std::clamp(scale, 1U, 2U)), mode_(mode) {
    const ShaderModule module = loadShader(ctx, "shadow_sun");
    if (mode_ == ShadowMode::Spatial) {
        trace_ = createComputePipeline(ctx, bindless, module, "shadowTraceSpatial", false);
        blur_ = createComputePipeline(ctx, bindless, module, "shadowBlur", false);
    } else {
        trace_ = createComputePipeline(ctx, bindless, module, "shadowTrace", false);
        temporal_ = createComputePipeline(ctx, bindless, module, "shadowTemporal", false);
        atrous_ = createComputePipeline(ctx, bindless, module, "shadowAtrous", false);
    }
    createTargets(extent);
}

ShadowSun::ShadowSun(frame::CreateMode mode, gfx::Extent2D extent, uint32_t scale, ShadowMode shadowMode)
    : ctx_(nullptr), bindless_(nullptr), scale_(std::clamp(scale, 1U, 2U)), mode_(shadowMode) {
    assert(mode == frame::CreateMode::Declare);
    const gfx::Extent2D size = shadowExtent(extent, scale_);
    raw_.image.desc = {.format = kShadowRawFormat,
                       .extent = {.width = size.width, .height = size.height, .depth = 1},
                       .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled |
                                gfx::ImageUsage::TransferSrc};
    filtered_[0].image.desc = raw_.image.desc;
    filtered_[0].image.desc.format = kShadowAccumFormat;
    filtered_[1].image.desc = filtered_[0].image.desc;
    if (mode_ == ShadowMode::Spatial) {
        const gfx::Extent2D flagExtent{.width = (size.width + 7U) / 8U, .height = (size.height + 7U) / 8U};
        flags_.image.desc = {.format = kShadowFlagFormat,
                             .extent = {.width = flagExtent.width, .height = flagExtent.height, .depth = 1},
                             .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled |
                                      gfx::ImageUsage::TransferSrc};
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

void ShadowSun::createTargets(gfx::Extent2D fullExtent) {
    const gfx::Extent2D extent = shadowExtent(fullExtent, scale_);
    const auto make = [&](Target& t, gfx::Format format) {
        t.image = createImage(*ctx_, {.format = format,
                                      .extent = {.width = extent.width, .height = extent.height, .depth = 1},
                                      .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled |
                                               gfx::ImageUsage::TransferSrc});
        t.storage = bindless_->addStorage(t.image.view).value_or(0);
        t.sampled = bindless_->addSampled(t.image.view).value_or(0);
    };
    make(raw_, kShadowRawFormat);
    if (mode_ == ShadowMode::Spatial) {
        // One flag per 8 x 8 texels (the trace group): the extent of this image is the group grid.
        const gfx::Extent2D flagExtent{.width = (extent.width + 7U) / 8U, .height = (extent.height + 7U) / 8U};
        flags_.image = createImage(
            *ctx_,
            {.format = kShadowFlagFormat,
             .extent = {.width = flagExtent.width, .height = flagExtent.height, .depth = 1},
             .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc});
        flags_.storage = bindless_->addStorage(flags_.image.view).value_or(0);
        flags_.sampled = bindless_->addSampled(flags_.image.view).value_or(0);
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

void ShadowSun::resize(gfx::Extent2D extent) {
    releaseSlots();
    createTargets(extent);
}

auto ShadowSun::setMaterialShader(const Context& ctx, Bindless& bindless, const ShaderModule& module,
                                  const ShaderEffect* effect) -> bool {
    if (!module) {
        return false;
    }
    Pipeline pipeline =
        mode_ == ShadowMode::Spatial
            ? createComputePipeline(ctx, bindless, module, "shadowTraceSpatial", false)
            : createComputePipeline(ctx, bindless, module, "shadowTrace", false);
    if (!pipeline) {
        return false;
    }
    traceCustom_ = std::move(pipeline);
    artistEffect_ = effect;
    return true;
}

void ShadowSun::clearMaterialShader() {
    traceCustom_ = {};
    artistEffect_ = nullptr;
}

auto ShadowSun::record(rg::RenderGraph& graph, const ShadowRgInputs& in, DeviceRef<GlobalData> globals,
                       uint32_t filterIterations, const std::function<void(uint32_t)>& stageDone) -> rg::TextureHandle {
    filterIterations = std::min(filterIterations, 8U);
    const rg::TextureHandle depth = in.depth;
    ShadowPush base{};
    base.globals = {globals};
    base.scale = scale_;
    if (artistEffect_ != nullptr) {
        base.artist_params_slot = artistEffect_->paramSlot();
        base.artist_params_offset = artistEffect_->paramOffsetFloats();
        base.artist_sampler_slot = artistEffect_->artistSamplerSlot();
    }

    const auto sampledReadT = [](rg::PassUsageVisitor& u, rg::TextureHandle h, gfx::SubresourceRange range) {
        u.texture(h, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                  gfx::ImageState::ShaderReadOnly, range);
    };
    const auto storageWriteT = [](rg::PassUsageVisitor& u, rg::TextureHandle h) {
        u.texture(h, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite, gfx::ImageState::General,
                  kColorAll);
    };
    const auto tlasReadB = [](rg::PassUsageVisitor& u, rg::BufferHandle h) {
        u.buffer(h, rg::UsageMode::Read, kCompute, gfx::Access::AccelerationStructureRead);
    };
    const gfx::Extent3D size = raw_.image.desc.extent;
    const uint32_t groupsX = (size.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (size.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    enum class PassKind : uint8_t { Trace, BlurH, BlurV, TemporalTrace, Temporal, Atrous };
    const auto addPass = [this, &graph, groupsX, groupsY, normal = in.normal, velocity = in.velocity,
                          targets = in.targets, depth](const char* name, rg::PassUsageVisitor usages,
                                                const ShadowPush& push, Pipeline& pipe, PassKind kind,
                                                const uint32_t iteration = 0) {
        const Pipeline& pipeline = pipe;
        graph.addPass(name, std::move(usages),
                      [this, push, groupsX, groupsY, pipeline, normal, velocity, targets, depth, kind,
                       iteration](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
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
                          cmd.bindBindless(gfx::BindPoint::Compute);
                          cmd.bindPipeline(pipeline);
                          cmd.pushConstants({reinterpret_cast<const std::byte*>(&pc), sizeof(pc)});
                          cmd.dispatch(groupsX, groupsY, 1);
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
            addPass("shadow_trace", std::move(u), push, artistEffect_ != nullptr ? traceCustom_ : trace_, PassKind::Trace);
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
        addPass("shadow_trace", std::move(u), push, artistEffect_ != nullptr ? traceCustom_ : trace_, PassKind::TemporalTrace);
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
