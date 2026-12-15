#include "render/exposure.hpp"

#include <cassert>

Exposure::Exposure(frame::CreateMode mode) : bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
}

Exposure::Exposure(const Context& ctx, Bindless& bindless, UploadContext& upload)
    : bindless_(&bindless),
      histogram_(
          createBuffer(ctx, kExposureBinCount * sizeof(uint32_t), gfx::BufferUsage::Storage, MemKind::Device)),
      state_{createBuffer(ctx, sizeof(AutoExposureState), gfx::BufferUsage::Storage, MemKind::Device),
             createBuffer(ctx, sizeof(AutoExposureState), gfx::BufferUsage::Storage, MemKind::Device)} {
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, histogram_, histogramSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::AutoExposureState, state_[0], stateSlots_[0]);
    registerHeapBuffer(bindless_, BufferHeapKind::AutoExposureState, state_[1], stateSlots_[1]);
    const ShaderModule module = loadShader(ctx, "autoexposure");
    histogramPipeline_ = createComputePipeline(ctx, bindless, module, "genHistogram", false);
    averagePipeline_ = createComputePipeline(ctx, bindless, module, "averageExposure", false);
    upload.immediateSubmit([&](gfx::CommandEncoder& cmd) {
        cmd.fillBuffer(histogram_, 0, gfx::kWholeSize, 0);
        for (const Buffer& s : state_) {
            cmd.fillBuffer(s, 0, gfx::kWholeSize, 0);
        }
    });
}

void Exposure::record(rg::RenderGraph& graph, rg::TextureHandle hdr, rg::TextureHandle visbuffer,
                      rg::BufferHandle histogram, rg::BufferHandle previousState, rg::BufferHandle currentState,
                      const float dt, DeviceRef<GlobalData> globals) {
    ExposurePush push{};
    push.globals = {globals};
    push.hdr_slot = 0;  // filled from PassContext
    push.dt = dt;
    push.speed = kExposureAdaptSpeed;
    push.visbuffer_slot = 0;  // filled from PassContext (the visbuffer is a transient)

    constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
    constexpr gfx::Access kRw = gfx::Access::ShaderStorageRead | gfx::Access::ShaderStorageWrite;
    const auto bind = [this](gfx::CommandEncoder& cmd, const ExposurePush& p, const Pipeline& pipeline) {
        cmd.bindBindless(gfx::BindPoint::Compute);
        cmd.bindPipeline(pipeline);
        cmd.pushConstants({reinterpret_cast<const std::byte*>(&p), sizeof(p)});
    };

    rg::PassUsageVisitor histUsages;
    histUsages.texture(hdr, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kColorAll);
    histUsages.texture(visbuffer, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kColorAll);
    histUsages.buffer(histogram, rg::UsageMode::ReadWrite, kCompute, kRw);
    graph.addPass("exposure_histogram", std::move(histUsages),
                  [this, bind, push, hdr, visbuffer, histogram](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                      ExposurePush p = push;
                      if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                          p.globals = {rt->exposure.globals};
                          p.dt = rt->exposure.dt;
                      }
                      p.histogram = histogramRef(ctx.bufferObject(histogram));
                      p.hdr_slot = ctx.sampledSlot(hdr);
                      p.visbuffer_slot = ctx.sampledSlot(visbuffer);
                      const gfx::Extent2D size = ctx.extent(hdr);
                      const uint32_t tile = EXPOSURE_GROUP_SIZE * 2U;
                      const uint32_t groupsX = (size.width + tile - 1U) / tile;
                      const uint32_t groupsY = (size.height + tile - 1U) / tile;
                      bind(cmd, p, histogramPipeline_);
                      cmd.dispatch(groupsX, groupsY, 1);
                  },
                  {.sideEffect = true});

    rg::PassUsageVisitor avgUsages;
    avgUsages.buffer(histogram, rg::UsageMode::ReadWrite, kCompute, kRw);
    avgUsages.buffer(previousState, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
    avgUsages.buffer(currentState, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite);
    graph.addPass("exposure_average", std::move(avgUsages),
                  [this, bind, push, histogram, previousState, currentState](gfx::CommandEncoder& cmd,
                                                                            const rg::PassContext& ctx) {
                      ExposurePush p = push;
                      if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                          p.globals = {rt->exposure.globals};
                          p.dt = rt->exposure.dt;
                      }
                      p.histogram = histogramRef(ctx.bufferObject(histogram));
                      p.previous = stateRef(ctx.bufferObject(previousState));
                      p.current = stateRef(ctx.bufferObject(currentState));
                      bind(cmd, p, averagePipeline_);
                      cmd.dispatch(1, 1, 1);
                  },
                  {.sideEffect = true});
}
