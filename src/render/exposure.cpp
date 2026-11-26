#include "render/exposure.hpp"

#include <cassert>

Exposure::Exposure(frame::CreateMode mode) : bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
}

Exposure::Exposure(const Context& ctx, Bindless& bindless, UploadContext& upload)
    : bindless_(&bindless),
      histogram_(
          createBuffer(ctx, kExposureBinCount * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device)),
      state_{createBuffer(ctx, sizeof(AutoExposureState), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device),
             createBuffer(ctx, sizeof(AutoExposureState), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device)} {
    const vkw::ShaderModule module = loadShader(ctx, "autoexposure");
    histogramPipeline_ = createComputePipeline(ctx, bindless, module.get(), "genHistogram", false);
    averagePipeline_ = createComputePipeline(ctx, bindless, module.get(), "averageExposure", false);
    upload.immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, histogram_.handle(), 0, VK_WHOLE_SIZE, 0);
        for (const Buffer& s : state_) {
            vkCmdFillBuffer(cmd, s.handle(), 0, VK_WHOLE_SIZE, 0);
        }
    });
}

void Exposure::record(rg::RenderGraph& graph, rg::TextureHandle hdr, rg::TextureHandle visbuffer,
                      rg::BufferHandle histogram, rg::BufferHandle previousState, rg::BufferHandle currentState,
                      const float dt, VkDeviceAddress globals) {
    ExposurePush push{};
    push.globals = {globals};
    push.hdr_slot = 0;  // filled from PassContext
    push.dt = dt;
    push.speed = kExposureAdaptSpeed;
    push.visbuffer_slot = 0;  // filled from PassContext (the visbuffer is a transient)

    constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    constexpr VkAccessFlags2 kRw = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    const auto bind = [this](VkCommandBuffer cmd, const ExposurePush& p, VkPipeline pipeline) {
        const VkDescriptorSet set = bindless_->set();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1, &set, 0,
                                nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(p), &p);
    };

    rg::PassUsageVisitor histUsages;
    histUsages.texture(hdr, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    histUsages.texture(visbuffer, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    histUsages.buffer(histogram, rg::UsageMode::ReadWrite, kCompute, kRw);
    graph.addPass("exposure_histogram", std::move(histUsages),
                  [this, bind, push, hdr, visbuffer, histogram](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                      ExposurePush p = push;
                      if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                          p.globals = {rt->exposure.globals};
                          p.dt = rt->exposure.dt;
                      }
                      p.histogram = {ctx.bufferAddress(histogram)};
                      p.hdr_slot = ctx.sampledSlot(hdr);
                      p.visbuffer_slot = ctx.sampledSlot(visbuffer);
                      const VkExtent2D size = ctx.extent(hdr);
                      const uint32_t tile = EXPOSURE_GROUP_SIZE * 2U;
                      const uint32_t groupsX = (size.width + tile - 1U) / tile;
                      const uint32_t groupsY = (size.height + tile - 1U) / tile;
                      bind(cmd, p, histogramPipeline_.get());
                      vkCmdDispatch(cmd, groupsX, groupsY, 1);
                  },
                  {.sideEffect = true});

    rg::PassUsageVisitor avgUsages;
    avgUsages.buffer(histogram, rg::UsageMode::ReadWrite, kCompute, kRw);
    avgUsages.buffer(previousState, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    avgUsages.buffer(currentState, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    graph.addPass("exposure_average", std::move(avgUsages),
                  [this, bind, push, histogram, previousState, currentState](VkCommandBuffer cmd,
                                                                            const rg::PassContext& ctx) {
                      ExposurePush p = push;
                      if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                          p.globals = {rt->exposure.globals};
                          p.dt = rt->exposure.dt;
                      }
                      p.histogram = {ctx.bufferAddress(histogram)};
                      p.previous = {ctx.bufferAddress(previousState)};
                      p.current = {ctx.bufferAddress(currentState)};
                      bind(cmd, p, averagePipeline_.get());
                      vkCmdDispatch(cmd, 1, 1, 1);
                  },
                  {.sideEffect = true});
}
