#include "render/lights.hpp"

#include <cmath>
#include <cstring>

#include "render/globals.hpp"

#include <algorithm>
#include <cassert>
#include <print>

using vkw::chk;

namespace {

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkAccessFlags2 kWrite = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

constexpr uint32_t kGroupsX = MASK_CELLS_X / 64;
constexpr uint32_t kGroupsY = MASK_CELLS_Y;
constexpr uint32_t kGroupsZ = MASK_SLICES;

}  // namespace

LightsPool::LightsPool(frame::CreateMode mode) {
    assert(mode == frame::CreateMode::Declare);
}

LightsPool::LightsPool(const Context& ctx, Bindless& bindless) : bindless_(&bindless) {
    for (Buffer& b : buffers_) {
        b = createBuffer(ctx, sizeof(LightsRegion), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::HostSequential);
    }
    const vkw::ShaderModule module = loadShader(ctx, "cull_lights");
    cullPipeline_ = createComputePipeline(ctx, bindless, module.get(), "cullLights", false);
}

void LightsPool::upload(const Context& ctx, const std::span<const GpuLight> lights) {
    count_ = static_cast<uint32_t>(std::min(lights.size(), size_t{MAX_LIGHTS}));
    if (lights.size() > MAX_LIGHTS) {
        std::println(stderr, "lights: {} KHR_lights_punctual lights exceed the pool of {}, dropping the rest",
                     lights.size(), MAX_LIGHTS);
    }
    for (Buffer& b : buffers_) {
        std::memcpy(b.mapped, lights.data(), count_ * sizeof(GpuLight));
        flushBuffer(ctx, b, 0, sizeof(GpuLight) * count_);
    }
}

auto LightsPool::prepare(const uint32_t ringSlot) -> LightsFrame {
    if (count_ == 0) {
        return {};
    }
    const Buffer& b = buffers_[ringSlot];
    return {.lights = b.addr, .lightsMask = b.addr + offsetof(LightsRegion, mask), .count = count_, .valid = true};
}

void LightsPool::recordCull(rg::RenderGraph& graph, rg::BufferHandle lights, const VkDeviceAddress globals) {
    const CullLightsPush push{.globals = {globals}};
    rg::PassUsageVisitor usages;
    usages.buffer(lights, rg::UsageMode::Write, kCompute, kWrite);
    graph.addPass("cull_lights", std::move(usages),
                  [this, push](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                      CullLightsPush p = push;
                      if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                          p.globals = {rt->lights.globals};
                      }
                      const VkDescriptorSet set = bindless_->set();
                      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1,
                                              &set, 0, nullptr);
                      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cullPipeline_.get());
                      vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(p),
                                         &p);
                      vkCmdDispatch(cmd, kGroupsX, kGroupsY, kGroupsZ);
                  });
}

