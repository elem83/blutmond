#include "render/lights.hpp"

#include <cmath>
#include <cstring>

#include "render/globals.hpp"

#include <algorithm>
#include <cassert>
#include <print>

using vkw::chk;

namespace {

constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
constexpr gfx::Access kWrite = gfx::Access::ShaderStorageWrite;

constexpr uint32_t kGroupsX = MASK_CELLS_X / 64;
constexpr uint32_t kGroupsY = MASK_CELLS_Y;
constexpr uint32_t kGroupsZ = MASK_SLICES;

}  // namespace

LightsPool::LightsPool(frame::CreateMode mode) {
    assert(mode == frame::CreateMode::Declare);
}

LightsPool::LightsPool(const Context& ctx, Bindless& bindless, UploadContext& upload)
    : bindless_(&bindless), upload_(&upload) {
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        buffers_[i] = createBuffer(ctx, sizeof(LightsRegion), gfx::BufferUsage::Storage, MemKind::Device);
        registerHeapBuffer(bindless_, BufferHeapKind::GpuLight, buffers_[i], lightsSlots_[i]);
        registerHeapBuffer(bindless_, BufferHeapKind::Uint, buffers_[i], maskSlots_[i], offsetof(LightsRegion, mask));
    }
    const ShaderModule module = loadShader(ctx, "cull_lights");
    cullPipeline_ = createComputePipeline(ctx, bindless, module, "cullLights", false);
}

void LightsPool::upload(const Context& ctx, const std::span<const GpuLight> lights) {
    (void)ctx;
    count_ = static_cast<uint32_t>(std::min(lights.size(), size_t{MAX_LIGHTS}));
    if (lights.size() > MAX_LIGHTS) {
        std::println(stderr, "lights: {} KHR_lights_punctual lights exceed the pool of {}, dropping the rest",
                     lights.size(), MAX_LIGHTS);
    }
    if (upload_ == nullptr || count_ == 0) {
        return;
    }
    const std::span<const std::byte> bytes = std::as_bytes(std::span{lights.data(), count_});
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        upload_->uploadBuffer(buffers_[i], 0, bytes);
    }
    upload_->flush();
}

auto LightsPool::prepare(const uint32_t ringSlot) -> LightsFrame {
    if (count_ == 0) {
        return {};
    }
    const Buffer& b = buffers_[ringSlot];
    return {.lights = {.slot = lightsSlots_[ringSlot], .elem = 0}, .lightsMask = {.slot = maskSlots_[ringSlot], .elem = 0}, .count = count_, .valid = true};
}

void LightsPool::recordCull(rg::RenderGraph& graph, rg::BufferHandle lights, const DeviceRef<GlobalData> globals) {
    const CullLightsPush push{.globals = {globals}};
    rg::PassUsageVisitor usages;
    usages.buffer(lights, rg::UsageMode::Write, kCompute, kWrite);
    graph.addPass("cull_lights", std::move(usages),
                  [this, push](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                      CullLightsPush p = push;
                      if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                          p.globals = {rt->lights.globals};
                      }
                      cmd.bindBindless(gfx::BindPoint::Compute);
                      cmd.bindPipeline(cullPipeline_);
                      cmd.pushConstants({reinterpret_cast<const std::byte*>(&p), sizeof(p)});
                      cmd.dispatch(kGroupsX, kGroupsY, kGroupsZ);
                  });
}

