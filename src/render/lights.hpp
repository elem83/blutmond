#pragma once
#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "shared/lights.inl"
#include "shared/shading.inl"
#include "shared/types.inl"
#include "vkwrapper.hpp"

#include <array>
#include <span>
#include <string>

struct LightsUse {
    ResId res = 0;
    bool valid = false;
};

struct LightsFrame {
    DeviceRef<GpuLight> lights{};
    DeviceRef<uint> lightsMask{};
    uint32_t count = 0;
    bool valid = false;
};

class LightsPool {
   public:
    LightsPool(const Context& ctx, Bindless& bindless, UploadContext& upload);
    // Declare mode: no device objects.
    explicit LightsPool(frame::CreateMode mode);
    auto operator=(const LightsPool&) -> LightsPool& = delete;
    LightsPool(const LightsPool&) = delete;
    auto operator=(LightsPool&&) -> LightsPool& = delete;
    LightsPool(LightsPool&&) = delete;

    void upload(const Context& ctx, std::span<const GpuLight> lights);

    // Per frame, before makeGlobalData: this frame's ring slot addresses (SunSettings).
    auto prepare(uint32_t ringSlot) -> LightsFrame;
    auto count() const -> uint32_t {
        return count_;
    }

    void recordCull(rg::RenderGraph& graph, rg::BufferHandle lights, DeviceRef<GlobalData> globals);
    // Byte size of one ring slot, for the registry entry (the same in declare and device mode).
    static constexpr auto bufferSize() -> gfx::DeviceSize {
        return sizeof(LightsRegion);
    }

    auto buffer(uint32_t ringSlot) const -> const Buffer& {
        return buffers_[ringSlot % kFramesInFlight];
    }

   private:
    Bindless* bindless_ = nullptr;
    UploadContext* upload_ = nullptr;
    Pipeline cullPipeline_;
    uint32_t count_ = 0;
    std::array<Buffer, kFramesInFlight> buffers_;
    std::array<uint32_t, kFramesInFlight> lightsSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
    std::array<uint32_t, kFramesInFlight> maskSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
};
