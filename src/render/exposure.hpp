#pragma once
#include <cstdint>

#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "render/exposure_math.hpp"
#include "render/shading.hpp"
#include "render/visbuffer.hpp"
#include "shared/exposure.inl"
#include "vkwrapper.hpp"

#include <array>

class Exposure {
   public:
    Exposure(const Context& ctx, Bindless& bindless, UploadContext& upload);
    // Declare mode: no device objects; record() only describes the passes.
    explicit Exposure(frame::CreateMode mode);

    // The physical buffers, for the owner's registration with the named-persistence table.
    auto histogramBuffer() const -> const Buffer& {
        return histogram_;
    }
    auto stateBuffer(uint32_t index) const -> const Buffer& {
        return state_[index];
    }
    auto histogramRef(const Buffer& buffer) const -> DeviceRef<uint> {
        return buffer.impl == histogram_.impl ? DeviceRef<uint>{.slot = histogramSlot_, .elem = 0} : DeviceRef<uint>{};
    }
    auto stateRef(const Buffer& buffer) const -> DeviceRef<AutoExposureState> {
        for (uint32_t i = 0; i < 2; ++i) {
            if (buffer.impl == state_[i].impl) {
                return {.slot = stateSlots_[i], .elem = 0};
            }
        }
        return {};
    }
    static constexpr auto histogramSize() -> gfx::DeviceSize {
        return kExposureBinCount * sizeof(uint32_t);
    }
    static constexpr auto stateSize() -> gfx::DeviceSize {
        return sizeof(AutoExposureState);
    }

    void record(rg::RenderGraph& graph, rg::TextureHandle hdr, rg::TextureHandle visbuffer, rg::BufferHandle histogram,
                rg::BufferHandle previousState, rg::BufferHandle currentState, float dt, DeviceRef<GlobalData> globals);

   private:
    Bindless* bindless_;
    Pipeline histogramPipeline_;
    Pipeline averagePipeline_;
    Buffer histogram_;
    std::array<Buffer, 2> state_;
    uint32_t histogramSlot_ = 0xFFFFFFFFU;
    std::array<uint32_t, 2> stateSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
};
