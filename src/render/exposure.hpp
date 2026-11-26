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
#include <volk.h>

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
    static constexpr auto histogramSize() -> VkDeviceSize {
        return kExposureBinCount * sizeof(uint32_t);
    }
    static constexpr auto stateSize() -> VkDeviceSize {
        return sizeof(AutoExposureState);
    }

    void record(rg::RenderGraph& graph, rg::TextureHandle hdr, rg::TextureHandle visbuffer, rg::BufferHandle histogram,
                rg::BufferHandle previousState, rg::BufferHandle currentState, float dt, VkDeviceAddress globals);

   private:
    Bindless* bindless_;
    vkw::Pipeline histogramPipeline_;
    vkw::Pipeline averagePipeline_;
    Buffer histogram_;
    std::array<Buffer, 2> state_;
};
