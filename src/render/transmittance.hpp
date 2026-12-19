#pragma once
#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "shared/transmittance.inl"
#include "vkwrapper.hpp"


class ShaderEffect;

inline constexpr gfx::Format kTransmittanceFormat = gfx::Format::R16G16B16A16Sfloat;

constexpr auto transmittanceExtent(gfx::Extent2D full, uint32_t scale) -> gfx::Extent2D {
    const uint32_t s = scale == 0 ? 1 : scale;
    return {.width = (full.width + s - 1U) / s, .height = (full.height + s - 1U) / s};
}

// What the shading pass needs of the chain of a frame.
struct TransmittanceUse {
    bool valid = false;
    rg::TextureHandle image{};
    uint32_t sampledSlot = 0;
    uint32_t scale = 1;  // the image has ceil(size / scale) texels per axis (shading maps its pixels there)
};

struct TransmittanceRgInputs {
    rg::TextureHandle visbuffer{};
    rg::TextureHandle depth{};
    rg::BufferHandle meshlets{};
    DeviceRef<MeshletInstancesHead> meshletHead{};
};

class Transmittance final {
   public:
    Transmittance(const Context& ctx, Bindless& bindless);
    // Declare mode: no device objects; record() only declares the passes.
    Transmittance(frame::CreateMode mode);
    ~Transmittance();

    Transmittance(const Transmittance&) = delete;
    auto operator=(const Transmittance&) -> Transmittance& = delete;

    auto setMaterialShader(const Context& ctx, Bindless& bindless, const ShaderModule& module,
                           const ShaderEffect* effect) -> bool;
    void clearMaterialShader();

    auto record(rg::RenderGraph& graph, const TransmittanceRgInputs& in, DeviceRef<GlobalData> globals, gfx::Extent2D extent,
                uint32_t scale, uint32_t rays, uint32_t maxGlassLayers) -> rg::TextureHandle;

    auto use() const -> TransmittanceUse { return use_; }

   private:
    Bindless* bindless_ = nullptr;
    Pipeline tracePipeline_;
    Pipeline traceCustom_;
    const ShaderEffect* artistEffect_ = nullptr;
    Pipeline filterPipeline_;
    TransmittanceUse use_{};
};
