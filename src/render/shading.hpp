#pragma once

#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/cull.hpp"
#include "render/gtao.hpp"
#include "render/lights.hpp"
#include "render/pgi.hpp"
#include "render/shadow_sun.hpp"
#include "render/visbuffer.hpp"
#include "shared/shading.inl"
#include "vkwrapper.hpp"

#include <optional>

inline constexpr gfx::Format kHdrPreferredFormat = gfx::Format::B10G11R11UfloatPack32;
inline constexpr gfx::Format kHdrFallbackFormat = gfx::Format::R16G16B16A16Sfloat;

constexpr auto pickHdrFormat(bool preferredOk, bool fallbackOk) -> std::optional<gfx::Format> {
    if (preferredOk) {
        return kHdrPreferredFormat;
    }
    if (fallbackOk) {
        return kHdrFallbackFormat;
    }
    return std::nullopt;
}

constexpr auto hdrShaderEntry(gfx::Format format, bool transmittance = false) -> const char* {
    return format == kHdrPreferredFormat ? (transmittance ? "shadeOpaqueTransmittance" : "shadeOpaque")
                                         : (transmittance ? "shadeOpaqueRgba16fTransmittance" : "shadeOpaqueRgba16f");
}

struct ShadingRgInputs {
    rg::TextureHandle visbuffer{};
    rg::BufferHandle meshlets{};
    DeviceRef<MeshletInstancesHead> meshletHead{};
    std::optional<rg::BufferHandle> tlas;
    std::optional<rg::TextureHandle> pgiIrradiance;
    std::optional<rg::TextureHandle> pgiVisibility;
    std::optional<rg::TextureHandle> pgiGiHalf;
    std::optional<rg::BufferHandle> pgiProbes;
    std::optional<rg::TextureHandle> shadow;
    uint32_t shadowSlot = 0;
    uint32_t shadowScale = 1;
    std::optional<rg::TextureHandle> ao;
    uint32_t aoScale = 1;
    std::optional<rg::TextureHandle> reflection;
    uint32_t reflectionSlot = 0;
    std::optional<rg::TextureHandle> transmittance;
    uint32_t transmittanceScale = 1;
    uint32_t transmittanceLayers = 2;
    std::optional<rg::TextureHandle> depthHalf;
    std::optional<rg::TextureHandle> normalHalf;
    std::optional<rg::TextureHandle> depth;
    std::optional<rg::BufferHandle> lights;
    std::array<rg::TextureHandle, 4> csmDepth{};
    std::optional<rg::BufferHandle> csmData;
    DeviceRef<CsmData> csmAddress{};
    uint32_t csmCount = 0;
};

class ShaderEffect;

class Shading final : public ScreenResources {
   public:
    Shading(const Context& ctx, Bindless& bindless, gfx::Extent2D extent, bool transmittanceShadows = false);
    Shading(frame::CreateMode mode, gfx::Extent2D extent);
    ~Shading() override;

    // The HDR image is a frame-graph transient (the renderer creates it from hdrDesc()).
    void resize(gfx::Extent2D extent) override;

    auto hdrFormat() const -> gfx::Format {
        return format_;
    }

    // Description of the HDR image as a frame-graph transient (full render extent).
    auto hdrDesc() const -> rg::TextureDesc;

    void record(rg::RenderGraph& graph, rg::TextureHandle hdrHandle, DeviceRef<GlobalData> globals,
                const ShadingRgInputs& in, gfx::Extent2D hdrExtent);

    // Artist material shader (shader_system): alternative shade_opaque pipeline with the
    // bmSurfaceHook inserted into evalSurface.
    void setMaterialShader(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                           const ShaderEffect* effect);
    void clearMaterialShader();
    [[nodiscard]] auto hasMaterialShader() const -> bool {
        return materialEffect_ != nullptr;
    }

   private:
    Bindless* bindless_;
    Pipeline pipeline_;
    Pipeline customPipeline_;
    const ShaderEffect* materialEffect_ = nullptr;
    gfx::Format format_ = kHdrPreferredFormat;
    bool transmittance_ = false;
};
