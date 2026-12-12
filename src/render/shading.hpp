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
#include <volk.h>

inline constexpr VkFormat kHdrPreferredFormat = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
inline constexpr VkFormat kHdrFallbackFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
inline constexpr VkFormatFeatureFlags kHdrRequiredFeatures =
    VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;

constexpr auto pickHdrFormat(VkFormatFeatureFlags preferredFeatures, VkFormatFeatureFlags fallbackFeatures)
    -> std::optional<VkFormat> {
    if ((preferredFeatures & kHdrRequiredFeatures) == kHdrRequiredFeatures) {
        return kHdrPreferredFormat;
    }
    if ((fallbackFeatures & kHdrRequiredFeatures) == kHdrRequiredFeatures) {
        return kHdrFallbackFormat;
    }
    return std::nullopt;
}

constexpr auto hdrShaderEntry(VkFormat format, bool transmittance = false) -> const char* {
    return format == kHdrPreferredFormat ? (transmittance ? "shadeOpaqueTransmittance" : "shadeOpaque")
                                         : (transmittance ? "shadeOpaqueRgba16fTransmittance" : "shadeOpaqueRgba16f");
}

struct ShadingRgInputs {
    rg::TextureHandle visbuffer{};
    rg::BufferHandle meshlets{};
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
    std::optional<rg::BufferHandle> lights;
    std::array<rg::TextureHandle, 4> csmDepth{};
    std::optional<rg::BufferHandle> csmData;
    VkDeviceAddress csmAddress = 0;
    uint32_t csmCount = 0;
};

class Shading final : public ScreenResources {
   public:
    Shading(const Context& ctx, Bindless& bindless, VkExtent2D extent, bool transmittanceShadows = false);
    Shading(frame::CreateMode mode, VkExtent2D extent);
    ~Shading() override;

    // The HDR image is a frame-graph transient (the renderer creates it from hdrDesc()).
    void resize(VkExtent2D extent) override;

    auto hdrFormat() const -> VkFormat {
        return format_;
    }

    // Description of the HDR image as a frame-graph transient (full render extent).
    auto hdrDesc() const -> rg::TextureDesc;

    void record(rg::RenderGraph& graph, rg::TextureHandle hdrHandle, VkDeviceAddress globals,
                const ShadingRgInputs& in, VkExtent2D hdrExtent);

   private:
    Bindless* bindless_;
    vkw::Pipeline pipeline_;
    VkFormat format_ = kHdrPreferredFormat;
    bool transmittance_ = false;
};
