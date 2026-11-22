#pragma once
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/cull.hpp"
#include "render/visbuffer.hpp"
#include "shared/shading.inl"
#include "vkwrapper.hpp"

#include <algorithm>
#include <array>
#include <volk.h>

inline constexpr VkFormat kNormalsFullFormat = VK_FORMAT_R32_UINT;
inline constexpr VkFormat kDepthHalfFormat = VK_FORMAT_R32_SFLOAT;
inline constexpr VkFormat kNormalRoughHalfFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
inline constexpr VkFormat kAlbedoMetalHalfFormat = VK_FORMAT_R8G8B8A8_UNORM;
inline constexpr VkFormat kVelocityFormat = VK_FORMAT_R16G16_SFLOAT;

// Size of the half resolution images for a render size: ceil(size / 2), at least 1.
constexpr auto halfExtent(VkExtent2D full) -> VkExtent2D {
    return {.width = std::max(1U, (full.width + 1U) / 2U), .height = std::max(1U, (full.height + 1U) / 2U)};
}

// The GBuffer images of a frame: all frame-graph transients, created by the renderer from desc().
struct GbufferRgTargets {
    rg::TextureHandle normalsFull{};
    rg::TextureHandle geomNormalFull{};
    rg::TextureHandle depthHalf{};
    rg::TextureHandle normalRoughHalf{};
    rg::TextureHandle albedoMetalHalf{};
    rg::TextureHandle velocity{};
};

struct GbufferRgInputs {
    rg::TextureHandle visbuffer{};
    rg::TextureHandle depth{};
    rg::BufferHandle meshlets{};
    GbufferRgTargets targets;
};

class Gbuffer final : public ScreenResources {
   public:
    Gbuffer(const Context& ctx, Bindless& bindless, VkExtent2D extent);
    // Declare mode: pure descriptions only (the render extent); no pipelines.
    Gbuffer(frame::CreateMode mode, VkExtent2D extent);
    ~Gbuffer() override;

    void resize(VkExtent2D extent) override;

    // The transient images (descriptors only).
    enum Slot : uint32_t {
        kNormalsFull = 0,
        kDepthHalf = 1,
        kNormalRoughHalf = 2,
        kAlbedoMetalHalf = 3,
        kCount = 4
    };
    auto targetDesc(Slot s) const -> rg::TextureDesc;
    // geomNormalFull / velocity: full render extent, kNormalsFullFormat / kVelocityFormat.
    auto geomNormalFullDesc() const -> rg::TextureDesc;
    auto velocityDesc() const -> rg::TextureDesc;
    auto fullExtent() const -> VkExtent2D {
        return extent_;
    }

    // rg path: adds the geometry and surface passes to the tail graph.
    void record(rg::RenderGraph& graph, const GbufferRgInputs& in, VkDeviceAddress globals,
                VkDeviceAddress meshletInstancesHead);

   private:
    const Context* ctx_;
    Bindless* bindless_;
    vkw::Pipeline pipeline_;
    vkw::Pipeline surfacePipeline_;  // genGbufferSurface: the half-res material eval into the surface targets
    VkExtent2D extent_{};
};
