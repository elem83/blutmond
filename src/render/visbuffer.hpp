#pragma once
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/cull.hpp"
#include "render/hiz.hpp"
#include "shared/visbuffer.inl"
#include "vkwrapper.hpp"

#include <array>
#include <volk.h>

inline constexpr VkFormat kVisbufferFormat = VK_FORMAT_R32_UINT;
inline constexpr VkFormat kVisDepthFormat = VK_FORMAT_D32_SFLOAT;

// The part of VkPhysicalDeviceMeshShaderPropertiesEXT the draw depends on.
struct MeshDrawLimits {
    uint32_t maxWorkGroupCountX = 0;
    uint32_t maxWorkGroupCountY = 0;
    uint32_t maxWorkGroupTotalCount = 0;
};
auto meshDrawCapacity(const MeshDrawLimits& limits) -> uint32_t;
auto queryMeshDrawLimits(const Context& ctx) -> MeshDrawLimits;

struct VisRgResources {
    rg::TextureHandle visbuffer{};
    rg::TextureHandle currentDepth{};
    rg::TextureHandle previousDepth{};
    std::optional<rg::TextureHandle> hiz{};
    rg::BufferHandle hizCounter{};
    CullRgBuffers cull{};
};

class Visbuffer final : public ScreenResources {
   public:
    Visbuffer(const Context& ctx, Bindless& bindless, VkExtent2D extent);
    // Declare mode: pure descriptions only (depth image descs); no images/pipelines.
    Visbuffer(frame::CreateMode mode, VkExtent2D extent);
    ~Visbuffer() override;

    void resize(VkExtent2D extent) override;

    std::array<Image, 2> depth;  // D32_SFLOAT: depth attachment + sampled; persistent, cross-frame (Parity)

    // The render extent; the transient visbuffer has the same size.
    auto extent() const -> VkExtent2D {
        return {.width = depth[0].desc.extent.width, .height = depth[0].desc.extent.height};
    }
    auto visbufferDesc() const -> rg::TextureDesc;
    auto depthSlot(uint32_t index) const -> uint32_t {
        return depthSlots_[index];
    }

    // rg path: adds the draw of cull `pass` (1 or 2) to the tail graph.
    void record(rg::RenderGraph& graph, const VisRgResources& res, const CullPasses& cull, VkDeviceAddress globals,
                int pass, std::optional<rg::TextureHandle> hiz, uint32_t hizMips);

    void recordFrame(rg::RenderGraph& graph, CullPasses& cull, Hiz& hiz, const VisRgResources& res,
                     const CullRgInputs& inputs, VkDeviceAddress globals, bool clearPreviousDepth,
                     bool finalHiz = false);

   private:
    void createImages(VkExtent2D extent);
    void releaseSlots();

    const Context* ctx_;
    Bindless* bindless_;
    vkw::Pipeline opaque_;
    vkw::Pipeline masked_;
    vkw::Pipeline rasterOpaque_;
    vkw::Pipeline rasterMasked_;
    bool raster_ = false;
    std::array<uint32_t, 2> depthSlots_{};
};
