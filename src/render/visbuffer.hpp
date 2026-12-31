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
#include <functional>

inline constexpr gfx::Format kVisbufferFormat = gfx::Format::R32Uint;
inline constexpr gfx::Format kVisDepthFormat = gfx::Format::D32Sfloat;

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

class ShaderEffect;

class Visbuffer final : public ScreenResources {
   public:
    Visbuffer(const Context& ctx, Bindless& bindless, gfx::Extent2D extent);
    // Declare mode: pure descriptions only (depth image descs); no images/pipelines.
    Visbuffer(frame::CreateMode mode, gfx::Extent2D extent);
    ~Visbuffer() override;

    void resize(gfx::Extent2D extent) override;

    std::array<Image, 2> depth;  // D32_SFLOAT: depth attachment + sampled; persistent, cross-frame (Parity)

    // The render extent; the transient visbuffer has the same size.
    auto extent() const -> gfx::Extent2D {
        return {.width = depth[0].desc.extent.width, .height = depth[0].desc.extent.height};
    }
    auto visbufferDesc() const -> rg::TextureDesc;
    auto depthSlot(uint32_t index) const -> uint32_t {
        return depthSlots_[index];
    }

    // rg path: adds the draw of cull `pass` (1 or 2) to the tail graph.
    void record(rg::RenderGraph& graph, const VisRgResources& res, const CullPasses& cull, DeviceRef<GlobalData> globals,
                int pass, std::optional<rg::TextureHandle> hiz, uint32_t hizMips);

    void recordFrame(rg::RenderGraph& graph, CullPasses& cull, Hiz& hiz, const VisRgResources& res,
                     const CullRgInputs& inputs, DeviceRef<GlobalData> globals, bool clearPreviousDepth,
                     bool finalHiz = false, const std::function<void(uint32_t)>& stageStamp = {});

    // Artist vertex shader (shader_system): alternative mesh/raster pipelines compiled from the
    // generated draw_visbuffer module. The effect supplies the push-constant parameter values.
    void setVertexShader(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                         const ShaderEffect* effect);
    void clearVertexShader();
    [[nodiscard]] auto hasVertexShader() const -> bool {
        return vertexEffect_ != nullptr;
    }
    void setAlphaShader(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                        const ShaderEffect* effect);
    void clearAlphaShader();
    [[nodiscard]] auto hasAlphaShader() const -> bool {
        return alphaEffect_ != nullptr;
    }
    [[nodiscard]] auto alphaEffect() const -> const ShaderEffect* {
        return alphaEffect_;
    }

   private:
    void createImages(gfx::Extent2D extent);
    void releaseSlots();

    const Context* ctx_;
    Bindless* bindless_;
    Pipeline opaque_;
    Pipeline masked_;
    Pipeline rasterOpaque_;
    Pipeline rasterMasked_;
    Pipeline opaqueCustom_;
    Pipeline maskedCustom_;
    Pipeline rasterOpaqueCustom_;
    Pipeline rasterMaskedCustom_;
    Pipeline alphaCustom_;
    Pipeline rasterAlphaCustom_;
    const ShaderEffect* vertexEffect_ = nullptr;
    const ShaderEffect* alphaEffect_ = nullptr;
    bool raster_ = false;
    std::array<uint32_t, 2> depthSlots_{};
};
