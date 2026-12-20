#pragma once
#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/shading.hpp"
#include "shared/shading.inl"
#include "vkwrapper.hpp"

#include <optional>

struct TonemapRgAux {
    std::optional<rg::TextureHandle> velocity;
    std::optional<rg::TextureHandle> bloom;
    uint32_t bloomSamplerSlot = 0;
    float bloomStrength = 0.0F;
};

class Tonemap final : public ScreenResources {
   public:
    Tonemap(const Context& ctx, Bindless& bindless, const ScreenImage& ldr);
    // Declare mode: pure descriptions only (the LDR extent); no device objects.
    Tonemap(frame::CreateMode mode, gfx::Extent2D ldrExtent);
    ~Tonemap() override;

    void resize(gfx::Extent2D extent) override;

    auto ldrStorageSlot() const -> uint32_t {
        return ldrSlot_;
    }
    auto ldrSampledSlot() const -> uint32_t {
        return ldrSampledSlot_;
    }

    void record(rg::RenderGraph& graph, rg::TextureHandle ldr, rg::TextureHandle hdr, DeviceRef<GlobalData> globals,
                std::optional<rg::BufferHandle> exposureState = std::nullopt, const TonemapRgAux& aux = {});

   private:
    void createSlot();
    void releaseSlot();

    Bindless* bindless_;
    const ScreenImage* ldr_;
    gfx::Extent2D declareExtent_{};
    Pipeline pipeline_;
    uint32_t ldrSlot_ = 0;
    uint32_t ldrSampledSlot_ = 0;
};
