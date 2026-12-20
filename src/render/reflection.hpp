#pragma once
#include "frame/frame.hpp"
#include "frame/resources.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "vkwrapper.hpp"

#include <array>
#include <optional>

class ShaderEffect;

inline constexpr gfx::Format kReflectionFormat = gfx::Format::R16G16B16A16Sfloat;

struct ReflectionSettings {
    uint32_t scale = 2;
    float roughnessCut = 0.4F;
    uint32_t maxSteps = 32;
    uint32_t rays = 1;
    float blend = 0.1F;
    float maxDistance = 60.0F;
    bool trace = true;
    bool denoise = true;
    // Trace the clearcoat lobe with its own ray instead of reusing the base ray.
    bool dualLobe = false;
};

struct ReflectionRgInputs {
    rg::TextureHandle visbuffer{};
    rg::TextureHandle depth{};
    rg::TextureHandle depthHalf{};
    rg::TextureHandle normalHalf{};
    rg::BufferHandle meshlets{};
    DeviceRef<MeshletInstancesHead> meshletHead{};
    rg::TextureHandle velocity{};
    std::optional<rg::TextureHandle> ao;
    std::optional<rg::TextureHandle> taaRead;  // previous frame's TAA output (SSR source)
};

// ceil(render / scale), at least 1.
constexpr auto reflectionExtent(gfx::Extent2D full, uint32_t scale) -> gfx::Extent2D {
    const uint32_t s = scale == 0 ? 1 : scale;
    return {.width = (full.width + s - 1U) / s, .height = (full.height + s - 1U) / s};
}

class Reflection final : public ScreenResources {
   public:
    Reflection(const Context& ctx, Bindless& bindless, gfx::Extent2D extent, uint32_t scale);
    // Declare mode: descriptions only, no device objects.
    Reflection(frame::CreateMode mode, gfx::Extent2D extent, uint32_t scale);
    ~Reflection() override;

    void resize(gfx::Extent2D extent) override;

    auto setMaterialShader(const Context& ctx, Bindless& bindless, const ShaderModule& module,
                           const ShaderEffect* effect) -> bool;
    void clearMaterialShader();

    auto historyDesc() const -> rg::TextureDesc;
    auto resourceSlot(uint32_t index) const -> frame::ResourceSlot;

    auto rawDesc() const -> rg::TextureDesc;
    auto spatialDesc() const -> rg::TextureDesc;
    auto outputDesc() const -> rg::TextureDesc;
    auto scale() const -> uint32_t {
        return scale_;
    }
    auto workingExtent() const -> gfx::Extent2D {
        return reflectionExtent(renderExtent_, scale_);
    }

    // Declares the reflection passes and returns the full-resolution output (sampled by shading).
    auto record(rg::RenderGraph& graph, const ReflectionRgInputs& in, const ReflectionSettings& settings,
                frame::HistoryFrame history, DeviceRef<GlobalData> globals) -> rg::TextureHandle;

   private:
    void createImages(gfx::Extent2D extent);
    void releaseSlots();

    const Context* ctx_;
    Bindless* bindless_;
    Pipeline trace_;
    Pipeline traceCustom_;
    const ShaderEffect* artistEffect_ = nullptr;
    Pipeline temporal_;
    Pipeline spatial_;
    Pipeline upsample_;
    Sampler sampler_;
    uint32_t samplerSlot_ = 0;
    uint32_t scale_ = 1;
    gfx::Extent2D renderExtent_{};
    std::array<Image, 2> history_;
    std::array<uint32_t, 2> historySampled_{};
    std::array<uint32_t, 2> historyStorage_{};
};
