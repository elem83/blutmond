#pragma once
// GTAO ambient occlusion (shaders/gtao.slang, a port of Intel's XeGTAO; maths: render/gtao_math.hpp). Compute
// passes between the gbuffer and the shading pass:
//   prefilter  view depth at the working resolution + 4 coarser mips (R32F, 5 mips)
//   main       the horizon search, per pixel `slices` x `steps` -> visibility (R8) + packed depth edges (R8)
//   denoise    `denoise` passes (at least 1: the last one applies the term scale) of the edge aware 3 x 3 blur
// Purely spatial: no history, no velocity. The shading pass multiplies the indirect light by the (multi-bounce)
// visibility of use().
//
// The working resolution is the render size divided by `scale` (1 = full, 2 = half; a half texel (x, y) stands for the
// full resolution pixel (2x, 2y) like the half resolution gbuffer images, the shading pass upsamples bilaterally with
// them).
//
// Images (frame-graph transients, created by the renderer from the descriptions below): the depth mip chain, two
// visibility images (ping-pong over the denoise passes) and the edges. The executor owns the images, their views and
// their bindless slots.
//
// Per frame the renderer creates the working images as transients, record(rg, ...) adds the passes to the tail graph.
#include "frame/frame.hpp"
#include "frame/resources.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/gtao_math.hpp"
#include "shared/gtao.inl"
#include "vkwrapper.hpp"

#include <array>
#include <functional>
#include <volk.h>

inline constexpr gfx::Format kGtaoDepthFormat = gfx::Format::R32Sfloat;
inline constexpr gfx::Format kGtaoTermFormat = gfx::Format::R8Unorm;
inline constexpr gfx::Format kGtaoHistoryFormat = gfx::Format::R16G16Sfloat;

// User settings of a frame (--ao-*).
struct GtaoSettings {
    uint32_t quality = kGtaoDefaultQuality;  // 0..3: slices x steps of gtaoQuality()
    float radius = kGtaoDefaultRadius;       // world units
    float falloff = kGtaoDefaultFalloffRange;
    float finalPower = kGtaoDefaultFinalPower;
    float thinOccluder = kGtaoDefaultThinOccluder;
    uint32_t denoise = kGtaoDefaultDenoise;  // 0..3 passes of the denoiser (0: no blur, only the term scale is applied)
};

// Size of the working images for a render size and a scale: ceil(size / scale), at least 1.
constexpr auto gtaoExtent(gfx::Extent2D full, uint32_t scale) -> gfx::Extent2D {
    return {.width = (full.width + scale - 1U) / scale, .height = (full.height + scale - 1U) / scale};
}

struct GtaoUse {
    bool valid = false;
    uint32_t scale = 1;
};

struct GtaoRgTargets {
    rg::TextureHandle depth{};
    rg::TextureHandle term0{};
    rg::TextureHandle term1{};
    rg::TextureHandle edges{};
};

struct GtaoRgInputs {
    rg::TextureHandle depth{};
    rg::TextureHandle normal{};
    rg::TextureHandle velocity{};
    frame::HistoryFrame history{};
    GtaoRgTargets targets;
};

class Gtao final : public ScreenResources {
   public:
    Gtao(const Context& ctx, Bindless& bindless, gfx::Extent2D extent, uint32_t scale);
    // Declare mode: pure descriptions only; record() must not touch the device outside callbacks.
    Gtao(frame::CreateMode mode, gfx::Extent2D extent, uint32_t scale);
    ~Gtao() override;

    // Recreates the images (UNDEFINED) and their slots. The device must be idle (App::onResize).
    void resize(gfx::Extent2D extent) override;

    // The image the shading pass samples (valid after record(), until the next one).
    auto use() const -> GtaoUse {
        return use_;
    }
    // Descriptions of the working images (the renderer creates them as rg transients).
    auto depthDesc() const -> rg::TextureDesc;
    auto termDesc() const -> rg::TextureDesc;
    auto edgesDesc() const -> rg::TextureDesc;
    auto historyDesc() const -> rg::TextureDesc;
    auto resourceSlot(uint32_t index) const -> frame::ResourceSlot;
    auto scale() const -> uint32_t {
        return scale_;
    }
    auto workingExtent() const -> gfx::Extent2D {
        return gtaoExtent(renderExtent_, scale_);
    }

    auto record(rg::RenderGraph& graph, const GtaoRgInputs& in, gfx::DeviceAddress globals, const GtaoSettings& settings,
                const std::function<void(uint32_t)>& stageDone = {}) -> rg::TextureHandle;

   private:
    void createHistory(gfx::Extent2D extent);
    void releaseSlots();

    const Context* ctx_ = nullptr;
    Bindless* bindless_;
    Pipeline prefilter_;
    Pipeline main_;
    Pipeline denoise_;
    Pipeline temporal_;
    uint32_t mipCount_ = 0;
    uint32_t scale_ = 1;
    gfx::Extent2D renderExtent_{};
    std::array<Image, 2> history_{};
    std::array<uint32_t, 2> historySampled_{};
    std::array<uint32_t, 2> historyStorage_{};
    GtaoUse use_;
};
