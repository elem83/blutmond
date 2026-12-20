#pragma once
#include "frame/frame.hpp"
#include "frame/resources.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/shadow_math.hpp"
#include "shared/shadow.inl"
#include "vkwrapper.hpp"

#include <array>
#include <functional>

class ShaderEffect;

inline constexpr gfx::Format kShadowRawFormat = gfx::Format::R16G16Sfloat;
inline constexpr gfx::Format kShadowAccumFormat = gfx::Format::R16G16B16A16Sfloat;
inline constexpr gfx::Format kShadowFlagFormat = gfx::Format::R8Uint;  // spatial mode: one flag per 8 x 8 texel trace group

constexpr auto shadowExtent(gfx::Extent2D full, uint32_t scale) -> gfx::Extent2D {
    return {.width = (full.width + scale - 1U) / scale, .height = (full.height + scale - 1U) / scale};
}

// What the shading pass needs of the shadow chain of a frame.
struct ShadowUse {
    bool valid = false;
    ResId res = 0;
    uint32_t sampledSlot = 0;
    uint32_t scale = 1;  // the image has ceil(size / scale) texels per axis (the shading pass upsamples bilaterally)
};

struct ShadowRgTargets {
    rg::TextureHandle raw{};
    rg::TextureHandle flags{};
    std::array<rg::TextureHandle, 2> filtered{};
    frame::HistoryFrame history{};
};


struct ShadowRgInputs {
    rg::BufferHandle tlas{};
    rg::TextureHandle depth{};
    rg::TextureHandle normal{};
    rg::TextureHandle velocity{};
    ShadowRgTargets targets;
};

class ShadowSun final : public ScreenResources {
   public:
    ShadowSun(const Context& ctx, Bindless& bindless, gfx::Extent2D extent, uint32_t scale,
              ShadowMode mode = ShadowMode::Spatial);
    // Declare mode: pure descriptions only; record() must not touch the device outside callbacks.
    ShadowSun(frame::CreateMode mode, gfx::Extent2D extent, uint32_t scale,
              ShadowMode shadowMode = ShadowMode::Spatial);
    ~ShadowSun() override;

    void resize(gfx::Extent2D extent) override;

    auto setMaterialShader(const Context& ctx, Bindless& bindless, const ShaderModule& module,
                           const ShaderEffect* effect) -> bool;
    void clearMaterialShader();

    // rg path: adds the passes to the tail graph and returns the image the shading pass samples.
    auto record(rg::RenderGraph& graph, const ShadowRgInputs& in, DeviceRef<GlobalData> globals, uint32_t filterIterations,
                const std::function<void(uint32_t)>& stageDone = {}) -> rg::TextureHandle;

    auto use() const -> ShadowUse {
        return use_;
    }
    // The image behind use() (selftests read it back; valid until the next record()).
    auto finalImage() const -> const Image& {
        return *finalImage_;
    }

    auto mode() const -> ShadowMode {
        return mode_;
    }
    auto rawSampledSlot() const -> uint32_t {
        return raw_.sampled;
    }
    auto rawStorageSlot() const -> uint32_t {
        return raw_.storage;
    }
    auto flagsSampledSlot() const -> uint32_t {
        return flags_.sampled;
    }
    auto flagsStorageSlot() const -> uint32_t {
        return flags_.storage;
    }
    auto historySampledSlot(uint32_t i) const -> uint32_t {
        return history_[i].sampled;
    }
    auto historyStorageSlot(uint32_t i) const -> uint32_t {
        return history_[i].storage;
    }
    auto filteredSampledSlot(uint32_t i) const -> uint32_t {
        return filtered_[i].sampled;
    }
    auto filteredStorageSlot(uint32_t i) const -> uint32_t {
        return filtered_[i].storage;
    }
    auto rawImage() const -> const Image& {
        return raw_.image;
    }
    auto flagsImage() const -> const Image& {
        return flags_.image;
    }
    auto historyImage(uint32_t i) const -> const Image& {
        return history_[i].image;
    }
    auto filteredImage(uint32_t i) const -> const Image& {
        return filtered_[i].image;
    }
   private:
    struct Target {
        Image image;
        uint32_t storage = 0;
        uint32_t sampled = 0;
    };
    static constexpr auto filteredCount() -> uint32_t {
        return 2U;
    }
    void createTargets(gfx::Extent2D extent);
    void releaseSlots();

    const Context* ctx_;
    Bindless* bindless_;
    Pipeline trace_;
    Pipeline traceCustom_;
    const ShaderEffect* artistEffect_ = nullptr;
    Pipeline temporal_;
    Pipeline atrous_;
    Pipeline blur_;
    Target raw_;
    Target flags_;  // spatial mode only
    std::array<Target, 2> history_;
    std::array<Target, 2> filtered_;
    uint32_t scale_ = 1;
    ShadowMode mode_ = ShadowMode::Spatial;
    ShadowUse use_;
    const Image* finalImage_ = nullptr;
};
