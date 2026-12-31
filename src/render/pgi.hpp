#pragma once
// Probe GI (PGI): bounced + sky-occluded diffuse light from cascaded probe grids: the near cascades follow the camera,
// the coarsest one is static over the scene.
//
// Design after Timberdoodle's PGI (src/rendering/pgi/*, src/shader_lib/pgi.hlsl; Copyright 2023 Patrick Ahrens, Matej
// Sakmary, Apache License 2.0), which follows DDGI. Simplified: DENSE toroidal grids (no sparse request pass, no probe
// repositioning), `cascades` grids of grid.x * grid.y * grid.z probes, spacing doubling per cascade, each window
// follows the camera in whole lattice steps. Per frame:
//   pgi_trace   (compute, ray queries against the TLAS) 1 / `period` of the probes plus every probe that was just reset
//   or is
//               still warming up trace traceRes^2 rays and shade the hits: sun + shadow ray, the probes' own irradiance
//               (multi bounce), sky on a miss (the same analytic sky as the ambient fallback), emissive;
//   pgi_update  (compute) blend the rays into the irradiance atlas (octahedral, RGBA16F, cosine weighted average
//   radiance) and
//               the visibility atlas (RG16F distance moments, Chebyshev weights), hysteresis blended, gutter texels
//               filled.
// Shading (shade_opaque.slang) looks the 8 surrounding probes up per pixel (trilinear x smooth back face x Chebyshev,
// cascades blended by an edge fade); there is no separate screen irradiance pass. See shaders/common/pgi.slang.
//
// Lifetime: created once (no screen size dependence). The tracked graph state of the atlases / buffers lives here:
// import into the rg tail -> record(rg, ...); the frame registry tracks the states.
#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/pgi_math.hpp"
#include "shared/globals.inl"
#include "shared/shading.inl"
#include "vkwrapper.hpp"

#include <array>
#include <optional>
#include <utility>

inline constexpr gfx::Format kPgiIrradianceFormat = gfx::Format::R16G16B16A16Sfloat;
inline constexpr gfx::Format kPgiVisibilityFormat = gfx::Format::R16G16Sfloat;

// The persistent working resources: names of the scene registry entries handed to record(rg).
struct PgiRgTargets {
    rg::TextureHandle irradiance{};
    rg::TextureHandle visibility{};
    rg::TextureHandle giHalf{};
    rg::BufferHandle probes{};
    rg::BufferHandle trace{};
};

// The rg tail inputs: the imported TLAS and half resolution GBuffer images (head outputs).
class Brixelizer;

struct PgiRgInputs {
    rg::BufferHandle tlas{};
    rg::TextureHandle gbufDepth{};
    rg::TextureHandle gbufNormal{};
    Brixelizer* brixelizer = nullptr;
    PgiRgTargets targets;
};

class ShaderEffect;

class Pgi final : public ScreenResources {
   public:
    Pgi(const Context& ctx, Bindless& bindless, UploadContext& upload, gfx::Extent2D extent,
        const pgi::Settings& settings = {}, const std::optional<pgi::SceneBounds>& bounds = std::nullopt);
    Pgi(frame::CreateMode mode, gfx::Extent2D extent, const pgi::Settings& settings = {},
        const std::optional<pgi::SceneBounds>& bounds = std::nullopt);
    ~Pgi() override;

    void resize(gfx::Extent2D extent) override;
    Pgi(const Pgi&) = delete;
    auto operator=(const Pgi&) -> Pgi& = delete;
    Pgi(Pgi&&) = delete;
    auto operator=(Pgi&&) -> Pgi& = delete;

    auto settings() const -> const pgi::Settings& {
        return settings_;
    }
    auto probeSlots() const -> uint32_t {
        return probeSlots_;
    }
    auto plan() const -> const pgi::CascadePlan& {
        return plan_;
    }
    auto raysPerProbe() const -> uint32_t {
        return settings_.traceRes * settings_.traceRes;
    }

    void setFrozen(bool frozen) {
        frozen_ = frozen;
    }

    auto setMaterialShader(const Context& ctx, Bindless& bindless, const ShaderModule& module,
                           const ShaderEffect* effect) -> bool;
    void clearMaterialShader();

    auto prepare(uint32_t ringSlot, const glm::vec3& camera) -> DeviceRef<PgiData>;

    void record(rg::RenderGraph& graph, const PgiRgInputs& in, DeviceRef<GlobalData> globals);

    void recordDebugProbes(rg::RenderGraph& graph, DeviceRef<GlobalData> globals, rg::TextureHandle ldr, uint32_t ldrSlot,
                           rg::TextureHandle depth, rg::TextureHandle irradianceHandle,
                           rg::BufferHandle probes, uint32_t cascade);

    void dumpStats(UploadContext& upload, const glm::vec3& focus, float radius, bool dumpRays,
                   const frame::FrameResources& resources);

    // Atlases (persistent; for readback in selftests and the debug view).
    Image irradiance;
    Image visibility;
    auto tilesX() const -> uint32_t {
        return tilesX_;
    }
    auto tilesY() const -> uint32_t {
        return tilesY_;
    }
    Image giHalf;  // RGBA16F, half resolution: the screen space probe GI (see PgiData::gi_half_slot)
    auto irradianceSlot() const -> uint32_t {
        return irrSampled_;
    }
    auto irradianceStorageSlot() const -> uint32_t {
        return irrStorage_;
    }
    auto visibilitySlot() const -> uint32_t {
        return visSampled_;
    }
    auto visibilityStorageSlot() const -> uint32_t {
        return visStorage_;
    }
    auto giHalfSlot() const -> uint32_t {
        return giSampled_;
    }
    auto giHalfStorageSlot() const -> uint32_t {
        return giStorage_;
    }
    auto probeBuffer() const -> const Buffer& {
        return probes_;
    }
    auto traceBuffer() const -> const Buffer& {
        return trace_;
    }
    auto needsClear() const -> bool {
        return !cleared_;
    }

   private:
    const Context* ctx_;
    Bindless* bindless_;
    pgi::Settings settings_;
    pgi::CascadePlan plan_;  // camera following cascades + the static world cascade (if any)
    uint32_t probeSlots_ = 0;
    uint32_t probesPerCascade_ = 0;
    uint32_t tilesX_ = 0;
    uint32_t tilesY_ = 0;
    Sampler sampler_;
    uint32_t samplerSlot_ = 0;
    uint32_t irrSampled_ = 0;
    uint32_t visSampled_ = 0;
    uint32_t irrStorage_ = 0;
    uint32_t visStorage_ = 0;
    Pipeline tracePipeline_;
    Pipeline traceCustom_;
    const ShaderEffect* artistEffect_ = nullptr;
    Pipeline updatePipeline_;
    Pipeline debugPipeline_;
    Pipeline evalPipeline_;
    uint32_t giSampled_ = 0;
    uint32_t giStorage_ = 0;
    void createScreenImage(gfx::Extent2D extent);
    void releaseScreenImage();
    Buffer probes_;  // PgiProbeState[probeSlots]
    Buffer trace_;   // float4[probeSlots * rays]
    std::array<Buffer, kFramesInFlight> data_;
    uint32_t probesSlot_ = 0xFFFFFFFFU;
    uint32_t traceSlot_ = 0xFFFFFFFFU;
    std::array<uint32_t, kFramesInFlight> dataSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
    bool cleared_ = false;
    bool frozen_ = false;

};
