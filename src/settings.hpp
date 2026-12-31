#pragma once

#include <cstdint>

#include "render/bloom_math.hpp"
#include "render/gtao_math.hpp"
#include "render/pgi_math.hpp"
#include "render/shadow_math.hpp"
#include "render/volumetric_math.hpp"
#include "scene/animation.hpp"
#include "scene/camera.hpp"
#include "scene/material_rules.hpp"
#include "scene/shots.hpp"

#include <array>
#include <filesystem>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

inline constexpr float kTaaDefaultSharpen = 0.0F;

struct ToggleSpec {
    uint32_t frame = 0;
    std::string name;
};

enum class QualityTier : uint8_t { Raster = 0, Ssr = 1, RtReflection = 2, FullRt = 3 };
enum class GiMode : uint8_t { Rt = 0, Brixelizer = 1 };
enum class UpscalerMode : uint8_t { Off = 0, Fsr4 = 1, Fsr3 = 2 };
enum class FsrQuality : uint8_t { NativeAA = 0, Quality = 1, Balanced = 2, Performance = 3, UltraPerformance = 4 };

struct RenderSettings {
    std::string frameId;                 // --frame <id>: explicit builder override; empty = scene sidecar / "default"
    std::string scene;                   // --scene <path | name>: the (first) scene; "a+b+c" expands to several scenes
                                         // (scene/scene_merge.hpp expandSceneSpec)
    std::vector<std::string> sceneAdds;  // further scenes merged into the same Scene: repeated --scene, --scene-add
                                         // <path>, the "+" parts of --scene
    bool sponzaAddons =
        false;  // --sponza-addons: also load the Intel Sponza curtains, ivy, trees and candles add-ons that exist on
                // disk
    std::string screenshot;
    std::vector<std::string> postShaders;
    std::string materialShader;
    std::string vertexShader;
    uint32_t screenshotEvery = 0;
    uint32_t frames = 0;
    bool cameraPath = false;
    bool validationStrict = false;
    bool headless = false;
    bool adoptOwnDevice = false;
    bool panelTest = false;
    bool deterministic =
        false;  // --deterministic: fixed 1/60 s step and frame-index camera time (no wall clock); parity runs
    int debugView = 0;
    uint32_t maxTextureSize = 2048;  // textures larger than this on either axis are box-downscaled on load
    bool bc = false;                 // --bc: encode textures to BC7 (BC5 for normals) instead of uploading RGBA8
    bool bcCook = false;             // --bc-cook: encode this scene's textures into the cache and exit (no GPU)
    bool bcEncode = false;           // --bc-encode: let the runtime encode on a cache miss (never in a cooked build)
    std::filesystem::path textureCacheDir = "cache/textures";  // encoded BC blobs, keyed by content
    // Culling diagnostics.
    bool noHiz = false;         // --no-hiz: single-pass frustum culling only (no HiZ occlusion culling)
    uint32_t hizMip = 0;        // --hiz-mip N: mip shown by --debug-view 6
    uint32_t cullSettings = 0;  // --cull-settings N: CULL_SETTING_* bits OR'ed into the cull passes (1 = culling off, 8
    float lodThreshold =
        1.0F;  // --lod-threshold px: projected simplification error tolerated by the LOD selection (0 = always LOD 0)
    // Lighting / camera overrides (degrees). nullopt = the built-in default.
    std::optional<float> sunElevationDeg;  // --sun-elevation <deg>: sun height above the horizon, [-90, 90]
    std::optional<float>
        sunAzimuthDeg;  // --sun-azimuth <deg>: sun direction in the XZ plane from +X towards +Z, any finite angle
    std::optional<float> cameraPitchDeg;  // --camera-pitch <deg>: overrides the pitch of the (path / free) camera pose,
                                          // [-90, 90], positive looks up
    std::optional<float> cameraYawDeg;    // --camera-yaw <deg>: overrides the yaw, forward.xz = (cos yaw, sin yaw): 0
                                          // looks down +X, -90 down -Z
    std::optional<std::array<float, 3>>
        cameraPos;  // --camera-pos x,y,z: overrides the camera position (world space, +Y up)
    float exposureCompEv = kDefaultExposureCompEv;
    std::string shot;
    // Shading debug switches (GlobalData::shading_flags).
    bool sunOnly =
        false;  // --sun-only: only the sun term is shown, everything the sun does not light (and the sky) is black
    bool flatAlbedo = false;  // --flat-albedo: every surface gets albedo 0.5 (no metalness): lighting only, no texture
                              // detail (the flicker tool)
    bool noAmbient = false;   // --no-ambient: the sky ambient placeholder term is left out
    bool noShadows = false;
    bool noRt = false;
    bool noAnim = false;
    uint32_t animClip = 0;
    int32_t animClip2 = -1;
    float animBlend = 0.0F;
    float animSpeed = 1.0F;
    std::string animMode = "loop";
    float animRootMotion = 0.0F;
    uint32_t assetTest = 0;
    bool useAssetCache = true;
    bool rebuildAssetCache = false;
    std::string assetCacheDir = "cache/assets";
    bool hardShadows = false;     // --hard-shadows: one hard ray per pixel traced by the shading pass (no penumbra, no
                                  // shadow passes); --soft-shadows is an accepted no-op
    bool shadowTemporal = false;  // --shadow-temporal: the old temporal accumulation + a-trous chain instead of the
    uint32_t shadowRays = kShadowDefaultRays;  // --shadow-rays N: rays per pixel (and frame, temporal mode) towards the
    bool shadowRaysSet = false;                // --shadow-rays was given
    uint32_t shadowFilter = kShadowDefaultFilter;  // --shadow-filter N: a-trous filter iterations of the TEMPORAL mode,
                                                   // [0, 5] (0 = temporal accumulation only)
    uint32_t shadowScale =
        kShadowDefaultScale;  // --shadow-scale N: shadow chain resolution divisor, 1 (full) or 2 (half)
    float sunAngleDeg = kShadowDefaultSunAngleDeg;  // --sun-angle <deg>: ANGULAR RADIUS of the sun disk for the
                                                    // penumbra, [0, 10] (real sun: 0.27)
    uint32_t shadowDebug = 0;   // --shadow-debug N: 1 = filtered visibility, 2 = history count (grey) / blocker seen
                                // (red), 3 = filter radius, 4 = skipped / stable pixels
    bool noShadowSkip = false;  // --no-shadow-skip: diagnostic, no adaptive sampling (every pixel traces every frame)
    bool noShadowTemporal =
        false;
    uint32_t csmSize = 2048;
    uint32_t csmCascades = 4;
    float csmDistance = 0.0F;

    auto shadowMode() const -> ShadowMode {
        return shadowTemporal ? ShadowMode::Temporal : ShadowMode::Spatial;
    }
    auto effectiveShadowRays() const -> uint32_t {
        return shadowRaysSet || !shadowTemporal ? shadowRays : kShadowTemporalRays;
    }
    // Probe GI.
    bool noGi = false;  // --no-gi (alias --no-pgi): no probes at all, the analytic ambient is used (no PGI passes run)
    GiMode giMode = GiMode::Rt;
    uint32_t debugLights = 0;  // --debug-lights N: [0, MAX_LIGHTS] synthesized lights instead of the imported ones
    uint32_t mutateTest = 0;
    bool giOnly = false;   // --gi-only: only the indirect diffuse light (probe GI x albedo) is shown
    uint32_t giDebug = 0;  // --gi-debug N: probe GI diagnostic colours, 1 = cascade x confidence, 2 = probe states (red
                           // inside geometry, green stale, blue usable), 3 = confidence
    std::optional<uint32_t> giProbes;  // --gi-probes C: overlay of the probes of cascade C on the final image
    bool giDumpRays =
        false;            // --gi-dump-rays: with --gi-dump also list the rays of the probes within 1.2 m of the camera
    bool giDump = false;  // --gi-dump: print probe statistics (and the probes around the camera) at exit
    pgi::Settings pgi;    // --pgi key=value,...: probe grid / blend tuning (see render/pgi_math.hpp Settings)
    // Ambient occlusion: GTAO (render/gtao.hpp, a port of Intel's XeGTAO), spatial only. On by default; it modulates
    // the indirect light.
    bool noAo = false;                           // --no-ao: no ambient occlusion passes
    bool aoOnly = false;                         // --ao-only: only the occlusion term is shown (white = unoccluded)
    uint32_t aoQuality = kGtaoDefaultQuality;    // --ao-quality 0..3: slices x steps 1x2, 2x2, 3x3, 9x3
    float aoRadius = kGtaoDefaultRadius;         // --ao-radius R: world units, (0, 100]
    float aoFalloff = kGtaoDefaultFalloffRange;  // --ao-falloff F: [0.01, 1], samples between radius * (1 - F) and the
                                                 // radius fade out
    float aoPower = kGtaoDefaultFinalPower;      // --ao-power P: occlusion = pow(occlusion, P), [0.5, 5]
    float aoThin = kGtaoDefaultThinOccluder;     // --ao-thin T: thin occluder compensation, [0, 0.7]
    uint32_t aoDenoise = kGtaoDefaultDenoise;    // --ao-denoise N: passes of the edge aware spatial denoiser, [0, 3]
    uint32_t aoScale = kGtaoDefaultScale;        // --ao-scale N: working resolution divisor, 1 (full) or 2 (half)
    UpscalerMode upscalerMode = UpscalerMode::Off;
    FsrQuality fsrQuality = FsrQuality::Quality;
    bool taa = true;  // jitter + resolve, on by default (glass aliasing is the visible reason); --no-taa opts out
    uint32_t taaSamples = 8;  // --taa-samples N: length of the Halton(2, 3) jitter sequence, [1, 64] (1 = no jitter)
    float taaSharpen =
        kTaaDefaultSharpen;  // --taa-sharpen S: strength [0, 1] of the CAS-like sharpen of the resolved image (0 = off)
    uint32_t taaDebug =
        0;  // --taa-debug N: 1 = motion vectors, 2 = history rejection (TAA_DEBUG_* in shared/globals.inl)
    bool noBloom = false;                         // --no-bloom: no bloom passes, the tonemap reads the HDR image only
    float bloomStrength = kBloomDefaultStrength;  // --bloom-strength S: composite weight of the bloom, [0, 1] (0 = the
    bool noVolumetrics = false;
    bool volumetricGridExplicit = false;
    volumetric::Settings volumetric;
    std::string flickerDir;        // --flicker <dir>: run the measurement, write heat maps / summary into <dir>
    uint32_t flickerWarmup = 240;  // --flicker-warmup N: static frames at the start pose first (probes converge)
    uint32_t flickerMove = 90;     // --flicker-move N: frames of camera motion
    uint32_t flickerFrozen =
        600;  // --flicker-frozen N: frozen frames after the motion; the LAST one is the converged reference (>= 4)
    uint32_t flickerHold = 30;  // --flicker-hold N: frames the camera holds at each pose of the slow motion reference
                                // pass (0 = no reference pass)
    float flickerThreshold = 0.02F;  // --flicker-threshold T: a pixel counts as flickering above this luma step (0..1)
    float flickerDark = 0.25F;       // --flicker-dark L: pixels below this luma are the "dark" set
    std::string flickerWindow =
        "follow";  // --flicker-window follow|static|scroll: follow = the probe windows follow the (moving) camera;
    bool flickerSaveAll = false;   // --flicker-save-all: write every measured frame as PNG
    bool flickerSaveGeom = false;  // --flicker-save-geom: with --flicker-save-all also the world normal and depth views
                                   // of every measured frame (nrm_NNNN.png, dep_NNNN.png)
    bool flickerFreeze = false;  // --flicker-freeze: the probes stop updating after the warm up (isolates the sampling:
                                 // only the camera / windows change)
    bool flickerAutoExposure =
        false;  // --flicker-auto-exposure: leave the auto exposure running (default: frozen after the warm up)
    std::optional<float> fixedExposure;  // --fixed-exposure V: no auto exposure, the tonemap exposure is V (x the
                                         // compensation is NOT applied)
    std::array<float, 3> cameraDrift{
        0.0F, 0.0F,
        0.0F};  // --camera-drift x,y,z: world velocity of the flicker camera (units per second); all zero: 1.5 forward
    float cameraSpinDegPerSec = 0.0F;  // --camera-spin D: yaw rate of the flicker camera in degrees per second
    std::optional<std::array<uint32_t, 2>> size;  // --size WxH: render size of a headless run (default 1280x720)
    bool gpuTiming = false;     // --gpu-timing: print the average GPU time of the frame and of the shading pass at exit
                                // (timestamp queries)
    bool rgDump = false;        // --rg-dump: print the full compiled render graph once (resources, lifetimes, bytes,
                                // culled passes)
    bool rgAlias = false;       // --rg-alias: let the executor bind transients to shared alias blocks
    bool frameDump = false;     // --frame-dump [path]: write the structural frame description once
    std::string frameDumpPath;  // empty = stdout
    bool dryRun = false;        // --dry-run: compile/dump the frame in declare mode without a device
    std::vector<ToggleSpec> toggles;   // --toggle <name>@<frame> (repeatable)
    uint32_t toggleEvery = 0;          // --toggle-every <n>: toggle toggleName every n frames
    std::string toggleName;            // --toggle-name <name>
    std::optional<uint32_t> resizeAt;  // --resize-at <frame>: one headless resize to half the initial extent
    std::vector<uint32_t> reloadAt;    // --reload-at <frame> (repeatable): reload the scene/clear histories
    QualityTier tier = QualityTier::Raster;
    TransparencyMode transparencyMode = TransparencyMode::LegacyCutout;
    bool reflectionDenoise = true;
    bool oit = false;
    bool transparentShadows = false;
    bool taaTransparent = false;
    uint32_t reflectionScale = 2;
    float reflectionRoughnessCut = 0.4F;
    uint32_t reflectionRays = 2;
    uint32_t ssrSteps = 32;
    uint32_t maxTransmissiveEvents = 2;  // --glass-events <n>: transmissive surfaces the RT refraction ray may pass
    uint32_t maxGlassLayers =
        2;  // --glass-layers <n>: glass volumes a shadow ray may cross (one closed pane = 1 volume)
    bool clearcoatDualLobe = true;
    bool glassReflection = true;  // --no-glass-reflection: trace the glass specular lobe instead of the probe estimate
    float reflectionBlend = 0.1F;
    float leakTolerance = 0.15F;

    // Not a CLI flag.
    std::optional<CameraPathBounds> sceneBounds;
};

class SceneRuntime;
class View;

// Layered settings: defaults -> CLI -> scene -> view.
auto defaultRenderSettings() -> RenderSettings;
// `args` excludes the program name (pass argv + 1). On failure returns a human readable message.
auto parseRenderSettings(std::span<const char* const> args) -> std::expected<RenderSettings, std::string>;
void applySceneSettings(RenderSettings& settings, const SceneRuntime& scene);
void applyViewSettings(RenderSettings& settings, const View& view);
