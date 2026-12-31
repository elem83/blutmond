#include "settings.hpp"

#include <charconv>
#include <cmath>

#include "scene/scene_merge.hpp"
#include "scene/scene_runtime.hpp"
#include "shared/lights.inl"
#include "shared/types.inl"
#include "view.hpp"

#include <array>
#include <format>
#include <string_view>
#include <system_error>

namespace {

template <typename T>
auto parseNumber(std::string_view flag, std::string_view text, T& out) -> std::expected<void, std::string> {
    T value{};
    const char* const end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), end, value);
    if (ec != std::errc{} || ptr != end || text.empty()) {
        return std::unexpected(std::format("{}: invalid number '{}'", flag, text));
    }
    out = value;
    return {};
}

auto parseAngle(std::string_view flag, std::string_view text, float lo, float hi, std::optional<float>& out)
    -> std::expected<void, std::string> {
    float value = 0.0F;
    if (auto r = parseNumber(flag, text, value); !r) {
        return r;
    }
    if (!std::isfinite(value) || value < lo || value > hi) {
        return std::unexpected(std::format("{}: '{}' is not a finite angle in [{}, {}] degrees", flag, text, lo, hi));
    }
    out = value;
    return {};
}

// "x,y,z": three finite floats separated by commas.
auto parseVec3(std::string_view flag, std::string_view text) -> std::expected<std::array<float, 3>, std::string> {
    std::array<float, 3> out{};
    std::string_view rest = text;
    for (size_t k = 0; k < 3; ++k) {
        const size_t comma = rest.find(',');
        if ((k < 2) == (comma == std::string_view::npos)) {
            return std::unexpected(std::format("{}: '{}' is not three comma separated numbers (x,y,z)", flag, text));
        }
        if (auto r = parseNumber(flag, rest.substr(0, comma), out[k]); !r) {
            return std::unexpected(r.error());
        }
        if (!std::isfinite(out[k])) {
            return std::unexpected(std::format("{}: '{}' must be finite", flag, text));
        }
        if (k < 2) {
            rest.remove_prefix(comma + 1);
        }
    }
    return out;
}

auto isToggleName(std::string_view name) -> bool {
    return name == "taa" || name == "gtao" || name == "bloom" || name == "shadows" || name == "pgi" || name == "hiz" ||
           name == "cull" || name == "exposure" || name == "debug-view" || name == "bloom-strength";
}

}  // namespace

auto defaultRenderSettings() -> RenderSettings {
    return {};
}

auto parseRenderSettings(std::span<const char* const> args) -> std::expected<RenderSettings, std::string> {
    RenderSettings opts = defaultRenderSettings();
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string_view arg = args[i];

        auto value = [&]() -> std::expected<std::string_view, std::string> {
            if (i + 1 >= args.size()) {
                return std::unexpected(std::format("{}: missing value", arg));
            }
            return std::string_view{args[++i]};
        };

        if (arg == "--camera-path") {
            opts.cameraPath = true;
        } else if (arg == "--validation-strict") {
            opts.validationStrict = true;
        } else if (arg == "--headless") {
            opts.headless = true;
        } else if (arg == "--post-shader") {
            auto v = value();
            if (!v) {
                return std::unexpected(v.error());
            }
            opts.postShaders.emplace_back(*v);
        } else if (arg == "--material-shader") {
            auto v = value();
            if (!v) {
                return std::unexpected(v.error());
            }
            opts.materialShader = std::string{*v};
        } else if (arg == "--vertex-shader") {
            auto v = value();
            if (!v) {
                return std::unexpected(v.error());
            }
            opts.vertexShader = std::string{*v};
        } else if (arg == "--adopt-own-device") {
            opts.adoptOwnDevice = true;
        } else if (arg == "--panel-test") {
            opts.panelTest = true;
        } else if (arg == "--deterministic") {
            opts.deterministic = true;
        } else if (arg == "--no-hiz") {
            opts.noHiz = true;
        } else if (arg == "--sun-only") {
            opts.sunOnly = true;
        } else if (arg == "--flat-albedo") {
            opts.flatAlbedo = true;
        } else if (arg == "--no-ambient") {
            opts.noAmbient = true;
        } else if (arg == "--no-shadows") {
            opts.noShadows = true;
        } else if (arg == "--no-rt") {
            opts.noRt = true;
        } else if (arg == "--no-anim") {
            opts.noAnim = true;
        } else if (arg == "--bc-encode") {
            opts.bcEncode = true;
        } else if (arg == "--bc-cook") {
            opts.bcCook = true;
        } else if (arg == "--bc") {
            opts.bc = true;
        } else if (arg == "--no-bc") {
            opts.bc = false;
        } else if (arg == "--no-cache") {
            opts.useAssetCache = false;
        } else if (arg == "--rebuild-cache") {
            opts.rebuildAssetCache = true;
        } else if (arg == "--soft-shadows") {
        } else if (arg == "--hard-shadows") {
            opts.hardShadows = true;
        } else if (arg == "--shadow-temporal") {
            opts.shadowTemporal = true;
        } else if (arg == "--no-shadow-skip") {
            opts.noShadowSkip = true;
        } else if (arg == "--no-shadow-temporal") {
            opts.noShadowTemporal = true;
        } else if (arg == "--no-ao") {
            opts.noAo = true;
        } else if (arg == "--ao-only") {
            opts.aoOnly = true;
        } else if (arg == "--sponza-addons") {
            opts.sponzaAddons = true;
        } else if (arg == "--no-bloom") {
            opts.noBloom = true;
        } else if (arg == "--no-volumetrics") {
            opts.noVolumetrics = true;
        } else if (arg == "--volumetric-punctual-shadows") {
            opts.volumetric.punctualShadows = true;
        } else if (arg == "--no-reflection-denoise") {
            opts.reflectionDenoise = false;
        } else if (arg == "--no-clearcoat-dual-lobe") {
            opts.clearcoatDualLobe = false;
        } else if (arg == "--no-glass-reflection") {
            opts.glassReflection = false;
        } else if (arg == "--transparent-shadows") {
            opts.transparentShadows = true;
        } else if (arg == "--taa-transparent") {
            opts.taaTransparent = true;
        } else if (arg == "--no-taa-transparent") {
            opts.taaTransparent = false;
        } else if (arg == "--no-gi" || arg == "--no-pgi") {
            opts.noGi = true;
        } else if (arg == "--gi-dump-rays") {
            opts.giDump = true;
            opts.giDumpRays = true;
        } else if (arg == "--gi-dump") {
            opts.giDump = true;
        } else if (arg == "--gi-only") {
            opts.giOnly = true;
        } else if (arg == "--taa") {
            opts.taa = true;
        } else if (arg == "--no-taa") {
            opts.taa = false;
        } else if (arg == "--rg-dump") {
            opts.rgDump = true;
        } else if (arg == "--frame-dump") {
            opts.frameDump = true;
            if (i + 1 < args.size()) {
                const std::string_view next = args[i + 1];
                if (!next.starts_with("--")) {
                    opts.frameDumpPath = std::string{args[++i]};
                }
            }
        } else if (arg == "--dry-run") {
            opts.dryRun = true;
        } else if (arg == "--rg-alias") {
            opts.rgAlias = true;
        } else if (arg == "--gpu-timing") {
            opts.gpuTiming = true;
        } else if (arg == "--flicker-save-geom") {
            opts.flickerSaveGeom = true;
        } else if (arg == "--flicker-save-all") {
            opts.flickerSaveAll = true;
        } else if (arg == "--flicker-freeze") {
            opts.flickerFreeze = true;
        } else if (arg == "--flicker-auto-exposure") {
            opts.flickerAutoExposure = true;
        } else if (arg == "--toggle") {
            auto v = value();
            if (!v) {
                return std::unexpected(v.error());
            }
            const size_t at = v->find('@');
            if (at == std::string_view::npos) {
                return std::unexpected(std::format("{}: expected <name>@<frame>, got '{}'", arg, *v));
            }
            const std::string_view name = v->substr(0, at);
            if (!isToggleName(name)) {
                return std::unexpected(std::format(
                    "{}: unknown toggle '{}' (known: bloom, bloom-strength, cull, debug-view, exposure, gtao, hiz, "
                    "pgi, shadows, taa)",
                    arg, name));
            }
            ToggleSpec spec;
            spec.name = std::string{name};
            if (auto r = parseNumber(arg, v->substr(at + 1), spec.frame); !r) {
                return std::unexpected(r.error());
            }
            opts.toggles.push_back(std::move(spec));
        } else if (arg == "--toggle-every") {
            auto v = value();
            if (!v) {
                return std::unexpected(v.error());
            }
            if (auto r = parseNumber(arg, *v, opts.toggleEvery); !r) {
                return std::unexpected(r.error());
            }
            if (opts.toggleEvery == 0) {
                return std::unexpected(std::format("{}: must be at least 1", arg));
            }
        } else if (arg == "--toggle-name") {
            auto v = value();
            if (!v) {
                return std::unexpected(v.error());
            }
            if (!isToggleName(*v)) {
                return std::unexpected(std::format(
                    "{}: unknown toggle '{}' (known: bloom, bloom-strength, cull, debug-view, exposure, gtao, hiz, "
                    "pgi, shadows, taa)",
                    arg, *v));
            }
            opts.toggleName = std::string{*v};
        } else if (arg == "--resize-at") {
            auto v = value();
            if (!v) {
                return std::unexpected(v.error());
            }
            uint32_t frame = 0;
            if (auto r = parseNumber(arg, *v, frame); !r) {
                return std::unexpected(r.error());
            }
            opts.resizeAt = frame;
        } else if (arg == "--reload-at") {
            auto v = value();
            if (!v) {
                return std::unexpected(v.error());
            }
            uint32_t frame = 0;
            if (auto r = parseNumber(arg, *v, frame); !r) {
                return std::unexpected(r.error());
            }
            opts.reloadAt.push_back(frame);
        } else if (arg == "--scene" || arg == "--scene-add" || arg == "--frame" || arg == "--screenshot" ||
                   arg == "--frames" || arg == "--debug-view" || arg == "--max-texture-size" || arg == "--cache-dir" ||
                   arg == "--hiz-mip" || arg == "--cull-settings" || arg == "--lod-threshold" ||
                   arg == "--sun-elevation" || arg == "--sun-azimuth" || arg == "--camera-pitch" ||
                   arg == "--camera-yaw" || arg == "--camera-pos" || arg == "--exposure-comp" || arg == "--shot" ||
                   arg == "--size" || arg == "--taa-samples" || arg == "--shadow-rays" || arg == "--shadow-filter" ||
                   arg == "--shadow-scale" || arg == "--shadow-debug" || arg == "--sun-angle" || arg == "--csm-size" ||
                   arg == "--csm-cascades" || arg == "--csm-distance" ||
                   arg == "--taa-sharpen" || arg == "--bloom-strength" || arg == "--taa-debug" || arg == "--pgi" ||
                   arg == "--volumetric-density" || arg == "--volumetric-range" ||
                   arg == "--volumetric-anisotropy" || arg == "--volumetric-height-falloff" ||
                   arg == "--volumetric-height" || arg == "--volumetric-ambient" ||
                   arg == "--volumetric-sun" || arg == "--volumetric-blend" ||
                   arg == "--volumetric-res" ||
                   arg == "--gi-debug" || arg == "--gi-probes" || arg == "--ao-quality" || arg == "--ao-radius" ||
                   arg == "--debug-lights" || arg == "--mutate-test" || arg == "--asset-test" ||
                   arg == "--ao-falloff" || arg == "--ao-power" || arg == "--ao-thin" || arg == "--ao-denoise" ||
                   arg == "--ao-scale" || arg == "--gi-mode" || arg == "--upscaler" || arg == "--fsr-quality" || arg == "--glass-layers" || arg == "--glass-events" || arg == "--flicker" ||
                   arg == "--flicker-warmup" || arg == "--flicker-move" || arg == "--flicker-frozen" ||
                   arg == "--flicker-hold" || arg == "--flicker-window" || arg == "--flicker-threshold" ||
                   arg == "--flicker-dark" || arg == "--fixed-exposure" || arg == "--camera-drift" ||
                   arg == "--camera-spin" || arg == "--tier" || arg == "--reflection-scale" ||
                   arg == "--reflection-roughness-cut" || arg == "--reflection-rays" || arg == "--reflection-blend" ||
                   arg == "--ssr-steps" || arg == "--transparency" || arg == "--leak-tolerance" ||
                    arg == "--anim-clip" || arg == "--anim-clip2" || arg == "--anim-blend" || arg == "--anim-speed" ||
                    arg == "--anim-mode" || arg == "--anim-root-motion" || arg == "--screenshot-every") {
            auto v = value();
            if (!v) {
                return std::unexpected(v.error());
            }
            if (arg == "--frame") {
                opts.frameId = *v;
            } else if (arg == "--scene" || arg == "--scene-add") {
                for (std::string& path : expandSceneSpec(*v)) {
                    if (opts.scene.empty() && arg == "--scene") {
                        opts.scene = std::move(path);
                    } else {
                        opts.sceneAdds.push_back(std::move(path));
                    }
                }
            } else if (arg == "--screenshot") {
                opts.screenshot = *v;
            } else if (arg == "--frames") {
                if (auto r = parseNumber(arg, *v, opts.frames); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--hiz-mip") {
                if (auto r = parseNumber(arg, *v, opts.hizMip); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--cull-settings") {
                if (auto r = parseNumber(arg, *v, opts.cullSettings); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--lod-threshold") {
                if (auto r = parseNumber(arg, *v, opts.lodThreshold); !r) {
                    return std::unexpected(r.error());
                }
                if (!(opts.lodThreshold >= 0.0F)) {
                    return std::unexpected(std::format("{}: must not be negative", arg));
                }
            } else if (arg == "--sun-elevation") {
                if (auto r = parseAngle(arg, *v, -90.0F, 90.0F, opts.sunElevationDeg); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--sun-azimuth") {
                if (auto r = parseAngle(arg, *v, -36000.0F, 36000.0F, opts.sunAzimuthDeg); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--camera-pitch") {
                if (auto r = parseAngle(arg, *v, -90.0F, 90.0F, opts.cameraPitchDeg); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--camera-yaw") {
                if (auto r = parseAngle(arg, *v, -36000.0F, 36000.0F, opts.cameraYawDeg); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--camera-pos") {
                auto p = parseVec3(arg, *v);
                if (!p) {
                    return std::unexpected(p.error());
                }
                opts.cameraPos = *p;
            } else if (arg == "--exposure-comp") {
                if (auto r = parseNumber(arg, *v, opts.exposureCompEv); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.exposureCompEv) || opts.exposureCompEv < -10.0F ||
                    opts.exposureCompEv > 10.0F) {
                    return std::unexpected(std::format("{}: '{}' is not a finite EV in [-10, 10]", arg, *v));
                }
            } else if (arg == "--shot") {
                if (!findShot(*v)) {
                    return std::unexpected(std::format("{}: unknown shot '{}' (known: {})", arg, *v, shotNames()));
                }
                opts.shot = *v;
            } else if (arg == "--anim-clip") {
                if (auto r = parseNumber(arg, *v, opts.animClip); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--anim-clip2") {
                if (auto r = parseNumber(arg, *v, opts.animClip2); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--anim-blend") {
                if (auto r = parseNumber(arg, *v, opts.animBlend); !r) {
                    return std::unexpected(r.error());
                }
                if (!(opts.animBlend >= 0.0F && opts.animBlend <= 1.0F)) {
                    return std::unexpected(std::format("{}: must be in [0, 1]", arg));
                }
            } else if (arg == "--anim-speed") {
                if (auto r = parseNumber(arg, *v, opts.animSpeed); !r) {
                    return std::unexpected(r.error());
                }
                if (!(opts.animSpeed > 0.0F)) {
                    return std::unexpected(std::format("{}: must be positive", arg));
                }
            } else if (arg == "--anim-mode") {
                if (*v != "loop" && *v != "once" && *v != "pingpong") {
                    return std::unexpected(std::format("{}: expected loop, once or pingpong", arg));
                }
                opts.animMode = *v;
            } else if (arg == "--anim-root-motion") {
                if (auto r = parseNumber(arg, *v, opts.animRootMotion); !r) {
                    return std::unexpected(r.error());
                }
                if (!(opts.animRootMotion >= 0.0F && opts.animRootMotion <= 1.0F)) {
                    return std::unexpected(std::format("{}: must be in [0, 1]", arg));
                }
            } else if (arg == "--screenshot-every") {
                if (auto r = parseNumber(arg, *v, opts.screenshotEvery); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.screenshotEvery == 0 || opts.screenshotEvery > 10000) {
                    return std::unexpected(std::format("{}: must be in [1, 10000]", arg));
                }
            } else if (arg == "--glass-events") {
                if (auto r = parseNumber(arg, *v, opts.maxTransmissiveEvents); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.maxTransmissiveEvents < 1 || opts.maxTransmissiveEvents > 32) {
                    return std::unexpected(std::format("{}: must be in [1, 32]", arg));
                }
            } else if (arg == "--glass-layers") {
                if (auto r = parseNumber(arg, *v, opts.maxGlassLayers); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.maxGlassLayers < 1 || opts.maxGlassLayers > 32) {
                    return std::unexpected(std::format("{}: must be in [1, 32]", arg));
                }
            } else if (arg == "--shadow-rays") {
                if (auto r = parseNumber(arg, *v, opts.shadowRays); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.shadowRays < 1 || opts.shadowRays > kShadowMaxRays) {
                    return std::unexpected(std::format("{}: must be in [1, {}]", arg, kShadowMaxRays));
                }
                opts.shadowRaysSet = true;
            } else if (arg == "--shadow-filter") {
                if (auto r = parseNumber(arg, *v, opts.shadowFilter); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.shadowFilter > kShadowMaxFilter) {
                    return std::unexpected(std::format("{}: must be in [0, {}]", arg, kShadowMaxFilter));
                }
            } else if (arg == "--shadow-debug") {
                if (auto r = parseNumber(arg, *v, opts.shadowDebug); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.shadowDebug > 4) {
                    return std::unexpected(std::format("{}: must be in [0, 4]", arg));
                }
            } else if (arg == "--transparency") {
                if (*v == "forward") {
                    opts.transparencyMode = TransparencyMode::Forward;
                } else if (*v == "legacy" || *v == "cutout") {
                    opts.transparencyMode = TransparencyMode::LegacyCutout;
                } else {
                    return std::unexpected(std::format("{}: expected 'legacy' or 'forward', got '{}'", arg, *v));
                }
            } else if (arg == "--leak-tolerance") {
                if (auto r = parseNumber(arg, *v, opts.leakTolerance); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.leakTolerance) || opts.leakTolerance < 0.0F || opts.leakTolerance > 1.0F) {
                    return std::unexpected(std::format("{}: must be in [0, 1]", arg));
                }
            } else if (arg == "--tier") {
                uint32_t tier = 0;
                if (auto r = parseNumber(arg, *v, tier); !r) {
                    return std::unexpected(r.error());
                }
                if (tier > 3) {
                    return std::unexpected(std::format("{}: must be in [0, 3]", arg));
                }
                opts.tier = static_cast<QualityTier>(tier);
            } else if (arg == "--reflection-scale") {
                if (auto r = parseNumber(arg, *v, opts.reflectionScale); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.reflectionScale != 1 && opts.reflectionScale != 2) {
                    return std::unexpected(std::format("{}: must be 1 (full resolution) or 2 (half)", arg));
                }
            } else if (arg == "--reflection-roughness-cut") {
                if (auto r = parseNumber(arg, *v, opts.reflectionRoughnessCut); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.reflectionRoughnessCut) || opts.reflectionRoughnessCut < 0.0F ||
                    opts.reflectionRoughnessCut > 1.0F) {
                    return std::unexpected(std::format("{}: '{}' is not in [0, 1]", arg, *v));
                }
            } else if (arg == "--reflection-rays") {
                if (auto r = parseNumber(arg, *v, opts.reflectionRays); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.reflectionRays < 1 || opts.reflectionRays > 4) {
                    return std::unexpected(std::format("{}: must be in [1, 4]", arg));
                }
            } else if (arg == "--reflection-blend") {
                if (auto r = parseNumber(arg, *v, opts.reflectionBlend); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.reflectionBlend) || opts.reflectionBlend < 0.0F ||
                    opts.reflectionBlend > 1.0F) {
                    return std::unexpected(std::format("{}: '{}' is not in [0, 1]", arg, *v));
                }
            } else if (arg == "--ssr-steps") {
                if (auto r = parseNumber(arg, *v, opts.ssrSteps); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.ssrSteps < 8 || opts.ssrSteps > 64) {
                    return std::unexpected(std::format("{}: must be in [8, 64]", arg));
                }
            } else if (arg == "--shadow-scale") {
                if (auto r = parseNumber(arg, *v, opts.shadowScale); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.shadowScale != 1 && opts.shadowScale != 2) {
                    return std::unexpected(std::format("{}: must be 1 (full resolution) or 2 (half)", arg));
                }
            } else if (arg == "--sun-angle") {
                if (auto r = parseNumber(arg, *v, opts.sunAngleDeg); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.sunAngleDeg) || opts.sunAngleDeg < 0.0F ||
                    opts.sunAngleDeg > kShadowMaxSunAngleDeg) {
                    return std::unexpected(std::format("{}: '{}' is not a finite angle in [0, {}] degrees", arg, *v,
                                                       kShadowMaxSunAngleDeg));
                }
            } else if (arg == "--csm-size") {
                if (auto r = parseNumber(arg, *v, opts.csmSize); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.csmSize < 256 || opts.csmSize > 4096 || (opts.csmSize & (opts.csmSize - 1)) != 0) {
                    return std::unexpected(std::format("{}: must be a power of two in [256, 4096]", arg));
                }
            } else if (arg == "--csm-cascades") {
                if (auto r = parseNumber(arg, *v, opts.csmCascades); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.csmCascades < 1 || opts.csmCascades > 4) {
                    return std::unexpected(std::format("{}: must be in [1, 4]", arg));
                }
            } else if (arg == "--csm-distance") {
                if (auto r = parseNumber(arg, *v, opts.csmDistance); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.csmDistance) || opts.csmDistance < 0.0F || opts.csmDistance > 500.0F) {
                    return std::unexpected(std::format("{}: must be in [0, 500]", arg));
                }
            } else if (arg == "--ao-quality") {
                if (auto r = parseNumber(arg, *v, opts.aoQuality); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.aoQuality > kGtaoMaxQuality) {
                    return std::unexpected(std::format("{}: must be in [0, {}]", arg, kGtaoMaxQuality));
                }
            } else if (arg == "--ao-radius") {
                if (auto r = parseNumber(arg, *v, opts.aoRadius); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.aoRadius) || opts.aoRadius <= 0.0F || opts.aoRadius > 100.0F) {
                    return std::unexpected(std::format("{}: '{}' is not a radius in (0, 100] world units", arg, *v));
                }
            } else if (arg == "--ao-falloff") {
                if (auto r = parseNumber(arg, *v, opts.aoFalloff); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.aoFalloff) || opts.aoFalloff < 0.01F || opts.aoFalloff > 1.0F) {
                    return std::unexpected(std::format("{}: '{}' is not in [0.01, 1]", arg, *v));
                }
            } else if (arg == "--ao-power") {
                if (auto r = parseNumber(arg, *v, opts.aoPower); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.aoPower) || opts.aoPower < 0.5F || opts.aoPower > 5.0F) {
                    return std::unexpected(std::format("{}: '{}' is not in [0.5, 5]", arg, *v));
                }
            } else if (arg == "--ao-thin") {
                if (auto r = parseNumber(arg, *v, opts.aoThin); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.aoThin) || opts.aoThin < 0.0F || opts.aoThin > 0.7F) {
                    return std::unexpected(std::format("{}: '{}' is not in [0, 0.7]", arg, *v));
                }
            } else if (arg == "--ao-denoise") {
                if (auto r = parseNumber(arg, *v, opts.aoDenoise); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.aoDenoise > kGtaoMaxDenoise) {
                    return std::unexpected(std::format("{}: must be in [0, {}]", arg, kGtaoMaxDenoise));
                }
            } else if (arg == "--ao-scale") {
                if (auto r = parseNumber(arg, *v, opts.aoScale); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.aoScale != 1 && opts.aoScale != 2) {
                    return std::unexpected(std::format("{}: must be 1 (full resolution) or 2 (half)", arg));
                }
            } else if (arg == "--gi-mode") {
                if (*v == "rt") {
                    opts.giMode = GiMode::Rt;
                } else if (*v == "brixelizer") {
                    opts.giMode = GiMode::Brixelizer;
                } else {
                    return std::unexpected(std::format("{}: '{}' is not rt or brixelizer", arg, *v));
                }
            } else if (arg == "--upscaler") {
                if (*v == "off") {
                    opts.upscalerMode = UpscalerMode::Off;
                } else if (*v == "fsr4") {
                    opts.upscalerMode = UpscalerMode::Fsr4;
                } else if (*v == "fsr3") {
                    opts.upscalerMode = UpscalerMode::Fsr3;
                } else {
                    return std::unexpected(std::format("{}: '{}' is not off, fsr4 or fsr3", arg, *v));
                }
            } else if (arg == "--fsr-quality") {
                if (*v == "nativeaa") {
                    opts.fsrQuality = FsrQuality::NativeAA;
                } else if (*v == "quality") {
                    opts.fsrQuality = FsrQuality::Quality;
                } else if (*v == "balanced") {
                    opts.fsrQuality = FsrQuality::Balanced;
                } else if (*v == "performance") {
                    opts.fsrQuality = FsrQuality::Performance;
                } else if (*v == "ultra-performance") {
                    opts.fsrQuality = FsrQuality::UltraPerformance;
                } else {
                    return std::unexpected(std::format("{}: '{}' is not nativeaa, quality, balanced, performance or ultra-performance", arg, *v));
                }
            } else if (arg == "--flicker") {
                opts.flickerDir = *v;
            } else if (arg == "--flicker-warmup") {
                if (auto r = parseNumber(arg, *v, opts.flickerWarmup); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--flicker-move") {
                if (auto r = parseNumber(arg, *v, opts.flickerMove); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--flicker-frozen") {
                if (auto r = parseNumber(arg, *v, opts.flickerFrozen); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.flickerFrozen < 4) {
                    return std::unexpected(std::format("{}: must be at least 4", arg));
                }
            } else if (arg == "--flicker-window") {
                if (*v != "follow" && *v != "static" && *v != "scroll") {
                    return std::unexpected(std::format("{}: '{}' is not follow, static or scroll", arg, *v));
                }
                opts.flickerWindow = *v;
            } else if (arg == "--flicker-hold") {
                if (auto r = parseNumber(arg, *v, opts.flickerHold); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--flicker-threshold") {
                if (auto r = parseNumber(arg, *v, opts.flickerThreshold); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.flickerThreshold) || opts.flickerThreshold < 0.0F ||
                    opts.flickerThreshold > 1.0F) {
                    return std::unexpected(std::format("{}: '{}' is not in [0, 1]", arg, *v));
                }
            } else if (arg == "--flicker-dark") {
                if (auto r = parseNumber(arg, *v, opts.flickerDark); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.flickerDark) || opts.flickerDark <= 0.0F || opts.flickerDark > 1.0F) {
                    return std::unexpected(std::format("{}: '{}' is not in (0, 1]", arg, *v));
                }
            } else if (arg == "--fixed-exposure") {
                float e = 0.0F;
                if (auto r = parseNumber(arg, *v, e); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(e) || e <= 0.0F || e > 1.0e4F) {
                    return std::unexpected(std::format("{}: '{}' is not a finite exposure in (0, 10000]", arg, *v));
                }
                opts.fixedExposure = e;
            } else if (arg == "--camera-drift") {
                auto p = parseVec3(arg, *v);
                if (!p) {
                    return std::unexpected(p.error());
                }
                opts.cameraDrift = *p;
            } else if (arg == "--camera-spin") {
                if (auto r = parseNumber(arg, *v, opts.cameraSpinDegPerSec); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.cameraSpinDegPerSec)) {
                    return std::unexpected(std::format("{}: '{}' must be finite", arg, *v));
                }
            } else if (arg == "--taa-samples") {
                if (auto r = parseNumber(arg, *v, opts.taaSamples); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.taaSamples < 1 || opts.taaSamples > 64) {
                    return std::unexpected(std::format("{}: must be in [1, 64]", arg));
                }
            } else if (arg == "--taa-sharpen") {
                if (auto r = parseNumber(arg, *v, opts.taaSharpen); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.taaSharpen) || opts.taaSharpen < 0.0F || opts.taaSharpen > 1.0F) {
                    return std::unexpected(std::format("{}: '{}' is not in [0, 1]", arg, *v));
                }
            } else if (arg == "--bloom-strength") {
                if (auto r = parseNumber(arg, *v, opts.bloomStrength); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.bloomStrength) || opts.bloomStrength < 0.0F ||
                    opts.bloomStrength > kBloomMaxStrength) {
                    return std::unexpected(std::format("{}: '{}' is not in [0, 1]", arg, *v));
                }
            } else if (arg == "--taa-debug") {
                if (auto r = parseNumber(arg, *v, opts.taaDebug); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.taaDebug > 2) {
                    return std::unexpected(
                        std::format("{}: must be 0 (off), 1 (velocity) or 2 (history rejection)", arg));
                }
            } else if (arg == "--gi-debug") {
                if (auto r = parseNumber(arg, *v, opts.giDebug); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.giDebug > 15) {
                    return std::unexpected(std::format("{}: must be in [0, 15]", arg));
                }
            } else if (arg == "--gi-probes") {
                uint32_t cascade = 0;
                if (auto r = parseNumber(arg, *v, cascade); !r) {
                    return std::unexpected(r.error());
                }
                opts.giProbes = cascade;
            } else if (arg == "--debug-lights") {
                if (auto r = parseNumber(arg, *v, opts.debugLights); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.debugLights > MAX_LIGHTS) {
                    return std::unexpected(std::format("{}: must be in [0, {}]", arg, MAX_LIGHTS));
                }
            } else if (arg == "--mutate-test") {
                if (auto r = parseNumber(arg, *v, opts.mutateTest); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--pgi") {
                if (auto err = pgi::parseTune(*v, opts.pgi)) {
                    return std::unexpected(*err);
                }
            } else if (arg == "--volumetric-density") {
                if (auto r = parseNumber(arg, *v, opts.volumetric.density); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.volumetric.density) || opts.volumetric.density < 0.0F) {
                    return std::unexpected(std::format("{}: '{}' must be >= 0", arg, *v));
                }
            } else if (arg == "--volumetric-range") {
                if (auto r = parseNumber(arg, *v, opts.volumetric.range); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.volumetric.range) || opts.volumetric.range <= 1.0F) {
                    return std::unexpected(std::format("{}: '{}' must be > 1", arg, *v));
                }
            } else if (arg == "--volumetric-anisotropy") {
                if (auto r = parseNumber(arg, *v, opts.volumetric.anisotropy); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.volumetric.anisotropy) || opts.volumetric.anisotropy < -0.95F ||
                    opts.volumetric.anisotropy > 0.95F) {
                    return std::unexpected(std::format("{}: '{}' must be in [-0.95, 0.95]", arg, *v));
                }
            } else if (arg == "--volumetric-height-falloff") {
                if (auto r = parseNumber(arg, *v, opts.volumetric.heightFalloff); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.volumetric.heightFalloff) || opts.volumetric.heightFalloff < 0.0F) {
                    return std::unexpected(std::format("{}: '{}' must be >= 0", arg, *v));
                }
            } else if (arg == "--volumetric-height") {
                if (auto r = parseNumber(arg, *v, opts.volumetric.baseHeight); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.volumetric.baseHeight)) {
                    return std::unexpected(std::format("{}: '{}' must be finite", arg, *v));
                }
            } else if (arg == "--volumetric-ambient") {
                if (auto r = parseNumber(arg, *v, opts.volumetric.ambientScale); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.volumetric.ambientScale) || opts.volumetric.ambientScale < 0.0F) {
                    return std::unexpected(std::format("{}: '{}' must be >= 0", arg, *v));
                }
            } else if (arg == "--volumetric-sun") {
                if (auto r = parseNumber(arg, *v, opts.volumetric.sunScale); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.volumetric.sunScale) || opts.volumetric.sunScale < 0.0F) {
                    return std::unexpected(std::format("{}: '{}' must be >= 0", arg, *v));
                }
            } else if (arg == "--volumetric-blend") {
                if (auto r = parseNumber(arg, *v, opts.volumetric.temporalBlend); !r) {
                    return std::unexpected(r.error());
                }
                if (!std::isfinite(opts.volumetric.temporalBlend) || opts.volumetric.temporalBlend < 0.01F ||
                    opts.volumetric.temporalBlend > 1.0F) {
                    return std::unexpected(std::format("{}: '{}' must be in [0.01, 1]", arg, *v));
                }
            } else if (arg == "--volumetric-res") {
                const size_t x1 = v->find('x');
                const size_t x2 = x1 == std::string_view::npos ? std::string_view::npos : v->find('x', x1 + 1);
                if (x1 == std::string_view::npos || x2 == std::string_view::npos) {
                    return std::unexpected(std::format("{}: expected WxHxD, got '{}'", arg, *v));
                }
                uint32_t gx = 0;
                uint32_t gy = 0;
                uint32_t gz = 0;
                if (auto r = parseNumber(arg, v->substr(0, x1), gx); !r) {
                    return std::unexpected(r.error());
                }
                if (auto r = parseNumber(arg, v->substr(x1 + 1, x2 - x1 - 1), gy); !r) {
                    return std::unexpected(r.error());
                }
                if (auto r = parseNumber(arg, v->substr(x2 + 1), gz); !r) {
                    return std::unexpected(r.error());
                }
                if (gx < 16 || gy < 16 || gz < 16 || gx > 512 || gy > 512 || gz > 512) {
                    return std::unexpected(std::format("{}: dimensions must be in [16, 512]", arg));
                }
                opts.volumetric.grid = {gx, gy, gz};
                opts.volumetricGridExplicit = true;
            } else if (arg == "--size") {
                const size_t x = v->find('x');
                std::array<uint32_t, 2> wh{};
                if (x == std::string_view::npos) {
                    return std::unexpected(std::format("{}: expected WxH, got '{}'", arg, *v));
                }
                if (auto r = parseNumber(arg, v->substr(0, x), wh[0]); !r) {
                    return std::unexpected(r.error());
                }
                if (auto r = parseNumber(arg, v->substr(x + 1), wh[1]); !r) {
                    return std::unexpected(r.error());
                }
                if (wh[0] == 0 || wh[1] == 0 || wh[0] > 16384 || wh[1] > 16384) {
                    return std::unexpected(std::format("{}: width and height must be in [1, 16384]", arg));
                }
                opts.size = wh;
            } else if (arg == "--asset-test") {
                if (auto r = parseNumber(arg, *v, opts.assetTest); !r) {
                    return std::unexpected(r.error());
                }
            } else if (arg == "--cache-dir") {
                opts.assetCacheDir = *v;
            } else if (arg == "--max-texture-size") {
                if (auto r = parseNumber(arg, *v, opts.maxTextureSize); !r) {
                    return std::unexpected(r.error());
                }
                if (opts.maxTextureSize == 0) {
                    return std::unexpected(std::format("{}: must be at least 1", arg));
                }
            } else {
                if (auto r = parseNumber(arg, *v, opts.debugView); !r) {
                    return std::unexpected(r.error());
                }
            }
        } else {
            return std::unexpected(std::format("unknown option '{}'", arg));
        }
    }
    if (opts.toggleEvery != 0 && opts.toggleName.empty()) {
        return std::unexpected("--toggle-every: requires --toggle-name <name>");
    }
    if (opts.toggleEvery == 0 && !opts.toggleName.empty()) {
        return std::unexpected("--toggle-name: requires --toggle-every <n>");
    }
    if (opts.deterministic && !opts.flickerDir.empty()) {
        return std::unexpected("--deterministic: not supported with --flicker (the flicker tool drives its own clock)");
    }
    if (!opts.flickerDir.empty() && !opts.size) {
        opts.size = std::array<uint32_t, 2>{960, 540};
    }
    if (opts.panelTest) {
        if (!opts.flickerDir.empty()) {
            return std::unexpected("--panel-test: not supported with --flicker");
        }
        opts.headless = true;
        if (!opts.size) {
            opts.size = std::array<uint32_t, 2>{1920, 1080};
        }
    }
    if (const auto shot = findShot(opts.shot)) {
        applyShot(*shot, opts.cameraPos, opts.cameraYawDeg, opts.cameraPitchDeg, opts.sunElevationDeg,
                  opts.sunAzimuthDeg);
    }
    return opts;
}

void applySceneSettings(RenderSettings& settings, const SceneRuntime& scene) {
    settings.sceneBounds = scene.bounds();
}

void applyViewSettings(RenderSettings& settings, const View& view) {
    settings.debugView = static_cast<int>(view.debugView().view);
    settings.hizMip = view.debugView().hizMip;
}
