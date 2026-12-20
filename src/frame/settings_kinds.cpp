#include "frame/settings_kinds.hpp"

#include <cstdint>
#include <string_view>

namespace frame {

namespace {

constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

void mixBytes(uint64_t& hash, const void* data, const size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= kFnvPrime;
    }
}

template <typename T>
void mix(uint64_t& hash, const T& value) {
    mixBytes(hash, &value, sizeof(T));
}

void mixBool(uint64_t& hash, const bool value) {
    const uint8_t byte = value ? 1U : 0U;
    mix(hash, byte);
}

auto pgiShapeChanged(const pgi::Settings& a, const pgi::Settings& b) -> bool {
    return a.grid != b.grid || a.cascades != b.cascades || a.world != b.world;
}

auto pgiInteriorChanged(const pgi::Settings& a, const pgi::Settings& b) -> bool {
    return a.spacing0 != b.spacing0 || a.traceRes != b.traceRes || a.updateFraction != b.updateFraction ||
           a.hysteresis != b.hysteresis || a.visHysteresis != b.visHysteresis || a.normalBias != b.normalBias ||
           a.viewBias != b.viewBias || a.warmUpdates != b.warmUpdates || a.multiBounce != b.multiBounce ||
           a.maxRadiance != b.maxRadiance || a.ambientFill != b.ambientFill || a.relocate != b.relocate ||
           a.relocMax != b.relocMax || a.relocMinFront != b.relocMinFront || a.offAbove != b.offAbove ||
           a.onBelow != b.onBelow;
}

}  // namespace

auto diffSettings(const RenderSettings& a, const RenderSettings& b) -> SettingsDiff {
    SettingsDiff d;

    // Runtime/tooling: constants, camera/global data or execution policy only.
    d.runtime = d.runtime || a.sunElevationDeg != b.sunElevationDeg || a.sunAzimuthDeg != b.sunAzimuthDeg ||
                a.sunAngleDeg != b.sunAngleDeg || a.exposureCompEv != b.exposureCompEv ||
                a.fixedExposure != b.fixedExposure || a.cameraPitchDeg != b.cameraPitchDeg ||
                a.cameraYawDeg != b.cameraYawDeg || a.cameraPos != b.cameraPos || a.cameraPath != b.cameraPath ||
                a.shot != b.shot || a.taaSharpen != b.taaSharpen || a.taaDebug != b.taaDebug ||
                a.taaSamples != b.taaSamples || a.bloomStrength != b.bloomStrength ||
                a.aoQuality != b.aoQuality || a.aoRadius != b.aoRadius || a.aoFalloff != b.aoFalloff ||
                a.aoPower != b.aoPower || a.aoThin != b.aoThin || a.shadowRays != b.shadowRays ||
                a.shadowRaysSet != b.shadowRaysSet || a.noShadowSkip != b.noShadowSkip ||
                a.noShadowTemporal != b.noShadowTemporal || a.shadowDebug != b.shadowDebug ||
                a.lodThreshold != b.lodThreshold || a.shadowFilter != b.shadowFilter || a.giOnly != b.giOnly ||
                a.giDebug != b.giDebug || a.reflectionRoughnessCut != b.reflectionRoughnessCut ||
                a.reflectionRays != b.reflectionRays || a.ssrSteps != b.ssrSteps ||
                a.maxTransmissiveEvents != b.maxTransmissiveEvents || a.maxGlassLayers != b.maxGlassLayers ||
                a.clearcoatDualLobe != b.clearcoatDualLobe || a.glassReflection != b.glassReflection || a.reflectionBlend != b.reflectionBlend ||
                a.leakTolerance != b.leakTolerance || a.csmDistance != b.csmDistance ||
                a.sunOnly != b.sunOnly || a.flatAlbedo != b.flatAlbedo || a.noAmbient != b.noAmbient ||
                a.frames != b.frames || a.screenshot != b.screenshot || a.gpuTiming != b.gpuTiming ||
                a.rgDump != b.rgDump || a.rgAlias != b.rgAlias || a.frameDump != b.frameDump ||
                a.frameDumpPath != b.frameDumpPath || a.dryRun != b.dryRun ||
                a.validationStrict != b.validationStrict || a.noRt != b.noRt ||
                a.headless != b.headless || a.deterministic != b.deterministic ||
                pgiInteriorChanged(a.pgi, b.pgi) ||
                a.volumetric.range != b.volumetric.range ||
                a.volumetric.density != b.volumetric.density ||
                a.volumetric.heightFalloff != b.volumetric.heightFalloff ||
                a.volumetric.baseHeight != b.volumetric.baseHeight ||
                a.volumetric.color != b.volumetric.color ||
                a.volumetric.anisotropy != b.volumetric.anisotropy ||
                a.volumetric.ambientScale != b.volumetric.ambientScale ||
                a.volumetric.sunScale != b.volumetric.sunScale ||
                a.volumetric.temporalBlend != b.volumetric.temporalBlend ||
                a.volumetric.maxExtinction != b.volumetric.maxExtinction ||
                a.volumetric.ditherStrength != b.volumetric.ditherStrength ||
                a.volumetric.punctualShadows != b.volumetric.punctualShadows;

    // Size: transients/render targets or histories, structure unchanged.
    d.size = d.size || a.size != b.size || a.aoScale != b.aoScale || a.shadowScale != b.shadowScale ||
             a.reflectionScale != b.reflectionScale;

    // Structural: pass presence or pass count.
    d.structural = d.structural || a.frameId != b.frameId || a.noHiz != b.noHiz || a.cullSettings != b.cullSettings ||
                   a.noAo != b.noAo || a.aoDenoise != b.aoDenoise || a.noShadows != b.noShadows ||
                   a.csmSize != b.csmSize || a.csmCascades != b.csmCascades ||
                   a.hardShadows != b.hardShadows || a.shadowTemporal != b.shadowTemporal ||
                   (a.shadowTemporal && a.shadowFilter != b.shadowFilter) || a.noGi != b.noGi ||
                   pgiShapeChanged(a.pgi, b.pgi) || a.noBloom != b.noBloom ||
                   a.noVolumetrics != b.noVolumetrics || a.volumetric.grid != b.volumetric.grid || a.taa != b.taa ||
                   a.debugView != b.debugView || a.giProbes.has_value() != b.giProbes.has_value() ||
                   a.tier != b.tier || a.transparencyMode != b.transparencyMode ||
                   a.reflectionDenoise != b.reflectionDenoise || a.oit != b.oit ||
                   a.transparentShadows != b.transparentShadows || a.taaTransparent != b.taaTransparent;

    d.scene = d.scene || a.scene != b.scene || a.sceneAdds != b.sceneAdds || a.sponzaAddons != b.sponzaAddons ||
              a.maxTextureSize != b.maxTextureSize || a.debugLights != b.debugLights ||
              a.noShadows != b.noShadows;
    return d;
}

auto structuralHash(const std::string_view builderId, const SceneFrameCaps& caps, const RenderSettings& s) -> uint64_t {
    uint64_t h = kFnvOffset;
    mixBytes(h, builderId.data(), builderId.size());
    mixBool(h, caps.hasTlas);
    mixBool(h, caps.hasScene);
    mixBool(h, caps.hasLights);
    if (caps.hasTransmissive) {
        mixBool(h, true);
    }

    mixBool(h, s.noHiz);
    mix(h, s.cullSettings);
    mixBool(h, s.noAo);
    mix(h, s.aoDenoise);
    mixBool(h, s.noShadows);
    mix(h, s.csmSize);
    mix(h, s.csmCascades);
    mixBool(h, s.noAnim);
    mix(h, s.animClip);
    mix(h, s.animClip2);
    mix(h, s.animBlend);
    mix(h, s.animSpeed);
    mixBytes(h, s.animMode.data(), s.animMode.size());
    mix(h, s.animRootMotion);
    mixBool(h, s.hardShadows);
    mixBool(h, s.shadowTemporal);
    if (s.shadowTemporal) {
        mix(h, s.shadowFilter);
    }
    mixBool(h, s.noGi);
    mix(h, s.pgi.grid.x);
    mix(h, s.pgi.grid.y);
    mix(h, s.pgi.grid.z);
    mix(h, s.pgi.cascades);
    mixBool(h, s.pgi.world);
    mixBool(h, s.noBloom);
    mixBool(h, s.noVolumetrics);
    mix(h, s.volumetric.grid.x);
    mix(h, s.volumetric.grid.y);
    mix(h, s.volumetric.grid.z);
    mixBool(h, s.taa);
    mix(h, s.debugView);
    mixBool(h, s.giProbes.has_value());
    if (s.tier != QualityTier::Raster) {
        mix(h, static_cast<uint32_t>(s.tier));
        mixBool(h, s.reflectionDenoise);
    }
    if (s.transparencyMode != TransparencyMode::LegacyCutout) {
        mix(h, static_cast<uint32_t>(s.transparencyMode));
    }
    if (s.transparentShadows) {
        mixBool(h, true);
    }
    return h;
}

}  // namespace frame
