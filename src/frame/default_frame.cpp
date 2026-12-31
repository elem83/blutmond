#include "frame/frame.hpp"
#include "frame/passes/passes.hpp"
#include "frame/view_keys.hpp"

#include "render/brixelizer.hpp"
#include "render/csm_shadow.hpp"
#include "render/globals.hpp"
#include "render/shader_system.hpp"
#include "render/taa_math.hpp"
#include "scene/scene_runtime.hpp"
#include "settings.hpp"
#include "view.hpp"

#include <cmath>

namespace frame {

namespace {

void buildFrame(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings,
                const bool transparency) {
    rg::RenderGraph& graph = builder.graph();
    const gfx::Extent2D extent = builder.extent();
    const uint64_t frameIndex = builder.runtime().frameIndex;
    const uint32_t slot = builder.runtime().frameSlot;
    view.shaders().prepareFrame(slot);
    if (RtScene* rt = scene.rt(); rt != nullptr) {
        if (view.shaders().hasDisplacePipeline()) {
            rt->setDisplacePipeline(view.shaders().displacePipeline(), view.shaders().artistParamSlot(slot),
                                    view.shaders().fallbackVertexParamOffset(),
                                    view.shaders().artistSamplerSlot());
        } else {
            rt->setDisplacePipeline({}, 0, 0, 0);
        }
    }
    gfx::CommandEncoder& cmd = *builder.runtime().tooling.cmd;
    const gfx::TimestampPool timestampPool = builder.runtime().tooling.timestampPool;
    const uint32_t timerBase = builder.runtime().tooling.timestampBase;

    const DebugViewSettings& debugViewSettings = view.debugView();
    const uint32_t debugView =
        debugViewSettings.view == DEBUG_VIEW_TRACE_PRIMARY ? DEBUG_VIEW_FINAL : debugViewSettings.view;
    ScreenImage& ldr = view.ldr();
    RtScene* rt = scene.rt();
    LightsPool* lights = &scene.lights();

    graph.reset();
    graph.setReferenceExtent(extent);

    const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
    const bool taaOn = settings.taa && debugView == DEBUG_VIEW_FINAL;
    uint32_t jitterPhases = settings.taaSamples;
    if (settings.upscalerMode != UpscalerMode::Off && view.fsr().available()) {
        const float dispW = static_cast<float>(view.displayExtent().width);
        const float renW = static_cast<float>(std::max(1U, extent.width));
        const float scale = dispW / renW;
        jitterPhases = std::max(jitterPhases, static_cast<uint32_t>(std::ceil(8.0F * scale * scale)));
    }
    const glm::vec2 jitterPx = taaOn ? taaJitterOffset(frameIndex, jitterPhases) : glm::vec2{0.0F};
    const CameraInfo unjitteredInfo = view.camera().info(aspect);
    const CameraInfo cameraInfo =
        taaOn ? view.camera().info(aspect, taaJitterNdc(jitterPx, {extent.width, extent.height})) : unjitteredInfo;
    const TaaFrame taaFrame{
        .enabled = taaOn,
        .jitter = jitterPx,
        .jitterPrev = view.havePrevCamera ? view.prevJitter : jitterPx,
        .viewProjUnjittered = unjitteredInfo.view_proj,
        .prevViewProjUnjittered = view.havePrevCamera ? view.prevViewProjUnjittered : unjitteredInfo.view_proj,
        .sharpen = taaOn ? settings.taaSharpen : 0.0F,
        .debug = taaOn ? settings.taaDebug : 0U};
    const GPUScenePointers pointers = scene.gpuScenePointers();
    const bool haveTlas = rt != nullptr && rt->hasTlas();
    const bool useCsm = !haveTlas && !settings.noShadows && scene.csm() != nullptr && debugView == DEBUG_VIEW_FINAL;
    SunSettings& sun = view.sun();
    scene.applyEnvironment(sun);
    sun.enableShadows = (haveTlas || useCsm) && !settings.noShadows;
    const bool useShadowChain =
        !settings.noShadows && scene.shadow() != nullptr && haveTlas && debugView == DEBUG_VIEW_FINAL;
    sun.shadowRays = useShadowChain ? settings.effectiveShadowRays() : 0U;
    if (const auto& b = scene.bounds()) {
        sun.shadowMaxT = glm::length(b->max - b->min) + 1.0F;
    } else {
        sun.shadowMaxT = 0.0F;
    }
    const std::optional<float>& frozenExposure = view.frozenExposure();
    sun.exposureState = frozenExposure ? DeviceRef<AutoExposureState>{}
                                        : view.exposure().stateRef(
                                              *view.resources().temporalBuffer(frame::view_keys::kExposureState,
                                                                               frame::TemporalRole::Read));
    sun.exposure = frozenExposure ? *frozenExposure : std::exp2(settings.exposureCompEv);
    const bool useBrix = (settings.giMode == GiMode::Brixelizer || !haveTlas) &&
                         scene.brixelizer() != nullptr && scene.brixelizer()->available();
    const bool usePgi =
        !settings.noGi && scene.pgi() != nullptr && (haveTlas || useBrix) && debugView == DEBUG_VIEW_FINAL;
    sun.pgi = usePgi ? scene.pgi()->prepare(slot, view.pgiCenter() ? *view.pgiCenter() : cameraInfo.position)
                       : DeviceRef<PgiData>{};
    const LightsFrame lightsFrame = lights->prepare(slot);
    const bool useLightCull = lightsFrame.valid && debugView == DEBUG_VIEW_FINAL;
    sun.lights = lightsFrame.lights;
    sun.lightsMask = lightsFrame.lightsMask;
    sun.lightCount = lightsFrame.count;
    if (haveTlas && scene.rt() != nullptr) {
        const TlasRuntime& tlas = scene.rt()->tlasRuntime(slot);
        sun.rtInstances = tlas.rtInstances;
        sun.rtInstanceCount = tlas.rtInstanceCount;
    } else {
        sun.rtInstances = {};
        sun.rtInstanceCount = 0;
    }
    sun.stbnSlot = view.stbnSlot();
    const DeviceRef<GlobalData> globals = view.globals().upload(
        slot,
        makeGlobalData(pointers, cameraInfo, view.havePrevCamera ? view.prevCameraInfo : cameraInfo,
                       {extent.width, extent.height}, static_cast<uint32_t>(frameIndex), debugView,
                       view.cull().statsRef(), view.hiz().info(), sun, &taaFrame, view.frameTime(),
                       builder.runtime().dt));
    const InstanceUpload instances =
        scene.collection() != nullptr
            ? scene.buildInstances(cameraInfo, slot, settings.lodThreshold, static_cast<float>(extent.height))
            : InstanceUpload{.head = view.emptyInstancesRef()};

    const bool showHiz = debugView == DEBUG_VIEW_HIZ_MIP;
    const auto writeTimestamp = [&](const uint32_t index) {
        if (timestampPool) {
            cmd.writeTimestamp(timestampPool, timerBase + index);
        }
    };
    if (debugView == DEBUG_VIEW_FINAL) {
        if (!taaOn) {
            writeTimestamp(6);
            view.resources().invalidate(frame::view_keys::kTaaHistory);
            writeTimestamp(7);
        }
    } else {
        view.resources().invalidate(frame::view_keys::kTaaHistory);
        if (timestampPool) {
            for (const uint32_t i :
                 {1U, 2U, 4U, 5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U, 13U, 14U, 15U, 16U, 17U, 20U, 21U, 22U, 26U, 27U}) {
                cmd.writeTimestamp(timestampPool, timerBase + i);
            }
        }
    }

    passes::FrameState state;
    state.globals = globals;
    state.meshInstances = instances.head;
    state.meshInstanceCount = instances.count;
    state.maxMeshletsPerMesh = instances.maxMeshletsPerMesh;
    state.frameParity = static_cast<uint32_t>(frameIndex & 1U);
    state.taaOn = taaOn;
    state.showHiz = showHiz;
    state.usePgi = usePgi;
    state.useShadowChain = useShadowChain;
    state.useCsm = useCsm;
    state.sunDirection = sunDirection(sun.azimuth, sun.elevation);
    state.cameraViewProj = unjitteredInfo.view_proj;
    state.cameraNear = cameraInfo.near_plane;
    if (scene.bounds()) {
        const glm::vec3 mn = scene.bounds()->min;
        const glm::vec3 mx = scene.bounds()->max;
        const glm::vec3 diag = mx - mn;
        const float sceneExtent = std::max({glm::length(diag), 1.0F});
        const glm::vec3 centre = (mn + mx) * 0.5F;
        state.sceneDistance = glm::length(centre - cameraInfo.position) + sceneExtent * 1.5F;
        state.sceneMin = mn;
        state.sceneMax = mx;
        state.hasSceneBounds = true;
    }
    state.useLightCull = useLightCull;
    state.ldr = builder.importTexture(
        ldr.image(), passes::rgTextureDesc(ldr.image().desc),
        {.view = ldr.view(), .sampledSlot = view.tonemap().ldrSampledSlot(), .storageSlot = view.tonemap().ldrStorageSlot()}, view.ldrState(), "tail.ldr");
    state.ldrImage = &ldr.image();
    state.target = builder.importTexture(
        *builder.runtime().tooling.targetImage,
        {.size = rg::SizeSpec::absolute(builder.runtime().tooling.targetExtent.width,
                                        builder.runtime().tooling.targetExtent.height),
         .format = builder.runtime().tooling.targetFormat,
         .usage = gfx::ImageUsage::TransferDst},
        {},
        {.stage = gfx::Stage::AllTransfer,
         .access = gfx::Access::None,
         .layout = gfx::ImageState::Undefined,
         .written = true},
        "tail.target");

    auto& runtime = builder.runtime();
    runtime.scene.globals = globals;
    runtime.scene.meshInstances = instances.head;
    runtime.scene.meshletInstancesHead = view.cull().meshletInstancesHead();
    runtime.scene.instanceMaterials = scene.instanceMaterialsRef();
    runtime.scene.meshInstanceCount = instances.count;
    runtime.scene.maxMeshletsPerMesh = instances.maxMeshletsPerMesh;
    runtime.scene.cullSettings = settings.cullSettings | (settings.noHiz ? 0U : CULL_SETTING_HIZ);
    if (useCsm && scene.csm() != nullptr) {
        scene.csm()->updateSchedule(
            {.globals = globals,
             .meshInstances = instances.head,
             .meshInstanceCount = instances.count,
             .maxMeshletsPerMesh = instances.maxMeshletsPerMesh,
             .settings = settings.cullSettings,
             .instanceMaterials = scene.instanceMaterialsRef(),
             .frameSlot = slot,
             .cameraViewProj = state.cameraViewProj,
             .sunDirection = state.sunDirection,
             .cameraNear = state.cameraNear,
             .sceneDistance = state.sceneDistance,
             .sceneMin = state.sceneMin,
             .sceneMax = state.sceneMax,
             .hasSceneBounds = state.hasSceneBounds});
        runtime.csm.globals = globals;
        runtime.csm.data = scene.csm()->dataRefForSlot(slot);
        runtime.csm.frameSlot = slot;
        state.csmData = runtime.csm.data;
    } else {
        runtime.csm.data = {};
    }
    runtime.scene.drawCapacity = view.drawCapacity();
    if (haveTlas && scene.rt() != nullptr) {
        const TlasRuntime& tlas = scene.rt()->tlasRuntime(slot);
        runtime.scene.tlas = tlas.tlas;
        runtime.scene.tlasScratch = tlas.scratch;
        runtime.scene.tlasInstances = tlas.instances;
        runtime.scene.tlasInstanceCount = tlas.primitiveCount;
        runtime.scene.tlasBuild = tlas.build;
        runtime.scene.tlasUpdate = tlas.update;
        runtime.scene.rtInstances = tlas.rtInstances;
        runtime.scene.rtInstanceCount = tlas.rtInstanceCount;
    }
    runtime.shading.globals = globals;
    runtime.shading.extent = extent;
    runtime.shading.aoScale = std::max(settings.aoScale, 1U);
    runtime.shading.shadowScale = std::max(settings.shadowScale, 1U);
    runtime.gtao.globals = globals;
    runtime.gtao.extent = view.gtao() != nullptr ? view.gtao()->workingExtent() : gfx::Extent2D{};
    runtime.gtao.scale = std::max(settings.aoScale, 1U);
    runtime.gtao.radius = settings.aoRadius;
    runtime.gtao.falloff = settings.aoFalloff;
    runtime.gtao.finalPower = settings.aoPower;
    runtime.gtao.thinOccluder = settings.aoThin;
    runtime.pgi.globals = globals;
    runtime.exposure.globals = globals;
    runtime.exposure.dt = builder.runtime().dt;
    runtime.tonemap.globals = globals;
    runtime.debugView.globals = globals;
    runtime.debugView.view = debugViewSettings.view;
    runtime.debugView.hizMip = debugViewSettings.hizMip;
    runtime.lights.globals = globals;
    runtime.reflection.globals = globals;
    runtime.reflection.extent = extent;

    passes::cullPasses(builder, view, scene, settings, state);
    runtime.scene.meshletInstancesHead = view.cull().meshletInstancesHead();
    passes::geometryPasses(builder, view, scene, settings, state);

    if (debugView == DEBUG_VIEW_FINAL) {
        state.hdr = builder.graph().createTexture(view.shading().hdrDesc(), "tail.shading_hdr");
        passes::pgiPass(builder, view, scene, settings, state);
        passes::sunShadow(builder, view, scene, settings, state);
        passes::transmittancePass(builder, view, scene, settings, state);
        passes::gtaoPass(builder, view, scene, settings, state);
        builder.timestamp(26);
        if (view.reflection() != nullptr) {
            passes::reflectionPass(builder, view, scene, settings, state);
        }
        builder.timestamp(27);
        passes::shadingPass(builder, view, scene, settings, state);
        if (transparency && view.transparent() != nullptr) {
            passes::transparencyPass(builder, view, scene, settings, state);
        }
        const bool fsrActive = settings.upscalerMode != UpscalerMode::Off && view.fsr().available();
        if (!fsrActive) {
            passes::volumetricsPass(builder, view, scene, settings, state);
        }
        if (taaOn) {
            runtime.taa.globals = globals;
            runtime.taa.jitterX = jitterPx.x;
            runtime.taa.jitterY = jitterPx.y;
            runtime.taa.reset = !view.havePrevCamera;
        }
        passes::taaPass(builder, view, scene, settings, state);
        if (fsrActive) {
            passes::volumetricsPass(builder, view, scene, settings, state);
        }
        passes::exposurePass(builder, view, scene, settings, state);
        passes::bloomPass(builder, view, scene, settings, state);
        runtime.bloom.globals = globals;
        runtime.bloom.samplerSlot = state.bloomSamplerSlot;
        passes::tonemapPass(builder, view, scene, settings, state);
        view.shaders().recordPostPasses(graph, state.ldr, globals, extent);
    } else {
        passes::debugViewPass(builder, view, scene, settings, state);
    }

    passes::presentPass(builder, view, scene, settings, state);
    builder.timestamp(23);

    if (useShadowChain) {
        const ShadowUse use = scene.shadow()->use();
        runtime.shadow.globals = globals;
        runtime.shadow.scale = use.scale;
    }

    auto& outputs = builder.outputs();
    outputs.ldr = state.ldr;

    view.prevCameraInfo = cameraInfo;
    view.prevViewProjUnjittered = unjitteredInfo.view_proj;
    view.prevJitter = jitterPx;
    view.havePrevCamera = true;
}

}  // namespace

void defaultFrame(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings) {
    buildFrame(builder, view, scene, settings, true);
}

void glassFrame(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings) {
    buildFrame(builder, view, scene, settings, true);
}

}  // namespace frame
