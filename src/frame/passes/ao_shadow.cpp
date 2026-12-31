#include "frame/passes/passes.hpp"

#include "frame/scene_keys.hpp"
#include "frame/view_keys.hpp"

#include "render/csm_shadow.hpp"
#include "render/gtao.hpp"
#include "render/transmittance.hpp"
#include "render/shadow_sun.hpp"
#include "scene/scene_runtime.hpp"
#include "view.hpp"

namespace frame::passes {

void sunShadow(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)view;
    if (state.useCsm && scene.csm() != nullptr) {
        rg::RenderGraph& graph = builder.graph();
        frame::FrameResources& resources = scene.resources();
        CsmShadow& csm = *scene.csm();
        CsmRgTargets targets{};
        targets.depth[0] = resources.texture(builder, frame::scene_keys::kCsmDepth0);
        targets.depth[1] = resources.texture(builder, frame::scene_keys::kCsmDepth1);
        targets.depth[2] = resources.texture(builder, frame::scene_keys::kCsmDepth2);
        targets.depth[3] = resources.texture(builder, frame::scene_keys::kCsmDepth3);
        targets.work = resources.buffer(builder, frame::scene_keys::kCsmWork);
        targets.meshlets = resources.buffer(builder, frame::scene_keys::kCsmMeshlets);
        targets.commands = resources.buffer(builder, frame::scene_keys::kCsmCommands);
        targets.data = resources.buffer(builder, frame::scene_keys::kCsmData);
        state.csmDepth = targets.depth;
        state.csmDataBuffer = targets.data;
        const uint32_t slot = builder.runtime().frameSlot;
        builder.timestamp(8);
        state.csmData = builder.runtime().csm.data ? builder.runtime().csm.data : csm.prepare(slot, CsmFitParams{});
        csm.record(graph, targets,
                   {.globals = state.globals,
                    .meshInstances = state.meshInstances,
                    .meshInstanceCount = state.meshInstanceCount,
                    .maxMeshletsPerMesh = state.maxMeshletsPerMesh,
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
        state.shadeInputs.csmDepth = targets.depth;
        state.shadeInputs.csmData = targets.data;
        state.shadeInputs.csmAddress = state.csmData;
        state.shadeInputs.csmCount = csm.cascadeCount();
        builder.runtime().csm.data = state.csmData;
        builder.runtime().csm.globals = state.globals;
        builder.runtime().csm.frameSlot = slot;
        builder.timestamp(9);
        builder.timestamp(10);
        builder.timestamp(11);
        return;
    }
    (void)settings;
    if (!state.useShadowChain) {
        // The chain was not built this frame: the accumulation must not blend across the gap.
        if (scene.resources().contains(frame::scene_keys::kShadowHistory)) {
            scene.resources().invalidate(frame::scene_keys::kShadowHistory);
        }
        for (const uint32_t i : {8U, 9U, 10U, 11U}) {
            builder.timestamp(i);
        }
        return;
    }
    rg::RenderGraph& graph = builder.graph();
    ShadowSun& shadow = *scene.shadow();
    frame::FrameResources& resources = scene.resources();
    state.shadowTargets.raw = resources.texture(builder, frame::scene_keys::kShadowRaw);
    state.shadowTargets.flags = resources.contains(frame::scene_keys::kShadowFlags)
                                    ? resources.texture(builder, frame::scene_keys::kShadowFlags)
                                    : rg::TextureHandle{};
    state.shadowTargets.filtered[0] = resources.texture(builder, frame::scene_keys::kShadowFilteredA);
    state.shadowTargets.filtered[1] = resources.texture(builder, frame::scene_keys::kShadowFilteredB);
    if (shadow.mode() == ShadowMode::Temporal) {
        state.shadowTargets.history = resources.history(builder, frame::scene_keys::kShadowHistory);
    }

    builder.timestamp(8);
    const rg::TextureHandle shadowHandle = shadow.record(
        graph,
        {.tlas = *state.shadeInputs.tlas,
         .depth = state.depth,
         .normal = state.gbuffer.geomNormalFull,
         .velocity = state.gbuffer.velocity,
         .targets = state.shadowTargets},
        state.globals, settings.shadowFilter, [&](const uint32_t stage) { builder.timestamp(9 + stage); });
    const uint32_t shadowSlot = builder.imports().at(shadowHandle.id).sampledSlot;
    const ShadowUse shadowUse = shadow.use();
    state.shadeInputs.shadow = shadowHandle;
    state.shadeInputs.shadowSlot = shadowSlot;
    state.shadeInputs.shadowScale = shadowUse.scale;
    builder.blackboard().setTexture("shadow", shadowHandle, shadowSlot);
}

void transmittancePass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings,
                       FrameState& state) {
    (void)scene;
    Transmittance* transmittance = view.transmittance();
    if (transmittance == nullptr || !settings.transparentShadows || state.shadeInputs.shadowSlot == 0U) {
        return;
    }
    rg::RenderGraph& graph = builder.graph();
    const rg::TextureHandle image =
        transmittance->record(graph,
                              {.visbuffer = state.visbuffer,
                               .depth = state.depth,
                               .meshlets = state.meshlets,
                               .meshletHead = view.cull().meshletInstancesHead()},
                              state.globals, builder.extent(), state.shadeInputs.shadowScale,
                              std::max<uint32_t>(settings.shadowRays, 1U), settings.maxGlassLayers);
    state.shadeInputs.transmittance = image;
    state.shadeInputs.transmittanceScale = state.shadeInputs.shadowScale;
    state.shadeInputs.transmittanceLayers = std::max<uint32_t>(settings.maxGlassLayers, 1U);
}

void gtaoPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)scene;
    if (settings.noAo) {
        for (const uint32_t i : {12U, 13U, 14U, 15U}) {
            builder.timestamp(i);
        }
        return;
    }
    rg::RenderGraph& graph = builder.graph();
    Gtao* gtao = view.gtao();
    if (gtao == nullptr) {
        for (const uint32_t i : {12U, 13U, 14U, 15U}) {
            builder.timestamp(i);
        }
        return;
    }
    // GTAO runs in the tail before shading: its working images are frame-graph transients.
    const rg::TextureHandle gtaoDepth = graph.createTexture(gtao->depthDesc(), "tail.gtao_depth");
    std::array<rg::TextureHandle, 2> gtaoTerms{};
    for (uint32_t i = 0; i < 2; ++i) {
        gtaoTerms[i] = graph.createTexture(gtao->termDesc(), "tail.gtao_term" + std::to_string(i));
    }
    const rg::TextureHandle gtaoEdges = graph.createTexture(gtao->edgesDesc(), "tail.gtao_edges");
    builder.timestamp(12);
    const rg::TextureHandle gtaoHandle = gtao->record(
        graph,
        {.depth = state.depth,
         .normal = state.gbuffer.geomNormalFull,
         .velocity = state.gbuffer.velocity,
         .history = view.resources().history(builder, frame::view_keys::kAoHistory),
         .targets = {.depth = gtaoDepth, .term0 = gtaoTerms[0], .term1 = gtaoTerms[1], .edges = gtaoEdges}},
        state.globals,
        {.quality = settings.aoQuality,
         .radius = settings.aoRadius,
         .falloff = settings.aoFalloff,
         .finalPower = settings.aoPower,
         .thinOccluder = settings.aoThin,
         .denoise = settings.aoDenoise},
        [&](const uint32_t stage) { builder.timestamp(13 + stage); });
    const GtaoUse aoUse = gtao->use();
    if (std::getenv("BLUTMOND_DROP_AO_CONSUMER") == nullptr) {
        state.shadeInputs.ao = gtaoHandle;
        state.shadeInputs.aoScale = aoUse.scale;
        builder.blackboard().setTexture("ao", gtaoHandle);
    }
    state.shadeInputs.depthHalf = state.gbuffer.depthHalf;
    state.shadeInputs.normalHalf = state.gbuffer.normalRoughHalf;
}

}  // namespace frame::passes
