#include "frame/passes/passes.hpp"
#include "frame/view_keys.hpp"

#include "render/taa.hpp"
#include "render/tonemap.hpp"
#include "scene/scene_runtime.hpp"
#include "view.hpp"

namespace frame::passes {

void shadingPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)scene;
    (void)settings;
    rg::RenderGraph& graph = builder.graph();
    // The HDR target is created by defaultFrame before PGI to preserve the old slot order.
    const rg::TextureHandle hdr = state.hdr;
    FrameBlackboard& bb = builder.blackboard();
    state.shadeInputs.visbuffer = state.visbuffer;
    state.shadeInputs.depth = state.depth;
    state.shadeInputs.meshlets = state.meshlets;
    state.shadeInputs.meshletHead = view.cull().meshletInstancesHead();
    state.shadeInputs.lights = bb.buffer("lights");
    const std::optional<rg::TextureHandle> ao = bb.texture("ao");
    state.shadeInputs.ao = ao.value_or(bb.white("ao"));
    if (!ao) {
        state.shadeInputs.aoScale = 1;
    }
    const std::optional<rg::TextureHandle> reflection = bb.texture("reflection");
    state.shadeInputs.reflection = reflection;
    state.shadeInputs.reflectionSlot = reflection ? bb.sampledSlot("reflection") : 0U;
    const std::optional<rg::TextureHandle> shadow = bb.texture("shadow");
    state.shadeInputs.shadow = shadow.value_or(bb.white("shadow"));
    state.shadeInputs.shadowSlot = shadow ? bb.sampledSlot("shadow") : bb.sampledSlot("white.shadow");
    if (!shadow) {
        state.shadeInputs.shadowScale = 1;
    }
    builder.timestamp(1);
    view.shading().record(graph, hdr, state.globals, state.shadeInputs, builder.extent());
    builder.timestamp(2);
    state.hdr = hdr;
}

void taaPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)scene;
    if (!state.taaOn) {
        return;
    }
    state.velocity = state.gbuffer.velocity;
    builder.timestamp(6);
    if (settings.upscalerMode != UpscalerMode::Off && view.fsr().available()) {
        const FsrUpscalerFrameParams params{
            .jitterOffset = {builder.runtime().taa.jitterX, builder.runtime().taa.jitterY},
            .motionVectorScale = {-1.0F, -1.0F},
            .frameTimeDeltaMs = builder.runtime().dt * 1000.0F,
            .cameraNear = view.camera().nearPlane,
            .cameraFar = 1000.0F,
            .cameraFovVertical = view.camera().fovY,
            .sharpness = settings.taaSharpen,
            .reset = !view.havePrevCamera,
            .requestedMode = settings.upscalerMode,
            .quality = settings.fsrQuality,
        };
        const rg::TextureHandle out =
            view.fsr().record(builder.graph(), state.hdr, state.depth, state.velocity, state.glassReactive, params);
        builder.timestamp(7);
        state.hdr = out;
        builder.blackboard().setTexture("taa.output", out);
        return;
    }
    const frame::HistoryFrame history =
        state.taaHistoryImported ? state.taaHistory : view.resources().history(builder, frame::view_keys::kTaaHistory);
    view.taa().record(builder.graph(), state.hdr, state.velocity, state.depth, history, state.globals,
                      state.glassVelocity, state.glassReactive);
    builder.timestamp(7);
    state.hdr = history.write;
    const rg::ImportBindings& imports = builder.imports();
    builder.blackboard().setTexture("taa.history", history.read, imports.at(history.read.id).sampledSlot);
    builder.blackboard().setTexture("taa.output", history.write, imports.at(history.write.id).sampledSlot);
}

void exposurePass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)scene;
    (void)settings;
    rg::RenderGraph& graph = builder.graph();
    const rg::BufferHandle histogram = view.resources().buffer(builder, frame::view_keys::kExposureHistogram);
    const frame::TemporalBuffers exposureState = view.resources().bufferParity(builder, frame::view_keys::kExposureState);
    // The tonemap/bloom of this frame sample the state the last committed frame wrote.
    state.exposureCurrent = exposureState.read;
    builder.timestamp(20);
    builder.blackboard().setBuffer("exposure.state", state.exposureCurrent);
    view.exposure().record(graph, state.hdr, state.visbuffer, histogram, exposureState.read, exposureState.write,
                           builder.runtime().dt, state.globals);
    builder.timestamp(21);
}

void bloomPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)scene;
    builder.timestamp(16);
    if (!settings.noBloom) {
        state.bloom = builder.graph().createTexture(view.bloom().chainDesc(), "tail.bloom");
        view.bloom().record(builder.graph(), state.bloom, state.hdr, state.globals, state.exposureCurrent);
        state.bloomSamplerSlot = view.bloom().samplerSlot();
        state.bloomStrength = settings.bloomStrength;
        builder.blackboard().setTexture("bloom", state.bloom, state.bloomSamplerSlot);
    }
    builder.timestamp(17);
}

void tonemapPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    rg::RenderGraph& graph = builder.graph();
    builder.timestamp(22);
    TonemapRgAux aux;
    if (const std::optional<rg::TextureHandle> bloom = builder.blackboard().texture("bloom")) {
        aux.bloom = *bloom;
        aux.bloomSamplerSlot = builder.blackboard().sampledSlot("bloom");
        aux.bloomStrength = state.bloomStrength;
    } else {
        aux.bloom = builder.blackboard().black();
        aux.bloomSamplerSlot = builder.blackboard().fallbackSamplerSlot();
        aux.bloomStrength = 0.0F;
    }
    if (state.taaOn && settings.taaDebug == TAA_DEBUG_VELOCITY && state.velocity) {
        aux.velocity = state.velocity;
    }
    view.tonemap().record(graph, state.ldr, state.hdr, state.globals, state.exposureCurrent, aux);

    if (state.usePgi && settings.giProbes) {
        scene.pgi()->recordDebugProbes(graph, state.globals, state.ldr, view.tonemap().ldrStorageSlot(), state.depth,
                                       *state.shadeInputs.pgiIrradiance, *state.shadeInputs.pgiProbes,
                                       *settings.giProbes);
    }
}

}  // namespace frame::passes
