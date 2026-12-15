#include "frame/passes/passes.hpp"
#include "frame/view_keys.hpp"

#include "scene/scene_runtime.hpp"
#include "view.hpp"

namespace frame::passes {

void reflectionPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    Reflection* reflection = view.reflection();
    if (reflection == nullptr) {
        return;
    }
    rg::RenderGraph& graph = builder.graph();
    const bool trace = settings.tier != QualityTier::Ssr && scene.rt() != nullptr && scene.rt()->hasTlas();

    if (!trace && settings.taa) {
        state.taaHistory = view.resources().history(builder, frame::view_keys::kTaaHistory);
        state.taaHistoryImported = true;
    }

    const bool denoise = settings.reflectionDenoise;
    const frame::HistoryFrame history =
        denoise ? view.resources().history(builder, frame::view_keys::kReflectionHistory) : frame::HistoryFrame{};

    ReflectionRgInputs in;
    in.visbuffer = state.visbuffer;
    in.depth = state.depth;
    in.depthHalf = state.gbuffer.depthHalf;
    in.normalHalf = state.gbuffer.normalRoughHalf;
    in.meshlets = state.meshlets;
    in.meshletHead = view.cull().meshletInstancesHead();
    in.velocity = state.gbuffer.velocity;
    if (const std::optional<rg::TextureHandle> ao = builder.blackboard().texture("ao")) {
        in.ao = *ao;
    }
    if (state.taaHistoryImported) {
        in.taaRead = state.taaHistory.read;
    }

    ReflectionSettings rs;
    rs.scale = settings.reflectionScale;
    rs.roughnessCut = settings.reflectionRoughnessCut;
    rs.maxSteps = settings.ssrSteps;
    rs.rays = settings.reflectionRays;
    rs.blend = settings.reflectionBlend;
    rs.trace = trace;
    rs.denoise = denoise;
    rs.dualLobe = settings.tier == QualityTier::FullRt && settings.clearcoatDualLobe;
    state.reflection = reflection->record(graph, in, rs, history, state.globals);
    builder.blackboard().setTexture("reflection", state.reflection);
}

}  // namespace frame::passes
