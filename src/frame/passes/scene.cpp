#include "frame/passes/passes.hpp"

#include "frame/scene_keys.hpp"
#include "frame/view_keys.hpp"

#include "render/brixelizer.hpp"
#include "render/gbuffer.hpp"
#include "render/lights.hpp"
#include "render/pgi.hpp"
#include "render/visbuffer.hpp"
#include "scene/rt_scene.hpp"
#include "scene/scene_runtime.hpp"
#include "view.hpp"

namespace frame::passes {

void cullPasses(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)scene;
    rg::RenderGraph& graph = builder.graph();
    state.frameParity = static_cast<uint32_t>(builder.runtime().frameIndex) & 1U;

    // The visibility buffer is written and read within this frame: a frame-graph transient.
    state.visbuffer = graph.createTexture(view.visbuffer().visbufferDesc(), "tail.visbuffer");

    frame::FrameResources& resources = view.resources();
    const frame::ParityFrame depth = resources.parity(builder, frame::view_keys::kDepthParity);
    state.depth = depth.write;
    state.previousDepth = depth.read;
    const bool clearPreviousDepth =
        resources.layout(frame::view_keys::kDepthParity, frame::TemporalRole::Read) == gfx::ImageState::Undefined;

    state.meshlets = state.cullBuffers.meshlets = resources.buffer(builder, frame::view_keys::kCullMeshlets);
    state.cullBuffers.work = resources.buffer(builder, frame::view_keys::kCullWork);
    state.cullBuffers.bits = resources.buffer(builder, frame::view_keys::kCullBits);
    state.cullBuffers.commands = resources.buffer(builder, frame::view_keys::kCullCommands);
    state.cullBuffers.stats = resources.buffer(builder, frame::view_keys::kCullStats);

    const bool twoPass = (settings.cullSettings | (settings.noHiz ? 0U : CULL_SETTING_HIZ)) & CULL_SETTING_HIZ;
    if (twoPass || state.showHiz) {
        state.hiz = resources.texture(builder, frame::view_keys::kHiz);
        state.hizCounter = resources.buffer(builder, frame::view_keys::kHizCounter);
    }

    builder.timestamp(18);
    view.visbuffer().recordFrame(graph, view.cull(), view.hiz(),
                                 {.visbuffer = state.visbuffer,
                                  .currentDepth = state.depth,
                                  .previousDepth = state.previousDepth,
                                  .hiz = state.hiz,
                                  .hizCounter = state.hizCounter,
                                  .cull = state.cullBuffers},
                                 {.globals = state.globals,
                                  .meshInstances = state.meshInstances,
                                  .meshInstanceCount = state.meshInstanceCount,
                                  .maxMeshletsPerMesh = state.maxMeshletsPerMesh,
                                  .settings = settings.cullSettings | (settings.noHiz ? 0U : CULL_SETTING_HIZ),
                                  .hiz = state.hiz,
                                  .hizMips = view.hiz().mipCount(),
                                  .capacity = view.drawCapacity()},
                                 state.globals, clearPreviousDepth, state.showHiz,
                                 [&](uint32_t stage) { builder.timestamp(28 + stage); });
    builder.timestamp(19);
}

void geometryPasses(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings,
                    FrameState& state) {
    (void)settings;
    rg::RenderGraph& graph = builder.graph();
    RtScene* rt = scene.rt();
    LightsPool* lights = &scene.lights();
    const bool haveTlas = rt != nullptr && rt->hasTlas();
    const uint32_t slot = builder.runtime().frameSlot;
    frame::FrameResources& resources = scene.resources();

    if (haveTlas) {
        state.tlas = resources.buffer(builder, frame::scene_keys::kTlas);
        state.tlasScratch = resources.buffer(builder, frame::scene_keys::kTlasScratch);
        rt->recordTlasBuild(graph, {.tlas = state.tlas, .scratch = state.tlasScratch}, slot);
        state.shadeInputs.tlas = state.tlas;
    }

    state.gbuffer.normalsFull =
        graph.createTexture(view.gbuffer().targetDesc(Gbuffer::kNormalsFull), "tail.gbuf_normals_full");
    state.gbuffer.geomNormalFull =
        graph.createTexture(view.gbuffer().geomNormalFullDesc(), "tail.gbuf_normal_full");
    state.gbuffer.depthHalf = graph.createTexture(view.gbuffer().targetDesc(Gbuffer::kDepthHalf), "tail.gbuf_depth_half");
    state.gbuffer.normalRoughHalf =
        graph.createTexture(view.gbuffer().targetDesc(Gbuffer::kNormalRoughHalf), "tail.gbuf_normal_half");
    state.gbuffer.albedoMetalHalf =
        graph.createTexture(view.gbuffer().targetDesc(Gbuffer::kAlbedoMetalHalf), "tail.gbuf_albedo_half");
    state.gbuffer.velocity = graph.createTexture(view.gbuffer().velocityDesc(), "tail.velocity");

    if (state.useLightCull) {
        state.lights = resources.buffer(builder, frame::scene_keys::kLights);
        state.shadeInputs.lights = state.lights;
        builder.blackboard().setBuffer("lights", state.lights);
    }
    builder.blackboard().setTexture("velocity", state.gbuffer.velocity);
    builder.timestamp(24);
    view.gbuffer().record(graph,
                          {.visbuffer = state.visbuffer,
                           .depth = state.depth,
                           .meshlets = state.meshlets,
                           .targets = state.gbuffer},
                          state.globals, view.cull().meshletInstancesHead());
    if (state.useLightCull) {
        lights->recordCull(graph, state.lights, state.globals);
    }
    builder.timestamp(25);
}

void pgiPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)view;
    (void)settings;
    if (!state.usePgi) {
        builder.timestamp(4);
        builder.timestamp(5);
        return;
    }
    rg::RenderGraph& graph = builder.graph();
    Pgi& pgi = *scene.pgi();
    frame::FrameResources& resources = scene.resources();
    const rg::TextureHandle irradiance = resources.texture(builder, frame::scene_keys::kPgiIrradiance);
    const rg::TextureHandle visibility = resources.texture(builder, frame::scene_keys::kPgiVisibility);
    const rg::TextureHandle giHalf = resources.texture(builder, frame::scene_keys::kPgiGiHalf);
    const rg::BufferHandle probes = resources.buffer(builder, frame::scene_keys::kPgiProbes);
    const rg::BufferHandle trace = resources.buffer(builder, frame::scene_keys::kPgiTrace);
    builder.timestamp(4);
    Brixelizer* brix = (settings.giMode == GiMode::Brixelizer || !state.shadeInputs.tlas.has_value())
                           ? scene.brixelizer()
                           : nullptr;
    if (brix != nullptr && brix->available()) {
        const glm::vec3 center = view.pgiCenter() ? *view.pgiCenter() : view.camera().position;
        const uint32_t fi = static_cast<uint32_t>(builder.runtime().frameIndex);
        rg::PassUsageVisitor u;
        graph.addPass("brixelizer_update", std::move(u),
                      [brix, fi, center](gfx::CommandEncoder& cmd, const rg::PassContext&) {
                          brix->update(cmd, fi, center);
                      },
                      {.sideEffect = true});
    }
    pgi.record(graph,
               {.tlas = state.shadeInputs.tlas.value_or(rg::BufferHandle{}),
                .gbufDepth = state.gbuffer.depthHalf,
                .gbufNormal = state.gbuffer.normalRoughHalf,
                .brixelizer = brix,
                .targets = {.irradiance = irradiance,
                            .visibility = visibility,
                            .giHalf = giHalf,
                            .probes = probes,
                            .trace = trace}},
               state.globals);
    state.shadeInputs.pgiIrradiance = irradiance;
    state.shadeInputs.pgiVisibility = visibility;
    state.shadeInputs.pgiGiHalf = giHalf;
    state.shadeInputs.pgiProbes = probes;
    builder.blackboard().setTexture("pgi.irradiance", irradiance);
    builder.blackboard().setTexture("pgi.visibility", visibility);
    builder.blackboard().setTexture("pgi.gi", giHalf);
    builder.blackboard().setBuffer("pgi.probes", probes);
    builder.timestamp(5);
}

}  // namespace frame::passes
