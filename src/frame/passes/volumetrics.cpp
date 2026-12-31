#include "frame/passes/passes.hpp"
#include "frame/view_keys.hpp"

#include "render/brixelizer.hpp"
#include "render/volumetrics.hpp"
#include "scene/scene_runtime.hpp"
#include "view.hpp"

namespace frame::passes {

void volumetricsPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings,
                     FrameState& state) {
    if (settings.noVolumetrics || view.volumetrics() == nullptr) {
        return;
    }
    Volumetrics& vol = *view.volumetrics();
    const uint32_t slot = builder.runtime().frameSlot;
    const bool useRtShadows = state.useShadowChain || (scene.rt() != nullptr && scene.rt()->hasTlas() && !settings.noShadows);
    const DeviceRef<CsmData> csmRef = state.useCsm ? state.csmData : DeviceRef<CsmData>{};
    const bool useHiz = state.hiz.has_value();
    const DeviceRef<VolumetricData> volData =
        vol.prepare(slot, builder.runtime().frameIndex, state.cameraNear, useRtShadows, useHiz, csmRef,
                    settings.volumetric, scene.fogVolumes());

    builder.runtime().volumetrics.globals = state.globals;
    builder.runtime().volumetrics.data = volData;
    builder.runtime().volumetrics.extent = builder.extent();

    const frame::ParityFrame scatter = view.resources().parity(builder, frame::view_keys::kVolumetricScatter);
    const rg::TextureHandle integrated = view.resources().texture(builder, frame::view_keys::kVolumetricIntegrated);

    VolumetricRgInputs inputs{};
    inputs.depth = state.depth;
    inputs.hdr = state.hdr;
    inputs.hiz = state.hiz;
    inputs.lights = builder.blackboard().buffer("lights");
    if (useRtShadows && state.tlas.id != rg::kInvalidHandle) {
        inputs.tlas = state.tlas;
    }
    if (state.useCsm && state.csmDataBuffer.id != rg::kInvalidHandle) {
        inputs.csmData = state.csmDataBuffer;
        inputs.csmDepth = state.csmDepth;
    }
    if (!useRtShadows && (settings.giMode == GiMode::Brixelizer || scene.rt() == nullptr || !scene.rt()->hasTlas()) &&
        scene.brixelizer() != nullptr && scene.brixelizer()->available()) {
        inputs.brixelizer = scene.brixelizer();
    }

    vol.record(builder.graph(), scatter.read, scatter.write, integrated, inputs, state.globals, volData,
               state.frameParity, builder.extent());
}

}
