#include "render/globals.hpp"

#include <cassert>
#include <cstring>

#include <glm/glm.hpp>

GlobalsRing::GlobalsRing(const Context& ctx, Bindless& bindless) : ctx_(&ctx) {
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        buffers_[i] = createBuffer(ctx, sizeof(GlobalData), gfx::BufferUsage::Storage, MemKind::HostSequential);
        slots_[i] = bindless.addHeapBuffer(BufferHeapKind::GlobalData, buffers_[i]).value_or(0xFFFFFFFFU);
    }
}

GlobalsRing::GlobalsRing(frame::CreateMode mode) : ctx_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
    slots_.fill(0xFFFFFFFFU);
}

auto GlobalsRing::upload(uint32_t frameIndex, const GlobalData& data) -> DeviceRef<GlobalData> {
    const uint32_t slot = slots_[frameIndex % kFramesInFlight];
    if (ctx_ == nullptr) {
        return {.slot = slot, .elem = 0};
    }
    const Buffer& b = buffers_[frameIndex % kFramesInFlight];
    std::memcpy(b.mapped, &data, sizeof(data));
    flushBuffer(*ctx_, b, 0, sizeof(data));
    return {.slot = slot, .elem = 0};
}

auto makeGlobalData(const GPUScenePointers& scene, const CameraInfo& camera, const CameraInfo& cameraPrev,
                    uint2 renderSize, uint32_t frameIndex, uint32_t debugView, DeviceRef<Readback> readback,
                    const HizInfo& hiz, const SunSettings& sun, const TaaFrame* taa, float time,
                    float deltaTime) -> GlobalData {
    GlobalData g{};
    g.scene = scene;
    g.camera = camera;
    g.camera_prev = cameraPrev;
    g.sun_direction = sunDirection(sun.azimuth, sun.elevation);
    g.sun_color = sun.color;
    g.sun_azimuth = sun.azimuth;
    g.sun_elevation = sun.elevation;
    g.exposure = sun.exposure;
    g.ambient = sun.ambient;
    g.exposure_state = sun.exposureState;
    g.shading_flags = sun.shadingFlags;
    g.shadow_bias = sun.shadowBias;
    g.enable_shadows = sun.enableShadows ? 1U : 0U;
    g.shadow_rays = sun.shadowRays;
    g.sun_tan_radius = sun.sunTanRadius;
    g.shadow_filter_iterations = sun.shadowFilterIterations;
    g.shadow_flags = sun.shadowFlags;
    g.shadow_max_t = sun.shadowMaxT;
    g.pgi = sun.pgi;
    g.lights = sun.lights;
    g.lights_mask = sun.lightsMask;
    g.light_count = sun.lightCount;
    g.rt_instances = sun.rtInstances;
    g.rt_instance_count = sun.rtInstanceCount;
    g.stbn_slot = sun.stbnSlot;
    g.render_size = renderSize;
    g.frame_index = frameIndex;
    g.time = time;
    g.delta_time = deltaTime;
    g.debug_view = debugView;
    g.hiz = hiz;
    g.readback = readback;
    g.view_proj_unjittered = taa != nullptr ? taa->viewProjUnjittered : camera.view_proj;
    g.prev_view_proj_unjittered = taa != nullptr ? taa->prevViewProjUnjittered : cameraPrev.view_proj;
    if (taa != nullptr) {
        g.taa_jitter = taa->jitter;
        g.taa_jitter_prev = taa->jitterPrev;
        g.taa_enabled = taa->enabled ? 1U : 0U;
        g.taa_debug = taa->debug;
        g.taa_sharpen = taa->sharpen;
    }
    return g;
}
