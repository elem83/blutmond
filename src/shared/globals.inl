#pragma once
#include "scene.inl"
#include "lights.inl"
#include "pgi.inl"

struct CameraInfo {
    float4x4 view;
    float4x4 proj;  // reverse-Z infinite far, Vulkan clip space (see Camera::reverseZInfinite)
    float4x4 view_proj;
    float4x4 inv_proj;
    float3 position;  // world space
    float near_plane;
    float4 frustum_planes[5];
};

struct Readback {
    uint meshes_culled_frustum;
    uint meshes_culled_occlusion;
    uint meshlets_culled_frustum;
    uint meshlets_culled_occlusion;
    uint triangles_culled_occlusion;
    uint reserved[3];
};

struct HizInfo {
    uint slot;
    uint mip_count;
    uint2 size;
};

struct AutoExposureState {
    float exposure;
    float avg_luminance;
};

// GlobalData::shading_flags bits (shade_opaque.slang). Debug switches, 0 = the normal image.
#ifdef __SLANG__
static const uint SHADE_FLAG_SUN_ONLY = 1u;    // output only the sun term (sun colour x BRDF x N.L x leak guard); everything unlit and the sky are black
static const uint SHADE_FLAG_NO_AMBIENT = 2u;  // leave the ambient (sky IBL placeholder) term out
static const uint SHADE_FLAG_GI_ONLY = 4u;     // output only the indirect diffuse light (probe GI x albedo); sky, sun, specular, emissive black
static const uint SHADE_FLAG_NO_GI = 8u;       // ignore the probe GI: the analytic ambient is used even when probes exist
static const uint SHADE_FLAG_GI_DEBUG_SHIFT = 8u;  // bits 8..11: probe GI diagnostic colour mode (--gi-debug N, common/pgi.slang pgiDebugColor)
static const uint SHADE_FLAG_FLAT_ALBEDO = 32u;  // every surface has albedo 0.5 and no metalness (--flat-albedo): lighting only, no texture aliasing (the flicker tool)
static const uint SHADE_FLAG_AO_ONLY = 16u;    // output only the ambient occlusion term (--ao-only): white = unoccluded; sky black
static const uint SHADE_FLAG_TRACE_PRIMARY = 64u;  // shade each pixel with traceRadiance instead of the G-buffer (raster-match test)
static const uint SHADE_FLAG_TRANSPARENT_SHADOWS = 128u;  // --transparent-shadows: transmissive geometry does not block a shadow ray (the transmittance image tints it)
#else
constexpr uint SHADE_FLAG_SUN_ONLY = 1U;
constexpr uint SHADE_FLAG_NO_AMBIENT = 2U;
constexpr uint SHADE_FLAG_GI_ONLY = 4U;
constexpr uint SHADE_FLAG_NO_GI = 8U;
constexpr uint SHADE_FLAG_GI_DEBUG_SHIFT = 8U;
constexpr uint SHADE_FLAG_FLAT_ALBEDO = 32U;
constexpr uint SHADE_FLAG_AO_ONLY = 16U;
constexpr uint SHADE_FLAG_TRACE_PRIMARY = 64U;
constexpr uint SHADE_FLAG_TRANSPARENT_SHADOWS = 128U;
#endif

// GlobalData::taa_debug values (--taa-debug N): what the tonemap shows instead of the image.
#ifdef __SLANG__
static const uint TAA_DEBUG_OFF = 0u;
static const uint TAA_DEBUG_VELOCITY = 1u;   // motion vectors: 0.5 grey + velocity / 16 px per channel (red = moving right, green = down)
static const uint TAA_DEBUG_REJECTION = 2u;  // grey = history kept, red = history clipped by the neighbourhood, blue = history invalid
#else
constexpr uint TAA_DEBUG_OFF = 0U;
constexpr uint TAA_DEBUG_VELOCITY = 1U;
constexpr uint TAA_DEBUG_REJECTION = 2U;
#endif

// GlobalData::shadow_flags bits.
#ifdef __SLANG__
static const uint SHADOW_FLAG_NO_TEMPORAL = 1u;  // the temporal pass does not use the history (--no-shadow-temporal)
static const uint SHADOW_FLAG_NO_SKIP = 2u;
static const uint SHADOW_FLAG_DEBUG_SHIFT = 8u;
#else
constexpr uint SHADOW_FLAG_NO_TEMPORAL = 1U;
constexpr uint SHADOW_FLAG_NO_SKIP = 2U;
constexpr uint SHADOW_FLAG_DEBUG_SHIFT = 8U;
#endif

struct GlobalData {
    GPUScenePointers scene;
    uint pad0[2];  // CameraInfo starts at offset 48 (a multiple of 16): no layout rule can disagree about it
    CameraInfo camera;
    CameraInfo camera_prev;  // previous frame's camera (HiZ / temporal passes)
    float3 sun_direction;    // direction TOWARDS the sun, world space, normalised (from sun_azimuth / sun_elevation)
    float3 sun_color;        // sun irradiance on a surface perpendicular to the sun, linear, scene referred
    uint2 render_size;
    uint frame_index;
    uint debug_view;
    HizInfo hiz;
    BM_PTR(Readback) readback;  // 0 when unused
    float sun_azimuth;          // radians; sun_direction = (cos el cos az, sin el, cos el sin az), +Y up
    float sun_elevation;        // radians above the horizon
    float exposure;             // manual exposure compensation: linear multiplier on top of the auto exposure (1 = none)
    float ambient;              // scale of the sky IBL ambient light of shade_opaque
    BM_PTR(AutoExposureState) exposure_state;  // previous frame's auto exposure (0 = none: the tonemap uses exposure 1)
    uint shading_flags;  // SHADE_FLAG_* debug switches (--sun-only, --no-ambient)
    float shadow_bias;   // world units: base offset of a shadow ray's origin along the geometric normal (shaders add a distance term)
    uint enable_shadows; // 1: ray-query sun shadows (needs a TLAS in the bindless set), 0: the sun is unoccluded (--no-shadows, no TLAS)
    uint shadow_rays;
    BM_PTR(PgiData) pgi; // probe GI data of this frame (render/pgi.hpp), 0 = no probe GI: shade_opaque falls back to the analytic ambient
    float4x4 view_proj_unjittered;       // this frame, no jitter
    float4x4 prev_view_proj_unjittered;  // previous frame (== this frame on the first frame), no jitter
    float2 taa_jitter;                   // this frame's sample offset from the pixel centre, pixels (x right, y down); 0 without TAA
    float2 taa_jitter_prev;              // previous frame's
    uint taa_enabled;                    // 1: the TAA resolve runs (the shading output is jittered)
    uint taa_debug;                      // TAA_DEBUG_*: 0 normal, 1 velocity, 2 history rejection
    float taa_sharpen;                   // strength of the CAS-like sharpen applied to the resolved image by the tonemap (0 = off)
    uint taa_pad;
    // Soft sun shadows (render/shadow_sun.hpp, shaders/shadow_sun.slang).
    float sun_tan_radius;           // tan of the sun disk's angular radius (--sun-angle, default 1 degree): the shadow rays are spread over this cone
    uint shadow_filter_iterations;  // a-trous filter iterations after the temporal accumulation, 0..5 (--shadow-filter)
    uint shadow_flags;              // SHADOW_FLAG_*
    uint shadow_pad;
    BM_PTR(GpuLight) lights;
    BM_PTR(uint) lights_mask;
    uint light_count;
    uint lights_pad[3];  // reserve: no layout rule can disagree about the fields above
    BM_PTR(RtInstance) rt_instances;
    uint rt_instance_count;
    uint rt_pad;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(CameraInfo) == 352 && alignof(CameraInfo) == 4);
static_assert(offsetof(CameraInfo, view) == 0);
static_assert(offsetof(CameraInfo, proj) == 64);
static_assert(offsetof(CameraInfo, view_proj) == 128);
static_assert(offsetof(CameraInfo, inv_proj) == 192);
static_assert(offsetof(CameraInfo, position) == 256);
static_assert(offsetof(CameraInfo, near_plane) == 268);
static_assert(offsetof(CameraInfo, frustum_planes) == 272);

static_assert(sizeof(Readback) == 32 && alignof(Readback) == 4);
static_assert(offsetof(Readback, triangles_culled_occlusion) == 16);

static_assert(sizeof(HizInfo) == 16 && alignof(HizInfo) == 4);
static_assert(offsetof(HizInfo, slot) == 0);
static_assert(offsetof(HizInfo, mip_count) == 4);
static_assert(offsetof(HizInfo, size) == 8);

static_assert(offsetof(GlobalData, scene) == 0);
static_assert(offsetof(GlobalData, camera) == 120);
static_assert(offsetof(GlobalData, camera_prev) == 472);
static_assert(offsetof(GlobalData, sun_direction) == 824);
static_assert(offsetof(GlobalData, sun_color) == 836);
static_assert(offsetof(GlobalData, render_size) == 848);
static_assert(offsetof(GlobalData, frame_index) == 856);
static_assert(offsetof(GlobalData, debug_view) == 860);
static_assert(offsetof(GlobalData, hiz) == 864);
static_assert(offsetof(GlobalData, readback) == 880);
static_assert(offsetof(GlobalData, sun_azimuth) == 888);
static_assert(offsetof(GlobalData, sun_elevation) == 892);
static_assert(offsetof(GlobalData, exposure) == 896);
static_assert(offsetof(GlobalData, ambient) == 900);
static_assert(offsetof(GlobalData, exposure_state) == 904);
static_assert(offsetof(GlobalData, shading_flags) == 912);
static_assert(offsetof(GlobalData, shadow_bias) == 916);
static_assert(offsetof(GlobalData, enable_shadows) == 920);
static_assert(offsetof(GlobalData, shadow_rays) == 924);
static_assert(offsetof(GlobalData, pgi) == 928);
static_assert(offsetof(GlobalData, view_proj_unjittered) == 936);
static_assert(offsetof(GlobalData, prev_view_proj_unjittered) == 1000);
static_assert(offsetof(GlobalData, taa_jitter) == 1064);
static_assert(offsetof(GlobalData, taa_jitter_prev) == 1072);
static_assert(offsetof(GlobalData, taa_enabled) == 1080);
static_assert(offsetof(GlobalData, taa_debug) == 1084);
static_assert(offsetof(GlobalData, taa_sharpen) == 1088);
static_assert(offsetof(GlobalData, taa_pad) == 1092);
static_assert(offsetof(GlobalData, sun_tan_radius) == 1096);
static_assert(offsetof(GlobalData, shadow_filter_iterations) == 1100);
static_assert(offsetof(GlobalData, shadow_flags) == 1104);
static_assert(offsetof(GlobalData, shadow_pad) == 1108);
static_assert(offsetof(GlobalData, lights) == 1112 && alignof(BM_PTR(GpuLight)) == 8);
static_assert(offsetof(GlobalData, lights_mask) == 1120);
static_assert(offsetof(GlobalData, light_count) == 1128);
static_assert(offsetof(GlobalData, lights_pad) == 1132);
static_assert(offsetof(GlobalData, rt_instances) == 1144);
static_assert(offsetof(GlobalData, rt_instance_count) == 1152);
static_assert(sizeof(GlobalData) == 1160 && alignof(GlobalData) == 8);
static_assert(sizeof(AutoExposureState) == 8 && offsetof(AutoExposureState, avg_luminance) == 4);
#endif
