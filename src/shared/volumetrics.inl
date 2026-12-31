#pragma once
#include "types.inl"
#include "globals.inl"
#include "csm.inl"
#include "brixelizer.inl"

#ifdef __SLANG__
static const uint MAX_FOG_VOLUMES = 64u;
static const uint VOLUMETRIC_DEFAULT_X = 160u;
static const uint VOLUMETRIC_DEFAULT_Y = 90u;
static const uint VOLUMETRIC_DEFAULT_Z = 64u;
static const uint VOLUMETRIC_NON_RT_DEFAULT_X = 240u;
static const uint VOLUMETRIC_NON_RT_DEFAULT_Y = 135u;
static const uint VOLUMETRIC_NON_RT_DEFAULT_Z = 96u;
static const uint VOLUMETRIC_GROUP_X = 8u;
static const uint VOLUMETRIC_GROUP_Y = 8u;
static const uint VOLUMETRIC_GROUP_Z = 4u;
static const uint FOG_VOLUME_BOX = 0u;
static const uint FOG_VOLUME_SPHERE = 1u;
static const uint FOG_VOLUME_CYLINDER = 2u;
static const uint FOG_VOLUME_FLAG_ADDITIVE = 1u;
static const uint FOG_VOLUME_FLAG_HEIGHT_FALLOFF = 2u;
static const uint FOG_VOLUME_FLAG_NOISE = 4u;
#else
constexpr uint MAX_FOG_VOLUMES = 64U;
constexpr uint VOLUMETRIC_DEFAULT_X = 160U;
constexpr uint VOLUMETRIC_DEFAULT_Y = 90U;
constexpr uint VOLUMETRIC_DEFAULT_Z = 64U;
constexpr uint VOLUMETRIC_NON_RT_DEFAULT_X = 240U;
constexpr uint VOLUMETRIC_NON_RT_DEFAULT_Y = 135U;
constexpr uint VOLUMETRIC_NON_RT_DEFAULT_Z = 96U;
constexpr uint VOLUMETRIC_GROUP_X = 8U;
constexpr uint VOLUMETRIC_GROUP_Y = 8U;
constexpr uint VOLUMETRIC_GROUP_Z = 4U;
constexpr uint FOG_VOLUME_BOX = 0U;
constexpr uint FOG_VOLUME_SPHERE = 1U;
constexpr uint FOG_VOLUME_CYLINDER = 2U;
constexpr uint FOG_VOLUME_FLAG_ADDITIVE = 1U;
constexpr uint FOG_VOLUME_FLAG_HEIGHT_FALLOFF = 2U;
constexpr uint FOG_VOLUME_FLAG_NOISE = 4U;
#endif

struct FogVolume {
    Transform3x4 world_to_local;
    float3 color;
    float density;
    float3 emission;
    float anisotropy;
    float edge_falloff;
    float height_falloff;
    float noise_strength;
    float noise_scale;
    float3 noise_speed;
    uint shape;
    uint flags;
    float base_height;
    float blend;
    float pad0;
};

struct VolumetricData {
    uint3 grid_size;
    float near_z;
    float far_z;
    float global_density;
    float height_falloff;
    float base_height;
    float3 global_color;
    float anisotropy;
    float ambient_scale;
    float sun_scale;
    float temporal_blend;
    uint history_valid;
    BM_REF(FogVolume) volumes;
    uint volume_count;
    uint use_rt_shadows;
    BM_REF(CsmData) csm;
    uint punctual_shadow_rays;
    float max_extinction;
    float2 jitter;
    float z_jitter;
    float dither_strength;
};

struct VolumetricInjectPush {
    BM_REF(GlobalData) globals;
    BM_REF(VolumetricData) data;
    uint scatter_write_slot;
    uint scatter_hist_slot;
    uint sampler_slot;
    uint depth_slot;
    uint brix_context_info_slot;
    uint brix_brick_aabbs_slot;
    uint brix_sdf_atlas_slot;
    uint brix_sdf_sampler_slot;
    uint brix_cascade_count;
    uint brix_pad0;
    BrixCascadeSlots brix_cascades[4];
};

struct VolumetricIntegratePush {
    BM_REF(GlobalData) globals;
    BM_REF(VolumetricData) data;
    uint scatter_read_slot;
    uint integrated_write_slot;
    uint pad0;
    uint pad1;
};

struct VolumetricApplyPush {
    BM_REF(GlobalData) globals;
    BM_REF(VolumetricData) data;
    uint integrated_read_slot;
    uint depth_slot;
    uint hdr_slot;
    uint sampler_slot;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(FogVolume) == 128 && alignof(FogVolume) == 4);
static_assert(offsetof(FogVolume, color) == 48);
static_assert(offsetof(FogVolume, density) == 60);
static_assert(offsetof(FogVolume, emission) == 64);
static_assert(offsetof(FogVolume, anisotropy) == 76);
static_assert(offsetof(FogVolume, noise_speed) == 96);
static_assert(offsetof(FogVolume, shape) == 108);
static_assert(offsetof(FogVolume, flags) == 112);

static_assert(sizeof(VolumetricData) == 112 && alignof(VolumetricData) == 4);
static_assert(offsetof(VolumetricData, near_z) == 12);
static_assert(offsetof(VolumetricData, global_color) == 32);
static_assert(offsetof(VolumetricData, volumes) == 64);
static_assert(offsetof(VolumetricData, csm) == 80);
static_assert(offsetof(VolumetricData, jitter) == 96);

static_assert(sizeof(VolumetricInjectPush) == 88 && alignof(VolumetricInjectPush) == 4);
static_assert(sizeof(VolumetricIntegratePush) == 32 && alignof(VolumetricIntegratePush) == 4);
static_assert(sizeof(VolumetricApplyPush) == 32 && alignof(VolumetricApplyPush) == 4);
#endif
