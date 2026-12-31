#pragma once
#include "visbuffer.inl"
#include "csm.inl"

// Compute workgroup edge of the screen-space passes (8 x 8 threads, one pixel each).
#ifdef __SLANG__
static const uint SCREEN_GROUP_SIZE = 8u;
#else
constexpr uint SCREEN_GROUP_SIZE = 8U;
#endif

struct GenGbufferPush {
    BM_REF(GlobalData) globals;
    BM_REF(MeshletInstancesHead) head;
    uint visbuffer_slot;
    uint depth_slot;
    uint normals_full_slot;
    uint depth_half_slot;
    uint normal_rough_half_slot;
    uint albedo_metal_half_slot;
    uint velocity_slot;
    uint geom_normal_full_slot;
};

struct ShadePush {
    BM_REF(GlobalData) globals;
    BM_REF(MeshletInstancesHead) head;
    uint visbuffer_slot;
    uint hdr_slot;
    uint shadow_slot;
    uint shadow_scale;
    uint ao_slot;
    uint ao_scale;
    uint gbuf_depth_slot;
    uint gbuf_normal_slot;
    uint reflection_slot;
    uint transmittance_slot;
    uint transmittance_scale;
    uint transmittance_layers;
    BM_REF(CsmData) csm;
    uint artist_params_slot;
    uint artist_params_offset;
    uint artist_sampler_slot;
    uint depth_slot;
    uint artist_params_pad[10];
};

struct TonemapPush {
    BM_REF(GlobalData) globals;
    uint hdr_slot;
    uint ldr_slot;
    uint velocity_slot;  // bindless sampled slot of the velocity image (RG16F), only read by the GlobalData::taa_debug views
    uint bloom_slot;
    uint bloom_sampler_slot;
    float bloom_strength;
};

struct PgiPush {
    BM_REF(GlobalData) globals;
    uint gbuf_depth_slot;   // half resolution linear view distance (R32F)
    uint gbuf_normal_slot;  // half resolution normal + roughness (RGBA16F, xyz)
    uint artist_params_slot;
    uint artist_params_offset;
    uint artist_sampler_slot;
    uint pad_;
};

// pgi_debug.slang: probe disc overlay on the LDR image.
struct PgiDebugPush {
    BM_REF(GlobalData) globals;
    uint depth_slot;  // bindless sampled slot of the depth buffer (D32, reverse-Z)
    uint ldr_slot;    // bindless storage slot of the LDR image (R8G8B8A8_UNORM)
    uint cascade;
};

// cull_lights.slang (render/lights.cpp recordCull): builds the cell mask (shared/lights.inl).
struct CullLightsPush {
    BM_REF(GlobalData) globals;
};

// brdf_test.slang (the brdf-sanity selftest): writes `count` floats per probe into `out`.
struct BrdfTestPush {
    BM_REF(float) out;
    uint grid;  // roughness / NdotV grid resolution
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(GenGbufferPush) == 48 && offsetof(GenGbufferPush, visbuffer_slot) == 16 &&
              offsetof(GenGbufferPush, albedo_metal_half_slot) == 36 && offsetof(GenGbufferPush, velocity_slot) == 40 &&
              offsetof(GenGbufferPush, geom_normal_full_slot) == 44);
static_assert(sizeof(ShadePush) == 128 && offsetof(ShadePush, hdr_slot) == 20 && offsetof(ShadePush, shadow_slot) == 24 &&
              offsetof(ShadePush, shadow_scale) == 28 && offsetof(ShadePush, ao_slot) == 32 && offsetof(ShadePush, ao_scale) == 36 &&
              offsetof(ShadePush, gbuf_depth_slot) == 40 && offsetof(ShadePush, gbuf_normal_slot) == 44 &&
              offsetof(ShadePush, reflection_slot) == 48 && offsetof(ShadePush, transmittance_slot) == 52 &&
              offsetof(ShadePush, transmittance_layers) == 60 && offsetof(ShadePush, csm) == 64 &&
              offsetof(ShadePush, artist_params_slot) == 72 && offsetof(ShadePush, artist_params_offset) == 76 && offsetof(ShadePush, artist_sampler_slot) == 80);
static_assert(sizeof(TonemapPush) == 32 && offsetof(TonemapPush, ldr_slot) == 12 && offsetof(TonemapPush, velocity_slot) == 16 &&
              offsetof(TonemapPush, bloom_slot) == 20 && offsetof(TonemapPush, bloom_sampler_slot) == 24 && offsetof(TonemapPush, bloom_strength) == 28);
static_assert(sizeof(PgiPush) == 32 && offsetof(PgiPush, gbuf_depth_slot) == 8 &&
              offsetof(PgiPush, gbuf_normal_slot) == 12 && offsetof(PgiPush, artist_params_slot) == 16 &&
              offsetof(PgiPush, artist_params_offset) == 20 && offsetof(PgiPush, artist_sampler_slot) == 24);
static_assert(sizeof(PgiDebugPush) == 20 && offsetof(PgiDebugPush, cascade) == 16);
static_assert(sizeof(CullLightsPush) == 8 && alignof(CullLightsPush) == 4);
static_assert(sizeof(GenGbufferPush) <= 128 && sizeof(ShadePush) <= 128 && sizeof(TonemapPush) <= 128 && sizeof(BrdfTestPush) <= 128);
#endif
