#pragma once
#include "csm.inl"
#include "globals.inl"
#include "scene.inl"
#include "types.inl"

struct TransparentDraw {
    float4x4 world;         // object -> world (already includes the scene's world transform)
    uint mesh_index;        // GPUMesh index = mesh group * MAX_LODS + lod
    uint material_index;    // GPUMaterial index
    uint meshlet_count;     // meshlets of this LOD: the mesh-shader dispatch size
    uint blend_mode;        // BLEND_MODE_*: which pipeline the draw binds
    uint entity_index;
    uint pad_;
};

// forward_glass.slang: one push block shared by the mesh and fragment stages.
struct TransparentPush {
    BM_REF(GlobalData) globals;
    BM_REF(TransparentDraw) draws;
    uint draw_index;
    uint scene_color_slot;          // full mip-chain scene-colour copy (refraction source)
    uint scene_color_mips;          // mip count of scene_color_slot
    uint scene_color_sampler_slot;  // clamp/linear sampler for the screen-space chain (never a material sampler)
    uint pad1;
    uint depth_slot;                // full-resolution opaque reverse-Z depth (foreground-leak rejection)
    uint gbuf_depth_slot;           // half-resolution linear view distance (probe GI upsample)
    uint gbuf_normal_slot;          // half-resolution normal + roughness
    uint shadow_slot;               // filtered sun shadow image (0: hard ray)
    uint shadow_scale;              // shadow image resolution divisor
    uint rt_refraction;             // 1: traceRadiance refraction path
    uint max_transmissive;          // transmissive event budget
    float thickness_scale;          // multiplies KHR_materials_volume.thickness
    float refraction;               // extra screen-space offset strength (1 = physical)
    float leak_tolerance;           // foreground-leak depth tolerance
    float max_distance;             // RT refraction ray length
    uint rt_reflection;             // 1: trace the specular reflection lobe instead of the PGI/probe estimate
    float reflection_cut;           // trace only while roughness <= this (rough glass keeps the analytic path)
    BM_REF(CsmData) csm;
    uint artist_params_slot;
    uint artist_params_offset;
    uint artist_sampler_slot;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(TransparentDraw) == 88 && offsetof(TransparentDraw, mesh_index) == 64 &&
              offsetof(TransparentDraw, material_index) == 68 && offsetof(TransparentDraw, meshlet_count) == 72 &&
              offsetof(TransparentDraw, blend_mode) == 76 && offsetof(TransparentDraw, entity_index) == 80);
static_assert(sizeof(TransparentPush) == 108 && offsetof(TransparentPush, draw_index) == 16 &&
              offsetof(TransparentPush, scene_color_slot) == 20 && offsetof(TransparentPush, depth_slot) == 36 &&
              offsetof(TransparentPush, thickness_scale) == 64 && offsetof(TransparentPush, reflection_cut) == 84 &&
              offsetof(TransparentPush, csm) == 88 && offsetof(TransparentPush, artist_params_slot) == 96 &&
              offsetof(TransparentPush, artist_params_offset) == 100 && offsetof(TransparentPush, artist_sampler_slot) == 104 &&
              sizeof(TransparentPush) == 108);
#endif
