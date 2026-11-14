#pragma once
// Probe GI (render/pgi.hpp, shaders/pgi_trace.slang, pgi_update.slang, common/pgi.slang): structs shared between C++ and Slang.
// Design after Timberdoodle's PGI (src/shader_shared/pgi.inl, Copyright 2023 Patrick Ahrens, Matej Sakmary, Apache License 2.0),
// simplified: dense toroidal probe grids per cascade (no sparse request pass), octahedral irradiance + distance-moment atlases.
#include "types.inl"

#ifdef __SLANG__
static const uint PGI_MAX_CASCADES = 6u;
static const uint PGI_IRR_RES = 8u;      // irradiance texels per probe edge (interior; +2 gutter texels in the atlas)
static const uint PGI_VIS_RES = 12u;     // visibility (distance moments) texels per probe edge
static const uint PGI_MAX_RAYS = 144u;   // rays per probe (trace_res^2, trace_res <= 12)
static const uint PGI_GROUP_SIZE = 64u;  // threads of the trace / update workgroups (one workgroup per probe)
static const uint PGI_AGE_MASK = 0xFFFFu;
static const uint PGI_INFO_INSIDE = 0x10000u;  // classification OFF: the probe sits inside geometry (back face fraction, hysteretic) or has no free space: never sampled
static const uint PGI_INFO_FRONT_SHIFT = 20u;  // bits 20..27: distance to the nearest front face hit of the last update, in 1/128 spacings (255 = far); diagnostics only
static const uint PGI_INFO_FRONT_MASK = 0xFFu;
static const uint PGI_INFO_MOVES_SHIFT = 28u;
static const uint PGI_MAX_RELOC_MOVES = 12u;
static const float PGI_RELOC_DEADBAND = 0.02;   // offset changes below this fraction of the spacing are ignored
static const float PGI_RELOC_FREE_SPACE = 0.3;  // a probe whose farthest hit is nearer than this fraction of the spacing sees no free space
static const float PGI_BAD_SMOOTHING = 0.35;    // weight of the new value in the running average of the bad fraction
static const uint PGI_FLAG_MULTIBOUNCE = 1u;   // ray hits are lit with the probes' own irradiance too
static const uint PGI_FLAG_RELOCATE = 4u;      // probe relocation + hysteretic classification (off: the legacy rule, every update decides alone, no offsets)
static const uint PGI_FLAG_WORLD = 8u;         // the LAST cascade is the static world cascade over the scene bounds (never follows the camera; the selection ends there)
static const uint PGI_FLAG_FREEZE = 2u;        // no probe is traced / updated any more (the flicker tool: isolates the sampling from the probe noise)
static const float3 PGI_LATTICE_OFFSET = float3(0.31, 0.37, 0.43);
static const float PGI_CASCADE_BLEND = 0.3;
#else
constexpr uint PGI_MAX_CASCADES = 6U;
constexpr uint PGI_IRR_RES = 8U;
constexpr uint PGI_VIS_RES = 12U;
constexpr uint PGI_MAX_RAYS = 144U;
constexpr uint PGI_GROUP_SIZE = 64U;
constexpr uint PGI_AGE_MASK = 0xFFFFU;
constexpr uint PGI_INFO_INSIDE = 0x10000U;
constexpr uint PGI_INFO_FRONT_SHIFT = 20U;
constexpr uint PGI_INFO_FRONT_MASK = 0xFFU;
constexpr uint PGI_INFO_MOVES_SHIFT = 28U;
constexpr uint PGI_MAX_RELOC_MOVES = 12U;
constexpr float PGI_RELOC_DEADBAND = 0.02F;
constexpr float PGI_RELOC_FREE_SPACE = 0.3F;
constexpr float PGI_BAD_SMOOTHING = 0.35F;
constexpr uint PGI_FLAG_MULTIBOUNCE = 1U;
constexpr uint PGI_FLAG_RELOCATE = 4U;
constexpr uint PGI_FLAG_WORLD = 8U;
constexpr uint PGI_FLAG_FREEZE = 2U;
constexpr float3 PGI_LATTICE_OFFSET{0.31F, 0.37F, 0.43F};
constexpr float PGI_CASCADE_BLEND = 0.3F;
#endif

struct PgiCascade {
    int3 base;
    float spacing;
    float inv_spacing;
    float max_dist;  // distances stored in the visibility atlas are clamped to this
};

struct PgiProbeState {
    int3 lattice;
    uint info;
    float3 offset;
    float bad;
};

struct PgiData {
    BM_PTR(PgiProbeState) probes;
    BM_PTR(float4) trace;
    int3 grid_dim;
    uint cascade_count;
    uint trace_res;
    uint rays;
    uint update_period;
    uint warm_updates;
    uint tiles_x;
    uint tiles_y;
    uint probes_per_cascade;
    uint irr_slot;
    uint vis_slot;
    uint sampler_slot;
    uint irr_storage;
    uint vis_storage;
    uint flags;
    float hysteresis;
    float vis_hysteresis;
    float normal_bias;
    float view_bias;
    float max_radiance;
    uint gi_half_slot;     // bindless sampled slot of the half resolution probe GI image (pgi_eval_screen output, shade_opaque input)
    uint gi_half_storage;  // its storage slot
    float ambient_fill;    // fraction of the analytic ambient added unoccluded to the screen GI (keeps deep shadow from being pure black)
    float cascade_blend;   // PGI_CASCADE_BLEND
    float3 camera;         // the (unquantised) position the windows follow: the cascade of a surface point is chosen by its distance from here
    float reserved;
    float reloc_max;       // relocation offset limit per axis, fraction of the cascade spacing (0.45)
    float reloc_min_front; // a probe is pushed away from front faces closer than this, fraction of the spacing (0.1)
    float off_above;       // classification: ON -> OFF when the smoothed bad fraction exceeds this (0.25)
    float on_below;        // classification: OFF -> ON when it falls below this (0.15)
    PgiCascade cascades[PGI_MAX_CASCADES];
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(PgiCascade) == 24 && alignof(PgiCascade) == 4);
static_assert(offsetof(PgiCascade, base) == 0);
static_assert(offsetof(PgiCascade, spacing) == 12);
static_assert(offsetof(PgiCascade, inv_spacing) == 16);
static_assert(offsetof(PgiCascade, max_dist) == 20);

static_assert(sizeof(PgiProbeState) == 32 && alignof(PgiProbeState) == 4);
static_assert(offsetof(PgiProbeState, lattice) == 0);
static_assert(offsetof(PgiProbeState, info) == 12);
static_assert(offsetof(PgiProbeState, offset) == 16);
static_assert(offsetof(PgiProbeState, bad) == 28);

static_assert(offsetof(PgiData, probes) == 0);
static_assert(offsetof(PgiData, trace) == 8);
static_assert(offsetof(PgiData, grid_dim) == 16);
static_assert(offsetof(PgiData, cascade_count) == 28);
static_assert(offsetof(PgiData, trace_res) == 32);
static_assert(offsetof(PgiData, rays) == 36);
static_assert(offsetof(PgiData, update_period) == 40);
static_assert(offsetof(PgiData, warm_updates) == 44);
static_assert(offsetof(PgiData, tiles_x) == 48);
static_assert(offsetof(PgiData, tiles_y) == 52);
static_assert(offsetof(PgiData, probes_per_cascade) == 56);
static_assert(offsetof(PgiData, irr_slot) == 60);
static_assert(offsetof(PgiData, vis_slot) == 64);
static_assert(offsetof(PgiData, sampler_slot) == 68);
static_assert(offsetof(PgiData, irr_storage) == 72);
static_assert(offsetof(PgiData, vis_storage) == 76);
static_assert(offsetof(PgiData, flags) == 80);
static_assert(offsetof(PgiData, hysteresis) == 84);
static_assert(offsetof(PgiData, vis_hysteresis) == 88);
static_assert(offsetof(PgiData, normal_bias) == 92);
static_assert(offsetof(PgiData, view_bias) == 96);
static_assert(offsetof(PgiData, max_radiance) == 100);
static_assert(offsetof(PgiData, gi_half_slot) == 104);
static_assert(offsetof(PgiData, gi_half_storage) == 108);
static_assert(offsetof(PgiData, ambient_fill) == 112);
static_assert(offsetof(PgiData, cascade_blend) == 116);
static_assert(offsetof(PgiData, camera) == 120);
static_assert(offsetof(PgiData, reserved) == 132);
static_assert(offsetof(PgiData, reloc_max) == 136);
static_assert(offsetof(PgiData, reloc_min_front) == 140);
static_assert(offsetof(PgiData, off_above) == 144);
static_assert(offsetof(PgiData, on_below) == 148);
static_assert(offsetof(PgiData, cascades) == 152);
static_assert(sizeof(PgiData) == 296 && alignof(PgiData) == 8);
#endif
