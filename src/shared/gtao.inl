#pragma once
#include "globals.inl"

#ifdef __SLANG__
static const uint GTAO_MAX_MIPS = 5u;
static const uint GTAO_PUSH_HISTORY_VALID = 1u;
#else
constexpr uint GTAO_MAX_MIPS = 5U;
constexpr uint GTAO_PUSH_HISTORY_VALID = 1U;
#endif

struct GtaoPush {
    BM_PTR(GlobalData) globals;
    uint depth_slot;
    uint normal_slot;
    uint src_slot;
    uint edges_slot;
    uint out_slot;
    uint out_edges_slot;
    uint mip_slot[GTAO_MAX_MIPS];
    uint mip_count;
    uint scale;
    uint2 size;
    uint slices;
    uint steps;
    uint final_apply;
    float radius;         // world units (before XeGTAO's radius multiplier)
    float falloff;        // falloff range, relative to the radius [0, 1]
    float final_power;    // occlusion = pow(occlusion, final_power)
    float thin_occluder;  // thin occluder compensation [0, 0.7]
    float denoise_beta;
    uint velocity_slot;
    uint history_slot;
    uint flags;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(offsetof(GtaoPush, depth_slot) == 8 && offsetof(GtaoPush, out_edges_slot) == 28 && offsetof(GtaoPush, mip_slot) == 32 &&
              offsetof(GtaoPush, mip_count) == 52 && offsetof(GtaoPush, scale) == 56 && offsetof(GtaoPush, size) == 60 &&
              offsetof(GtaoPush, slices) == 68 && offsetof(GtaoPush, final_apply) == 76 && offsetof(GtaoPush, radius) == 80 &&
              offsetof(GtaoPush, denoise_beta) == 96 && offsetof(GtaoPush, velocity_slot) == 100 &&
              offsetof(GtaoPush, history_slot) == 104 && offsetof(GtaoPush, flags) == 108);
static_assert(sizeof(GtaoPush) == 112 && sizeof(GtaoPush) <= 128);
#endif
