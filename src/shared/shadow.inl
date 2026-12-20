#pragma once
#include "globals.inl"

#ifdef __SLANG__
static const uint SHADOW_PUSH_HISTORY_VALID = 1u;  // the history image holds the accumulated result of the previous frame
#else
constexpr uint SHADOW_PUSH_HISTORY_VALID = 1U;
#endif

struct ShadowPush {
    BM_REF(GlobalData) globals;
    uint depth_slot;
    uint normal_slot;
    uint velocity_slot;
    uint in_slot;
    uint history_slot;
    uint out_slot;
    uint step;
    uint iteration;
    uint flags;
    uint scale;
    uint flags_storage_slot;  // spatial mode: the per 8 x 8 group "needs the blur" flags (R8_UINT): written by shadowTraceSpatial (storage slot) ...
    uint flags_sampled_slot;  // ... read by shadowBlur (sampled slot)
    uint artist_params_slot;
    uint artist_params_offset;
    uint artist_sampler_slot;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(ShadowPush) == 68 && offsetof(ShadowPush, depth_slot) == 8 && offsetof(ShadowPush, flags) == 40 && offsetof(ShadowPush, scale) == 44 &&
              offsetof(ShadowPush, flags_storage_slot) == 48 && offsetof(ShadowPush, flags_sampled_slot) == 52 &&
              offsetof(ShadowPush, artist_params_slot) == 56 && offsetof(ShadowPush, artist_params_offset) == 60 &&
              offsetof(ShadowPush, artist_sampler_slot) == 64);
static_assert(sizeof(ShadowPush) <= 128);
#endif
