#pragma once
// Push constants of the TAA resolve (shaders/taa.slang, render/taa.hpp) and its flags.
#include "globals.inl"

#ifdef __SLANG__
static const uint TAA_FLAG_HISTORY_VALID = 1u;  // the history image holds the resolved previous frame (not the first frame / after a resize)
static const uint TAA_FLAG_TRANSPARENT = 2u;
#else
constexpr uint TAA_FLAG_HISTORY_VALID = 1U;
constexpr uint TAA_FLAG_TRANSPARENT = 2U;
#endif

struct TaaPush {
    BM_PTR(GlobalData) globals;
    uint hdr_slot;
    uint velocity_slot;
    uint depth_slot;
    uint history_slot;
    uint out_slot;
    uint sampler_slot;
    uint flags;
    uint velocity_transparent_slot;
    uint reactive_slot;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(TaaPush) == 48 && offsetof(TaaPush, hdr_slot) == 8 && offsetof(TaaPush, flags) == 32 &&
              offsetof(TaaPush, velocity_transparent_slot) == 36 && offsetof(TaaPush, reactive_slot) == 40);
static_assert(sizeof(TaaPush) <= 128);
#endif
