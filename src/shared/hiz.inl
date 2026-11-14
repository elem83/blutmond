#pragma once
// HiZ pyramid constants and the gen_hiz push block (C++ and Slang). See render/hiz.hpp.
#include "globals.inl"

#ifdef __SLANG__
static const uint HIZ_TILE = 64u;        // mip 0 texels per workgroup edge: one workgroup reduces a 64x64 tile down to 1 texel (mip 6)
static const uint HIZ_TILE_MIPS = 7u;
static const uint HIZ_MAX_MIPS = 16u;    // array size in the push block
static const uint HIZ_MAX_DIMENSION = 4096u;
#else
constexpr uint HIZ_TILE = 64u;
constexpr uint HIZ_TILE_MIPS = 7u;
constexpr uint HIZ_MAX_MIPS = 16u;
constexpr uint HIZ_MAX_DIMENSION = 4096u;  // mip 6 of a 4096 pyramid is 64x64: exactly what the last workgroup can finish alone
#endif


struct GenHizPush {
    BM_PTR(uint) counter;
    uint depth_slot;
    uint mip_count;
    uint2 hiz_size;
    uint2 src_size;
    uint group_count;
    uint mip_slot[HIZ_MAX_MIPS];
};

#ifndef __SLANG__
#include <cstddef>

static_assert(offsetof(GenHizPush, depth_slot) == 8);
static_assert(offsetof(GenHizPush, hiz_size) == 16);
static_assert(offsetof(GenHizPush, src_size) == 24);
static_assert(offsetof(GenHizPush, group_count) == 32);
static_assert(offsetof(GenHizPush, mip_slot) == 36);
static_assert(sizeof(GenHizPush) == 104 && sizeof(GenHizPush) <= 128);  // 100 bytes of members, 8-aligned
#endif
