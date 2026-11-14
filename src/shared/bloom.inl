#pragma once
// Push block of bloom.slang (C++ and Slang). See render/bloom.hpp and render/bloom_math.hpp.
#include "globals.inl"

#ifdef __SLANG__
static const uint BLOOM_FLAG_KARIS = 1u;  // bloomDown: weigh the five 4-tap boxes by 1 / (1 + luma) (the first mip only)
static const uint BLOOM_GROUP_SIZE = 8u;
#else
constexpr uint BLOOM_FLAG_KARIS = 1U;
constexpr uint BLOOM_GROUP_SIZE = 8U;
#endif

struct BloomPush {
    BM_PTR(GlobalData) globals;
    uint src_slot;
    uint src_mip;
    uint2 src_size;
    uint dst_slot;
    uint2 dst_size;
    uint sampler_slot;
    uint flags;
    float blend;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(BloomPush) == 48 && offsetof(BloomPush, src_slot) == 8 && offsetof(BloomPush, src_size) == 16 && offsetof(BloomPush, dst_slot) == 24 &&
              offsetof(BloomPush, dst_size) == 28 && offsetof(BloomPush, sampler_slot) == 36 && offsetof(BloomPush, flags) == 40 &&
              offsetof(BloomPush, blend) == 44);
static_assert(sizeof(BloomPush) <= 128);
#endif
