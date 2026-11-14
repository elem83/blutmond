#pragma once
#include "types.inl"

struct TransmissionPush {
    uint src_slot;   // sampled RGBA16F/full HDR source
    uint dst_slot;   // storage RGBA16F destination
    uint src_x;
    uint src_y;
    uint dst_x;
    uint dst_y;
    uint mode;       // reserved: the dispatch entry point selects copy vs 2x2 box downsample
    uint src_mip;    // for downsample: source mip level read by the texel loads
};

#ifndef __SLANG__
#include <cstddef>
static_assert(sizeof(TransmissionPush) == 32 && offsetof(TransmissionPush, mode) == 24);
#endif
