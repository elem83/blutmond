#pragma once
#include "visbuffer.inl"

struct TransmittancePush {
    BM_REF(GlobalData) globals;
    BM_REF(MeshletInstancesHead) head;
    uint visbuffer_slot;
    uint depth_slot;
    uint in_slot;
    uint out_slot;
    uint scale;
    uint rays;
    uint max_glass_layers;  // further transmissive events along a ray count as opaque (bounds the trace cost)
    uint artist_params_slot;
    uint artist_params_offset;
    uint artist_sampler_slot;
};

#ifndef __SLANG__
#include <cstddef>
static_assert(sizeof(TransmittancePush) == 56 && offsetof(TransmittancePush, visbuffer_slot) == 16 &&
              offsetof(TransmittancePush, out_slot) == 28 && offsetof(TransmittancePush, rays) == 36 &&
              offsetof(TransmittancePush, max_glass_layers) == 40 && offsetof(TransmittancePush, artist_params_slot) == 44 &&
              offsetof(TransmittancePush, artist_params_offset) == 48 && offsetof(TransmittancePush, artist_sampler_slot) == 52);
#endif
