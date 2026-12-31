#pragma once
#include "globals.inl"

#ifdef __SLANG__
static const uint BRIX_MAX_CASCADES = 4u;
static const uint BRIX_INVALID_ID = 0x00ffffffu;
static const uint BRIX_UNINITIALIZED_ID = 0xffffffffu;
static const uint BRIX_INVALID_BOTTOM_NODE = 0x7fffu;
static const uint BRIX_BRICK_ID_MASK = 0x00ffffffu;
static const uint BRIX_WRAP_MASK = 63u;
static const float BRIX_ATLAS_SIZE = 512.0;
#else
#include <cstddef>
#include <cstdint>
constexpr uint32_t BRIX_MAX_CASCADES = 4U;
constexpr uint32_t BRIX_INVALID_ID = 0x00ffffffU;
constexpr uint32_t BRIX_UNINITIALIZED_ID = 0xffffffffU;
constexpr uint32_t BRIX_INVALID_BOTTOM_NODE = 0x7fffU;
constexpr uint32_t BRIX_BRICK_ID_MASK = 0x00ffffffU;
constexpr uint32_t BRIX_WRAP_MASK = 63U;
constexpr float BRIX_ATLAS_SIZE = 512.0F;
#endif

struct BrixCascadeInfo {
    float3 grid_min;
    float voxel_size;
    float3 grid_max;
    uint flags;
    uint3 clipmap_offset;
    uint pad0;
    int3 clipmap_invalidation_offset;
    uint pad1;
    int3 ioffset;
    uint index;
    float3 grid_mid;
    uint is_enabled;
    uint2 rel_grid_min_fp16;
    uint2 rel_grid_max_fp16;
    uint pad2;
    uint pad3;
    float ivoxel_size;
    uint is_initialized;
};

struct BrixCascadeSlots {
    uint aabb_tree_slot;
    uint brick_map_slot;
};

struct BrixPgiTracePush {
    BM_REF(GlobalData) globals;
    uint context_info_slot;
    uint brick_aabbs_slot;
    uint sdf_atlas_slot;
    uint sdf_sampler_slot;
    uint cascade_count;
    uint pad0;
    BrixCascadeSlots cascades[4];
};

#ifndef __SLANG__
static_assert(sizeof(BrixCascadeInfo) == 128);
static_assert(sizeof(BrixPgiTracePush) == 64);
#endif
