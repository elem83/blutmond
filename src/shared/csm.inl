#pragma once
#include "cull.inl"

#ifdef __SLANG__
static const uint CSM_MAX_CASCADES = 4u;
static const uint CSM_FLAG_HARD = 1u;
#else
constexpr uint CSM_MAX_CASCADES = 4U;
constexpr uint CSM_FLAG_HARD = 1U;
#endif

struct CsmCascade {
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4 planes[6];
    float texel_world;
    float split_far;
};

struct CsmData {
    CsmCascade cascades[CSM_MAX_CASCADES];
    uint cascade_count;
    uint depth_slots[CSM_MAX_CASCADES];
    uint sampler_slot;
    uint flags;
    float4 splits;
    uint size;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct CsmCullMeshesPush {
    BM_REF(GlobalData) globals;
    BM_REF(MeshInstancesHead) mesh_instances;
    BM_REF(WorkExpansionHead) work;
    BM_REF(MeshletInstancesHead) meshlet_head;
    BM_REF(CsmData) csm;
    uint cascade;
    uint settings;
    uint args_capacity;
    uint owners_capacity;
};

struct CsmCullMeshletsPush {
    BM_REF(GlobalData) globals;
    BM_REF(MeshInstancesHead) mesh_instances;
    BM_REF(WorkExpansionHead) work;
    BM_REF(MeshletInstancesHead) meshlet_head;
    BM_REF(CsmData) csm;
    uint cascade;
    uint settings;
    uint capacity;
    uint args_capacity;
    uint pad;
    BM_REF(uint) instance_materials;
};

struct CsmDrawPush {
    BM_REF(GlobalData) globals;
    BM_REF(MeshletInstancesHead) head;
    BM_REF(CsmData) csm;
    uint list;
    uint cascade;
    uint pass;
    uint pad;
    uint artist_params_slot;
    uint artist_params_offset;
    uint artist_sampler_slot;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(CsmCascade) == 232 && alignof(CsmCascade) == 4);
static_assert(offsetof(CsmCascade, view_proj) == 0);
static_assert(offsetof(CsmCascade, inv_view_proj) == 64);
static_assert(offsetof(CsmCascade, planes) == 128);
static_assert(offsetof(CsmCascade, texel_world) == 224);
static_assert(offsetof(CsmCascade, split_far) == 228);

static_assert(offsetof(CsmData, cascades) == 0);
static_assert(offsetof(CsmData, cascade_count) == 928);
static_assert(offsetof(CsmData, depth_slots) == 932);
static_assert(offsetof(CsmData, sampler_slot) == 948);
static_assert(offsetof(CsmData, flags) == 952);
static_assert(offsetof(CsmData, splits) == 956);
static_assert(offsetof(CsmData, size) == 972);
static_assert(sizeof(CsmData) == 988 && alignof(CsmData) == 4);

static_assert(sizeof(CsmCullMeshesPush) == 56 && offsetof(CsmCullMeshesPush, csm) == 32 && offsetof(CsmCullMeshesPush, cascade) == 40 && offsetof(CsmCullMeshesPush, args_capacity) == 48);
static_assert(sizeof(CsmCullMeshletsPush) == 68 && offsetof(CsmCullMeshletsPush, csm) == 32 && offsetof(CsmCullMeshletsPush, cascade) == 40 && offsetof(CsmCullMeshletsPush, settings) == 44 && offsetof(CsmCullMeshletsPush, capacity) == 48 && offsetof(CsmCullMeshletsPush, args_capacity) == 52 && offsetof(CsmCullMeshletsPush, instance_materials) == 60);
static_assert(sizeof(CsmDrawPush) == 52 && offsetof(CsmDrawPush, csm) == 16 && offsetof(CsmDrawPush, list) == 24 && offsetof(CsmDrawPush, cascade) == 28 && offsetof(CsmDrawPush, artist_params_slot) == 40 && offsetof(CsmDrawPush, artist_params_offset) == 44 && offsetof(CsmDrawPush, artist_sampler_slot) == 48);
static_assert(sizeof(CsmCullMeshesPush) <= 128 && sizeof(CsmCullMeshletsPush) <= 128 && sizeof(CsmDrawPush) <= 128);
#endif
