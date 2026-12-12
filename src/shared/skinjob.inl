#pragma once
#include "types.inl"

struct SkinJob {
    BM_PTR(float3) verts;
    uint entity_index;
    uint mesh_index;
    uint vertex_count;
    uint pad0;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(SkinJob) == 24 && alignof(SkinJob) == 8);
static_assert(offsetof(SkinJob, entity_index) == 8);
static_assert(offsetof(SkinJob, mesh_index) == 12);
static_assert(offsetof(SkinJob, vertex_count) == 16);
#endif
