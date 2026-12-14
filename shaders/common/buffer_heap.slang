#pragma once
#include "../../src/shared/types.inl"
#include "../../src/shared/globals.inl"

[[vk::binding(4, 0)]] RWStructuredBuffer<Readback> bmReadbacks[];

bool bmIsNull(BMRef r)
{
    return r.slot == 0xFFFFFFFFu;
}

void bmReadbackAddMeshesFrustum(BMRef r, uint v)
{
    InterlockedAdd(bmReadbacks[r.slot][r.elem].meshes_culled_frustum, v);
}

void bmReadbackAddMeshesOcclusion(BMRef r, uint v)
{
    InterlockedAdd(bmReadbacks[r.slot][r.elem].meshes_culled_occlusion, v);
}

void bmReadbackAddMeshletsFrustum(BMRef r, uint v)
{
    InterlockedAdd(bmReadbacks[r.slot][r.elem].meshlets_culled_frustum, v);
}

void bmReadbackAddMeshletsOcclusion(BMRef r, uint v)
{
    InterlockedAdd(bmReadbacks[r.slot][r.elem].meshlets_culled_occlusion, v);
}

void bmReadbackAddTrianglesOcclusion(BMRef r, uint v)
{
    InterlockedAdd(bmReadbacks[r.slot][r.elem].triangles_culled_occlusion, v);
}
