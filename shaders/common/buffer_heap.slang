#pragma once
#include "../../src/shared/types.inl"
#include "../../src/shared/globals.inl"

[[vk::binding(4, 0)]] RWStructuredBuffer<Readback> bmReadbacks[];
[[vk::binding(5, 0)]] RWStructuredBuffer<GlobalData> bmGlobalsHeap[];

GlobalData bmLoadGlobals(BMRef r)
{
    return bmGlobalsHeap[r.slot][r.elem];
}

GlobalData bmLoadGlobalsElem(BMRef r, uint i)
{
    return bmGlobalsHeap[r.slot][r.elem + i];
}

[[vk::binding(6, 0)]] StructuredBuffer<GPUMesh> bmMeshes[];
[[vk::binding(7, 0)]] StructuredBuffer<GPUMaterial> bmMaterials[];
[[vk::binding(8, 0)]] RWStructuredBuffer<Transform3x4> bmTransforms[];
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> bmUints[];
[[vk::binding(10, 0)]] StructuredBuffer<float4> bmFloat4s[];
[[vk::binding(11, 0)]] RWStructuredBuffer<float3> bmFloat3s[];
[[vk::binding(12, 0)]] StructuredBuffer<float> bmFloats[];

GPUMesh bmLoadMesh(BMRef r, uint i)
{
    return bmMeshes[r.slot][r.elem + i];
}

GPUMaterial bmLoadMaterial(BMRef r, uint i)
{
    return bmMaterials[r.slot][r.elem + i];
}

Transform3x4 bmLoadTransform(BMRef r, uint i)
{
    return bmTransforms[r.slot][r.elem + i];
}

uint bmLoadUint(BMRef r, uint i)
{
    return bmUints[r.slot][r.elem + i];
}

float4 bmLoadFloat4(BMRef r, uint i)
{
    return bmFloat4s[r.slot][r.elem + i];
}

float3 bmLoadFloat3(BMRef r, uint i)
{
    return bmFloat3s[r.slot][r.elem + i];
}

float bmLoadFloat(BMRef r, uint i)
{
    return bmFloats[r.slot][r.elem + i];
}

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
