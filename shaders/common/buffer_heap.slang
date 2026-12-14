#pragma once
#include "../../src/shared/types.inl"
#include "../../src/shared/globals.inl"
#include "../../src/shared/csm.inl"
#include "../../src/shared/transparent.inl"
#include "../../src/shared/skinjob.inl"
#include "../../src/shared/exposure.inl"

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
[[vk::binding(10, 0)]] RWStructuredBuffer<float4> bmFloat4s[];
[[vk::binding(11, 0)]] RWStructuredBuffer<float3> bmFloat3s[];
[[vk::binding(12, 0)]] RWStructuredBuffer<float> bmFloats[];
[[vk::binding(13, 0)]] StructuredBuffer<Meshlet> bmMeshlets[];
[[vk::binding(14, 0)]] StructuredBuffer<BoundingSphere> bmSpheres[];
[[vk::binding(15, 0)]] StructuredBuffer<Aabb> bmAabbs[];
[[vk::binding(16, 0)]] StructuredBuffer<float2> bmFloat2s[];
[[vk::binding(17, 0)]] StructuredBuffer<uint4> bmUint4s[];
[[vk::binding(18, 0)]] RWStructuredBuffer<uint2> bmUint2s[];
[[vk::binding(19, 0)]] RWStructuredBuffer<MeshInstance> bmMeshInstances[];
[[vk::binding(20, 0)]] RWStructuredBuffer<MeshletInstance> bmMeshletInstances[];
[[vk::binding(21, 0)]] StructuredBuffer<MeshInstancesHead> bmMeshInstancesHeads[];
[[vk::binding(22, 0)]] RWStructuredBuffer<WorkExpansionHead> bmWorkHeads[];
[[vk::binding(23, 0)]] RWStructuredBuffer<MeshletInstancesHead> bmMeshletHeads[];
[[vk::binding(24, 0)]] RWStructuredBuffer<VisbufferDrawCommand> bmDrawCommands[];
[[vk::binding(25, 0)]] RWStructuredBuffer<CsmData> bmCsmDatas[];
[[vk::binding(26, 0)]] RWStructuredBuffer<AutoExposureState> bmExposureStates[];
[[vk::binding(27, 0)]] RWStructuredBuffer<PgiData> bmPgiDatas[];
[[vk::binding(28, 0)]] RWStructuredBuffer<PgiProbeState> bmProbes[];
[[vk::binding(29, 0)]] StructuredBuffer<GpuLight> bmLights[];
[[vk::binding(30, 0)]] StructuredBuffer<RtInstance> bmRtInstances[];
[[vk::binding(31, 0)]] StructuredBuffer<TransparentDraw> bmTransparentDraws[];
[[vk::binding(32, 0)]] StructuredBuffer<SkinJob> bmSkinJobs[];
[[vk::binding(35, 0)]] StructuredBuffer<CameraInfo> bmCameras[];
[[vk::binding(36, 0)]] StructuredBuffer<GPUScenePointers> bmScenePointers[];
[[vk::binding(37, 0)]] StructuredBuffer<LightsRegion> bmLightsRegions[];
[[vk::binding(38, 0)]] StructuredBuffer<CsmCullMeshesPush> bmCsmCullMeshes[];
[[vk::binding(39, 0)]] StructuredBuffer<CsmCullMeshletsPush> bmCsmCullMeshlets[];
[[vk::binding(40, 0)]] StructuredBuffer<CsmDrawPush> bmCsmDraws[];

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

void bmStoreFloat4(BMRef r, uint i, float4 v)
{
    bmFloat4s[r.slot][r.elem + i] = v;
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

Meshlet bmLoadMeshlet(BMRef r, uint i)
{
    return bmMeshlets[r.slot][r.elem + i];
}

BoundingSphere bmLoadSphere(BMRef r, uint i)
{
    return bmSpheres[r.slot][r.elem + i];
}

Aabb bmLoadAabb(BMRef r, uint i)
{
    return bmAabbs[r.slot][r.elem + i];
}

float2 bmLoadFloat2(BMRef r, uint i)
{
    return bmFloat2s[r.slot][r.elem + i];
}

uint4 bmLoadUint4(BMRef r, uint i)
{
    return bmUint4s[r.slot][r.elem + i];
}

uint2 bmLoadUint2(BMRef r, uint i)
{
    return bmUint2s[r.slot][r.elem + i];
}

void bmStoreUint2(BMRef r, uint i, uint2 v)
{
    bmUint2s[r.slot][r.elem + i] = v;
}

void bmStoreUint(BMRef r, uint i, uint v)
{
    bmUints[r.slot][r.elem + i] = v;
}

uint bmAtomicAddUint(BMRef r, uint i, uint v)
{
    uint orig = 0;
    InterlockedAdd(bmUints[r.slot][r.elem + i], v, orig);
    return orig;
}

uint bmAtomicOrUint(BMRef r, uint i, uint v)
{
    uint orig = 0;
    InterlockedOr(bmUints[r.slot][r.elem + i], v, orig);
    return orig;
}

uint bmAtomicExchangeUint(BMRef r, uint i, uint v)
{
    uint orig = 0;
    InterlockedExchange(bmUints[r.slot][r.elem + i], v, orig);
    return orig;
}

void bmStoreFloat(BMRef r, uint i, float v)
{
    bmFloats[r.slot][r.elem + i] = v;
}

void bmStoreFloat3(BMRef r, uint i, float3 v)
{
    bmFloat3s[r.slot][r.elem + i] = v;
}

MeshInstance bmLoadMeshInstance(BMRef r, uint i)
{
    return bmMeshInstances[r.slot][r.elem + i];
}

MeshletInstance bmLoadMeshletInstance(BMRef r, uint i)
{
    return bmMeshletInstances[r.slot][r.elem + i];
}

void bmStoreMeshletInstance(BMRef r, uint i, MeshletInstance v)
{
    bmMeshletInstances[r.slot][r.elem + i] = v;
}

MeshInstancesHead bmLoadMeshInstancesHead(BMRef r)
{
    return bmMeshInstancesHeads[r.slot][r.elem];
}

WorkExpansionHead bmLoadWorkHead(BMRef r)
{
    return bmWorkHeads[r.slot][r.elem];
}

uint bmWorkAddThreadCount(BMRef r, uint v)
{
    uint orig = 0;
    InterlockedAdd(bmWorkHeads[r.slot][r.elem].thread_count, v, orig);
    return orig;
}

uint bmWorkAddArgCount(BMRef r, uint v)
{
    uint orig = 0;
    InterlockedAdd(bmWorkHeads[r.slot][r.elem].arg_count, v, orig);
    return orig;
}

void bmWorkMaxDispatchX(BMRef r, uint v)
{
    uint orig = 0;
    InterlockedMax(bmWorkHeads[r.slot][r.elem].dispatchX, v, orig);
}

MeshletInstancesHead bmLoadMeshletHead(BMRef r)
{
    return bmMeshletHeads[r.slot][r.elem];
}

uint bmMeshletHeadAddCount(BMRef r, uint v)
{
    uint orig = 0;
    InterlockedAdd(bmMeshletHeads[r.slot][r.elem].count, v, orig);
    return orig;
}

void bmMeshletHeadOrOverflow(BMRef r, uint v)
{
    uint orig = 0;
    InterlockedOr(bmMeshletHeads[r.slot][r.elem].overflow, v, orig);
}

uint bmMeshletHeadAddListCount(BMRef r, uint list, uint v)
{
    uint orig = 0;
    InterlockedAdd(bmMeshletHeads[r.slot][r.elem].list_count[list], v, orig);
    return orig;
}

void bmMeshletHeadSetListCount(BMRef r, uint list, uint v)
{
    bmMeshletHeads[r.slot][r.elem].list_count[list] = v;
}

void bmMeshletHeadSetCount(BMRef r, uint v)
{
    bmMeshletHeads[r.slot][r.elem].count = v;
}

void bmMeshletHeadSetPassBegin(BMRef r, uint list, uint v)
{
    bmMeshletHeads[r.slot][r.elem].pass_begin[list] = v;
}

void bmStoreDrawCommand(BMRef r, uint i, VisbufferDrawCommand v)
{
    bmDrawCommands[r.slot][r.elem + i] = v;
}

CsmData bmLoadCsmData(BMRef r)
{
    return bmCsmDatas[r.slot][r.elem];
}

AutoExposureState bmLoadExposureState(BMRef r)
{
    return bmExposureStates[r.slot][r.elem];
}

void bmStoreExposureState(BMRef r, AutoExposureState v)
{
    bmExposureStates[r.slot][r.elem] = v;
}

PgiData bmLoadPgiData(BMRef r)
{
    return bmPgiDatas[r.slot][r.elem];
}

PgiProbeState bmLoadProbeState(BMRef r, uint i)
{
    return bmProbes[r.slot][r.elem + i];
}

GpuLight bmLoadLight(BMRef r, uint i)
{
    return bmLights[r.slot][r.elem + i];
}

RtInstance bmLoadRtInstance(BMRef r, uint i)
{
    return bmRtInstances[r.slot][r.elem + i];
}

TransparentDraw bmLoadTransparentDraw(BMRef r, uint i)
{
    return bmTransparentDraws[r.slot][r.elem + i];
}

SkinJob bmLoadSkinJob(BMRef r, uint i)
{
    return bmSkinJobs[r.slot][r.elem + i];
}

CameraInfo bmLoadCamera(BMRef r, uint i)
{
    return bmCameras[r.slot][r.elem + i];
}

GPUScenePointers bmLoadScenePointersElem(BMRef r, uint i)
{
    return bmScenePointers[r.slot][r.elem + i];
}

LightsRegion bmLoadLightsRegionElem(BMRef r, uint i)
{
    return bmLightsRegions[r.slot][r.elem + i];
}

CsmCullMeshesPush bmLoadCsmCullMeshesElem(BMRef r, uint i)
{
    return bmCsmCullMeshes[r.slot][r.elem + i];
}

CsmCullMeshletsPush bmLoadCsmCullMeshletsElem(BMRef r, uint i)
{
    return bmCsmCullMeshlets[r.slot][r.elem + i];
}

CsmDrawPush bmLoadCsmDrawElem(BMRef r, uint i)
{
    return bmCsmDraws[r.slot][r.elem + i];
}

MeshInstancesHead bmLoadMeshInstancesHeadElem(BMRef r, uint i)
{
    return bmMeshInstancesHeads[r.slot][r.elem + i];
}

WorkExpansionHead bmLoadWorkHeadElem(BMRef r, uint i)
{
    return bmWorkHeads[r.slot][r.elem + i];
}

MeshletInstancesHead bmLoadMeshletHeadElem(BMRef r, uint i)
{
    return bmMeshletHeads[r.slot][r.elem + i];
}

VisbufferDrawCommand bmLoadDrawCommand(BMRef r, uint i)
{
    return bmDrawCommands[r.slot][r.elem + i];
}

Readback bmLoadReadback(BMRef r, uint i)
{
    return bmReadbacks[r.slot][r.elem + i];
}

AutoExposureState bmLoadExposureStateElem(BMRef r, uint i)
{
    return bmExposureStates[r.slot][r.elem + i];
}

PgiData bmLoadPgiDataElem(BMRef r, uint i)
{
    return bmPgiDatas[r.slot][r.elem + i];
}

CsmData bmLoadCsmDataElem(BMRef r, uint i)
{
    return bmCsmDatas[r.slot][r.elem + i];
}

void bmStoreMeshInstance(BMRef r, uint i, MeshInstance v)
{
    bmMeshInstances[r.slot][r.elem + i] = v;
}

void bmStoreProbeState(BMRef r, uint i, PgiProbeState v)
{
    bmProbes[r.slot][r.elem + i] = v;
}
