#pragma once
#include "../../src/shared/types.inl"
#include "../../src/shared/globals.inl"
#include "../../src/shared/csm.inl"
#include "../../src/shared/transparent.inl"
#include "../../src/shared/skinjob.inl"
#include "../../src/shared/exposure.inl"
#include "../../src/shared/imgui_vertex.inl"
#include "../../src/shared/volumetrics.inl"

[[vk::binding(4, 0)]] RWStructuredBuffer<Readback> bmReadbacks[64];
[[vk::binding(5, 0)]] RWStructuredBuffer<GlobalData> bmGlobalsHeap[64];

GlobalData bmLoadGlobals(BMRef r)
{
    return bmGlobalsHeap[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem];
}

GlobalData bmLoadGlobalsElem(BMRef r, uint i)
{
    return bmGlobalsHeap[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

[[vk::binding(6, 0)]] StructuredBuffer<GPUMesh> bmMeshes[64];
[[vk::binding(7, 0)]] StructuredBuffer<GPUMaterial> bmMaterials[64];
[[vk::binding(8, 0)]] RWStructuredBuffer<Transform3x4> bmTransforms[256];
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> bmUints[256];
[[vk::binding(10, 0)]] RWStructuredBuffer<float4> bmFloat4s[256];
[[vk::binding(11, 0)]] RWStructuredBuffer<float3> bmFloat3s[1024];
[[vk::binding(12, 0)]] RWStructuredBuffer<float> bmFloats[256];
[[vk::binding(13, 0)]] StructuredBuffer<Meshlet> bmMeshlets[64];
[[vk::binding(14, 0)]] StructuredBuffer<BoundingSphere> bmSpheres[64];
[[vk::binding(15, 0)]] StructuredBuffer<Aabb> bmAabbs[64];
[[vk::binding(16, 0)]] StructuredBuffer<float2> bmFloat2s[64];
[[vk::binding(17, 0)]] StructuredBuffer<uint4> bmUint4s[64];
[[vk::binding(18, 0)]] RWStructuredBuffer<uint2> bmUint2s[256];
[[vk::binding(19, 0)]] RWStructuredBuffer<MeshInstance> bmMeshInstances[256];
[[vk::binding(20, 0)]] RWStructuredBuffer<MeshletInstance> bmMeshletInstances[256];
[[vk::binding(21, 0)]] StructuredBuffer<MeshInstancesHead> bmMeshInstancesHeads[256];
[[vk::binding(22, 0)]] RWStructuredBuffer<WorkExpansionHead> bmWorkHeads[256];
[[vk::binding(23, 0)]] RWStructuredBuffer<MeshletInstancesHead> bmMeshletHeads[256];
[[vk::binding(24, 0)]] RWStructuredBuffer<VisbufferDrawCommand> bmDrawCommands[64];
[[vk::binding(25, 0)]] RWStructuredBuffer<CsmData> bmCsmDatas[64];
[[vk::binding(26, 0)]] RWStructuredBuffer<AutoExposureState> bmExposureStates[64];
[[vk::binding(27, 0)]] RWStructuredBuffer<PgiData> bmPgiDatas[64];
[[vk::binding(28, 0)]] RWStructuredBuffer<PgiProbeState> bmProbes[1024];
[[vk::binding(29, 0)]] StructuredBuffer<GpuLight> bmLights[64];
[[vk::binding(30, 0)]] StructuredBuffer<RtInstance> bmRtInstances[64];
[[vk::binding(31, 0)]] StructuredBuffer<TransparentDraw> bmTransparentDraws[64];
[[vk::binding(32, 0)]] StructuredBuffer<SkinJob> bmSkinJobs[64];
[[vk::binding(35, 0)]] StructuredBuffer<CameraInfo> bmCameras[64];
[[vk::binding(36, 0)]] StructuredBuffer<GPUScenePointers> bmScenePointers[64];
[[vk::binding(37, 0)]] StructuredBuffer<LightsRegion> bmLightsRegions[64];
[[vk::binding(38, 0)]] StructuredBuffer<CsmCullMeshesPush> bmCsmCullMeshes[64];
[[vk::binding(39, 0)]] StructuredBuffer<CsmCullMeshletsPush> bmCsmCullMeshlets[64];
[[vk::binding(40, 0)]] StructuredBuffer<CsmDrawPush> bmCsmDraws[64];
[[vk::binding(41, 0)]] StructuredBuffer<ImGuiVertex> bmImguiVerts[64];
[[vk::binding(42, 0)]] StructuredBuffer<float> bmArtistParams[64];
[[vk::binding(43, 0)]] StructuredBuffer<FogVolume> bmFogVolumes[64];
[[vk::binding(44, 0)]] StructuredBuffer<VolumetricData> bmVolumetricDatas[64];

GPUMesh bmLoadMesh(BMRef r, uint i)
{
    return bmMeshes[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

GPUMaterial bmLoadMaterial(BMRef r, uint i)
{
    return bmMaterials[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

Transform3x4 bmLoadTransform(BMRef r, uint i)
{
    return bmTransforms[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

uint bmLoadUint(BMRef r, uint i)
{
    return bmUints[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

uint bmShaderInstanceFor(GlobalData g, uint materialIndex, uint entityIndex)
{
    uint id = 0u;
    if (!bmIsNull(g.scene.material_shader))
    {
        id = bmLoadUint(g.scene.material_shader, bmMaterialRow(g.scene, materialIndex));
    }
    if (!bmIsNull(g.scene.instance_flags))
    {
        const uint e = (bmLoadUint(g.scene.instance_flags, entityIndex) >> 16u) & 0xFFFFu;
        if (e != 0u)
        {
            id = e == 0xFFFFu ? 0u : e;
        }
    }
    return id;
}

float4 bmLoadFloat4(BMRef r, uint i)
{
    return bmFloat4s[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

void bmStoreFloat4(BMRef r, uint i, float4 v)
{
    bmFloat4s[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i] = v;
}

float3 bmLoadFloat3(BMRef r, uint i)
{
    return bmFloat3s[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

float bmLoadFloat(BMRef r, uint i)
{
    return bmFloats[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

float bmLoadArtistParam(uint slot, uint i)
{
    return bmArtistParams[NonUniformResourceIndex(slot)][i];
}

FogVolume bmLoadFogVolume(BMRef r, uint i)
{
    return bmFogVolumes[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

VolumetricData bmLoadVolumetricData(BMRef r)
{
    return bmVolumetricDatas[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem];
}

int bmLoadArtistParamInt(uint slot, uint i)
{
    return asint(bmArtistParams[NonUniformResourceIndex(slot)][i]);
}

uint bmLoadArtistParamUint(uint slot, uint i)
{
    return asuint(bmArtistParams[NonUniformResourceIndex(slot)][i]);
}

bool bmIsNull(BMRef r)
{
    return r.slot == 0xFFFFFFFFu;
}

void bmReadbackAddMeshesFrustum(BMRef r, uint v)
{
    InterlockedAdd(bmReadbacks[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].meshes_culled_frustum, v);
}

void bmReadbackAddMeshesOcclusion(BMRef r, uint v)
{
    InterlockedAdd(bmReadbacks[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].meshes_culled_occlusion, v);
}

void bmReadbackAddMeshletsFrustum(BMRef r, uint v)
{
    InterlockedAdd(bmReadbacks[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].meshlets_culled_frustum, v);
}

void bmReadbackAddMeshletsOcclusion(BMRef r, uint v)
{
    InterlockedAdd(bmReadbacks[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].meshlets_culled_occlusion, v);
}

void bmReadbackAddTrianglesOcclusion(BMRef r, uint v)
{
    InterlockedAdd(bmReadbacks[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].triangles_culled_occlusion, v);
}

Meshlet bmLoadMeshlet(BMRef r, uint i)
{
    return bmMeshlets[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

BoundingSphere bmLoadSphere(BMRef r, uint i)
{
    return bmSpheres[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

Aabb bmLoadAabb(BMRef r, uint i)
{
    return bmAabbs[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

float2 bmLoadFloat2(BMRef r, uint i)
{
    return bmFloat2s[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

uint4 bmLoadUint4(BMRef r, uint i)
{
    return bmUint4s[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

uint2 bmLoadUint2(BMRef r, uint i)
{
    return bmUint2s[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

void bmStoreUint2(BMRef r, uint i, uint2 v)
{
    bmUint2s[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i] = v;
}

void bmStoreUint(BMRef r, uint i, uint v)
{
    bmUints[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i] = v;
}

uint bmAtomicAddUint(BMRef r, uint i, uint v)
{
    uint orig = 0;
    InterlockedAdd(bmUints[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i], v, orig);
    return orig;
}

uint bmAtomicOrUint(BMRef r, uint i, uint v)
{
    uint orig = 0;
    InterlockedOr(bmUints[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i], v, orig);
    return orig;
}

uint bmAtomicExchangeUint(BMRef r, uint i, uint v)
{
    uint orig = 0;
    InterlockedExchange(bmUints[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i], v, orig);
    return orig;
}

void bmStoreFloat(BMRef r, uint i, float v)
{
    bmFloats[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i] = v;
}

void bmStoreFloat3(BMRef r, uint i, float3 v)
{
    bmFloat3s[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i] = v;
}

MeshInstance bmLoadMeshInstance(BMRef r, uint i)
{
    return bmMeshInstances[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

MeshletInstance bmLoadMeshletInstance(BMRef r, uint i)
{
    return bmMeshletInstances[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

void bmStoreMeshletInstance(BMRef r, uint i, MeshletInstance v)
{
    bmMeshletInstances[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i] = v;
}

MeshInstancesHead bmLoadMeshInstancesHead(BMRef r)
{
    return bmMeshInstancesHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem];
}

WorkExpansionHead bmLoadWorkHead(BMRef r)
{
    return bmWorkHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem];
}

uint bmWorkAddThreadCount(BMRef r, uint v)
{
    uint orig = 0;
    InterlockedAdd(bmWorkHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].thread_count, v, orig);
    return orig;
}

uint bmWorkAddArgCount(BMRef r, uint v)
{
    uint orig = 0;
    InterlockedAdd(bmWorkHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].arg_count, v, orig);
    return orig;
}

void bmWorkMaxDispatchX(BMRef r, uint v)
{
    uint orig = 0;
    InterlockedMax(bmWorkHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].dispatchX, v, orig);
}

MeshletInstancesHead bmLoadMeshletHead(BMRef r)
{
    return bmMeshletHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem];
}

uint bmMeshletHeadAddCount(BMRef r, uint v)
{
    uint orig = 0;
    InterlockedAdd(bmMeshletHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].count, v, orig);
    return orig;
}

void bmMeshletHeadOrOverflow(BMRef r, uint v)
{
    uint orig = 0;
    InterlockedOr(bmMeshletHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].overflow, v, orig);
}

uint bmMeshletHeadAddListCount(BMRef r, uint list, uint v)
{
    uint orig = 0;
    InterlockedAdd(bmMeshletHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].list_count[list], v, orig);
    return orig;
}

void bmMeshletHeadSetListCount(BMRef r, uint list, uint v)
{
    bmMeshletHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].list_count[list] = v;
}

void bmMeshletHeadSetCount(BMRef r, uint v)
{
    bmMeshletHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].count = v;
}

void bmMeshletHeadSetPassBegin(BMRef r, uint list, uint v)
{
    bmMeshletHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].pass_begin[list] = v;
}

void bmStoreDrawCommand(BMRef r, uint i, VisbufferDrawCommand v)
{
    bmDrawCommands[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i] = v;
}

CsmData bmLoadCsmData(BMRef r)
{
    return bmCsmDatas[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem];
}

float4x4 bmLoadCsmViewProj(BMRef r, uint i)
{
    return bmCsmDatas[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem].cascades[i].view_proj;
}

AutoExposureState bmLoadExposureState(BMRef r)
{
    return bmExposureStates[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem];
}

void bmStoreExposureState(BMRef r, AutoExposureState v)
{
    bmExposureStates[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem] = v;
}

PgiData bmLoadPgiData(BMRef r)
{
    return bmPgiDatas[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem];
}

PgiProbeState bmLoadProbeState(BMRef r, uint i)
{
    return bmProbes[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

GpuLight bmLoadLight(BMRef r, uint i)
{
    return bmLights[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

RtInstance bmLoadRtInstance(BMRef r, uint i)
{
    return bmRtInstances[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

TransparentDraw bmLoadTransparentDraw(BMRef r, uint i)
{
    return bmTransparentDraws[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

SkinJob bmLoadSkinJob(BMRef r, uint i)
{
    return bmSkinJobs[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

CameraInfo bmLoadCamera(BMRef r, uint i)
{
    return bmCameras[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

GPUScenePointers bmLoadScenePointersElem(BMRef r, uint i)
{
    return bmScenePointers[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

LightsRegion bmLoadLightsRegionElem(BMRef r, uint i)
{
    return bmLightsRegions[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

CsmCullMeshesPush bmLoadCsmCullMeshesElem(BMRef r, uint i)
{
    return bmCsmCullMeshes[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

CsmCullMeshletsPush bmLoadCsmCullMeshletsElem(BMRef r, uint i)
{
    return bmCsmCullMeshlets[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

CsmDrawPush bmLoadCsmDrawElem(BMRef r, uint i)
{
    return bmCsmDraws[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

MeshInstancesHead bmLoadMeshInstancesHeadElem(BMRef r, uint i)
{
    return bmMeshInstancesHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

WorkExpansionHead bmLoadWorkHeadElem(BMRef r, uint i)
{
    return bmWorkHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

MeshletInstancesHead bmLoadMeshletHeadElem(BMRef r, uint i)
{
    return bmMeshletHeads[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

VisbufferDrawCommand bmLoadDrawCommand(BMRef r, uint i)
{
    return bmDrawCommands[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

Readback bmLoadReadback(BMRef r, uint i)
{
    return bmReadbacks[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

AutoExposureState bmLoadExposureStateElem(BMRef r, uint i)
{
    return bmExposureStates[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

PgiData bmLoadPgiDataElem(BMRef r, uint i)
{
    return bmPgiDatas[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

CsmData bmLoadCsmDataElem(BMRef r, uint i)
{
    return bmCsmDatas[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

void bmStoreMeshInstance(BMRef r, uint i, MeshInstance v)
{
    bmMeshInstances[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i] = v;
}

void bmStoreProbeState(BMRef r, uint i, PgiProbeState v)
{
    bmProbes[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i] = v;
}

ImGuiVertex bmLoadImguiVertex(BMRef r, uint i)
{
    return bmImguiVerts[NonUniformResourceIndex(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}
