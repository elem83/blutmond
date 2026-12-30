#include "../src/shared/layout_check.inl"
#include "../src/shared/cull.inl"
#include "../src/shared/pgi.inl"
#include "../src/shared/csm.inl"
#include "common/buffer_heap.slang"

[[vk::binding(0, 1)]] StructuredBuffer<LayoutCheck> probes;
[[vk::binding(1, 1)]] StructuredBuffer<GlobalData> globalsBuf;
[[vk::binding(2, 1)]] StructuredBuffer<CameraInfo> camerasBuf;
[[vk::binding(3, 1)]] StructuredBuffer<GPUMesh> meshesBuf;
[[vk::binding(4, 1)]] StructuredBuffer<GPUMaterial> materialsBuf;
[[vk::binding(5, 1)]] StructuredBuffer<Meshlet> meshletsBuf;
[[vk::binding(6, 1)]] StructuredBuffer<BoundingSphere> spheresBuf;
[[vk::binding(7, 1)]] StructuredBuffer<Aabb> aabbsBuf;
[[vk::binding(8, 1)]] StructuredBuffer<MeshInstance> meshInstancesBuf;
[[vk::binding(9, 1)]] StructuredBuffer<MeshletInstance> meshletInstancesBuf;
[[vk::binding(10, 1)]] StructuredBuffer<MeshInstancesHead> meshInstancesHeadBuf;
[[vk::binding(11, 1)]] StructuredBuffer<WorkExpansionHead> workHeadBuf;
[[vk::binding(12, 1)]] StructuredBuffer<MeshletInstancesHead> meshletHeadBuf;
[[vk::binding(13, 1)]] StructuredBuffer<VisbufferDrawCommand> commandsBuf;
[[vk::binding(14, 1)]] StructuredBuffer<Readback> readbackBuf;
[[vk::binding(15, 1)]] StructuredBuffer<GPUScenePointers> scenePtrsBuf;
[[vk::binding(16, 1)]] StructuredBuffer<AutoExposureState> exposureBuf;
[[vk::binding(17, 1)]] StructuredBuffer<PgiData> pgiBuf;
[[vk::binding(18, 1)]] StructuredBuffer<PgiProbeState> pgiProbeBuf;
[[vk::binding(19, 1)]] StructuredBuffer<GpuLight> lightsBuf;
[[vk::binding(20, 1)]] StructuredBuffer<LightsRegion> lightsRegionBuf;
[[vk::binding(21, 1)]] StructuredBuffer<RtInstance> rtInstancesBuf;
[[vk::binding(22, 1)]] StructuredBuffer<CsmData> csmBuf;
[[vk::binding(23, 1)]] StructuredBuffer<CsmCullMeshesPush> csmCullMeshesBuf;
[[vk::binding(24, 1)]] StructuredBuffer<CsmCullMeshletsPush> csmCullMeshletsBuf;
[[vk::binding(25, 1)]] StructuredBuffer<CsmDrawPush> csmDrawBuf;
[[vk::binding(26, 1)]] StructuredBuffer<CsmCascade> csmCascadeBuf;

// All other probes hang off one pointer (the push constant range is only 128 bytes).
struct ProbePtrs {
    BM_REF(GlobalData) globals;
    BM_REF(CameraInfo) cameras;
    BM_REF(GPUMesh) meshes;
    BM_REF(GPUMaterial) materials;
    BM_REF(Meshlet) meshlets;
    BM_REF(BoundingSphere) spheres;
    BM_REF(Aabb) aabbs;
    BM_REF(MeshInstance) meshInstances;
    BM_REF(MeshletInstance) meshletInstances;
    BM_REF(MeshInstancesHead) meshInstancesHeads;
    BM_REF(WorkExpansionHead) workHeads;
    BM_REF(MeshletInstancesHead) meshletHeads;
    BM_REF(VisbufferDrawCommand) commands;
    BM_REF(Readback) readback;
    BM_REF(GPUScenePointers) scenePtrs;
    BM_REF(AutoExposureState) exposureStates;
    BM_REF(PgiData) pgis;
    BM_REF(PgiProbeState) pgiProbes;
    BM_REF(GpuLight) lights;
    BM_REF(LightsRegion) lightRegions;
    BM_REF(RtInstance) rtInstances;
    BM_REF(CsmData) csm;
    BM_REF(CsmCullMeshesPush) csmCullMeshes;
    BM_REF(CsmCullMeshletsPush) csmCullMeshlets;
    BM_REF(CsmDrawPush) csmDraw;
};

[[vk::binding(33, 0)]] StructuredBuffer<LayoutCheck> bmLayoutChecks[64];
[[vk::binding(34, 0)]] StructuredBuffer<ProbePtrs> bmProbePtrs[64];

LayoutCheck bmLoadLayoutCheck(BMRef r, uint i)
{
    return bmLayoutChecks[(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

ProbePtrs bmLoadProbePtrs(BMRef r, uint i)
{
    return bmProbePtrs[(r.slot == 0xFFFFFFFFu ? 0u : r.slot)][r.elem + i];
}

struct Push {
    BM_REF(LayoutCheck) probe;
    BM_REF(ProbePtrs) ptrs;
};
[[vk::push_constant]] Push pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain(uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    // Touch every member through the pointer so none can be dropped.
    LayoutCheck v = bmLoadLayoutCheck(pc.probe, 0u);
    v.c += probes[tid.x].c;
    v.a += probes[tid.x].a + probes[tid.x].b;
    v.xf.row[0] += probes[tid.x].xf.row[1];
    float3 p = transformPoint(v.xf, v.a + v.b) + transformDirection(v.xf, v.a);
    float acc = p.x + p.y + p.z + float(v.c);

    ProbePtrs q = bmLoadProbePtrs(pc.ptrs, 0u);
    // pointer path
    acc += float(bmLoadGlobalsElem(q.globals, i).frame_index + bmLoadGlobalsElem(q.globals, i).debug_view + bmLoadGlobalsElem(q.globals, i).render_size.x + bmLoadGlobalsElem(q.globals, i).hiz.slot + bmLoadGlobalsElem(q.globals, i).hiz.mip_count + bmLoadGlobalsElem(q.globals, i).hiz.size.y) +
           bmLoadGlobalsElem(q.globals, i).sun_direction.x + bmLoadGlobalsElem(q.globals, i).sun_color.y + bmLoadGlobalsElem(q.globals, i).sun_azimuth + bmLoadGlobalsElem(q.globals, i).sun_elevation + bmLoadGlobalsElem(q.globals, i).exposure + bmLoadGlobalsElem(q.globals, i).ambient + bmLoadGlobalsElem(q.globals, i).camera_prev.near_plane +
           bmLoadGlobalsElem(q.globals, i).camera.view[1][2] + bmLoadGlobalsElem(q.globals, i).camera.frustum_planes[3].w;
    acc += bmLoadCamera(q.cameras, i).view_proj[2][3] + bmLoadCamera(q.cameras, i).inv_proj[3][1] + bmLoadCamera(q.cameras, i).position.z + bmLoadCamera(q.cameras, i).frustum_planes[4].x;
    acc += bmLoadMesh(q.meshes, i).lod_error + bmLoadMesh(q.meshes, i).aabb.max.z + bmLoadMesh(q.meshes, i).bounding_sphere.radius + float(bmLoadMesh(q.meshes, i).meshlet_count);
    acc += bmLoadMaterial(q.materials, i).emissive.z + bmLoadMaterial(q.materials, i).base_color.w + bmLoadMaterial(q.materials, i).alpha_cutoff + float(bmLoadMaterial(q.materials, i).sampler_index) + bmLoadMaterial(q.materials, i).normal_scale;
    acc += float(bmLoadMeshlet(q.meshlets, i).micro_indices_offset) + bmLoadSphere(q.spheres, i).center.y + bmLoadAabb(q.aabbs, i).min.x;
    acc += float(bmLoadMeshInstance(q.meshInstances, i).flags + uint(bmLoadMeshInstance(q.meshInstances, i).radius_scale) + bmLoadMeshletInstance(q.meshletInstances, i).mesh_instance_index + bmLoadMeshInstancesHeadElem(q.meshInstancesHeads, i).count);
    acc += float(bmLoadWorkHeadElem(q.workHeads, i).dispatchZ + bmLoadMeshletHeadElem(q.meshletHeads, i).list_count[1] + bmLoadDrawCommand(q.commands, i).z + bmLoadReadback(q.readback, i).reserved[2] + bmLoadReadback(q.readback, i).triangles_culled_occlusion);
    acc += float(!bmIsNull(bmLoadScenePointersElem(q.scenePtrs, i).meshes)) + float(!bmIsNull(bmLoadScenePointersElem(q.scenePtrs, i).entity_prev_transforms)) + float(!bmIsNull(bmLoadScenePointersElem(q.scenePtrs, i).instance_flags)) + float(!bmIsNull(bmLoadScenePointersElem(q.scenePtrs, i).joint_matrices)) + float(!bmIsNull(bmLoadScenePointersElem(q.scenePtrs, i).entity_skins)) + float(!bmIsNull(bmLoadMesh(q.meshes, i).joints)) + float(!bmIsNull(bmLoadMesh(q.meshes, i).weights)) + float(!bmIsNull(bmLoadScenePointersElem(q.scenePtrs, i).entity_bounds)) + float(!bmIsNull(bmLoadScenePointersElem(q.scenePtrs, i).entity_skin_offsets)) + float(!bmIsNull(bmLoadScenePointersElem(q.scenePtrs, i).morph_weights)) + float(bmLoadScenePointersElem(q.scenePtrs, i).morph_stride + bmLoadScenePointersElem(q.scenePtrs, i).joint_stride) + float(!bmIsNull(bmLoadMesh(q.meshes, i).morph_positions)) + float(!bmIsNull(bmLoadMesh(q.meshes, i).morph_normals)) + float(bmLoadMesh(q.meshes, i).morph_count) + bmLoadExposureStateElem(q.exposureStates, i).exposure + bmLoadExposureStateElem(q.exposureStates, i).avg_luminance + float(!bmIsNull(bmLoadGlobalsElem(q.globals, i).exposure_state)) + float(bmLoadGlobalsElem(q.globals, i).shading_flags) + bmLoadGlobalsElem(q.globals, i).shadow_bias + float(bmLoadGlobalsElem(q.globals, i).enable_shadows + bmLoadGlobalsElem(q.globals, i).shadow_rays) + float(!bmIsNull(bmLoadGlobalsElem(q.globals, i).pgi)) + bmLoadGlobalsElem(q.globals, i).view_proj_unjittered[1][2] + bmLoadGlobalsElem(q.globals, i).prev_view_proj_unjittered[3][1] + bmLoadGlobalsElem(q.globals, i).taa_jitter.y + bmLoadGlobalsElem(q.globals, i).taa_jitter_prev.x + float(bmLoadGlobalsElem(q.globals, i).taa_enabled + bmLoadGlobalsElem(q.globals, i).taa_debug + bmLoadGlobalsElem(q.globals, i).taa_pad) + bmLoadGlobalsElem(q.globals, i).taa_sharpen + bmLoadGlobalsElem(q.globals, i).sun_tan_radius + float(bmLoadGlobalsElem(q.globals, i).shadow_filter_iterations + bmLoadGlobalsElem(q.globals, i).shadow_flags) + bmLoadGlobalsElem(q.globals, i).shadow_max_t;
    acc += float(bmLoadPgiDataElem(q.pgis, i).grid_dim.z + bmLoadPgiDataElem(q.pgis, i).cascade_count + bmLoadPgiDataElem(q.pgis, i).trace_res + bmLoadPgiDataElem(q.pgis, i).rays + bmLoadPgiDataElem(q.pgis, i).update_period + bmLoadPgiDataElem(q.pgis, i).warm_updates + bmLoadPgiDataElem(q.pgis, i).tiles_x + bmLoadPgiDataElem(q.pgis, i).tiles_y + bmLoadPgiDataElem(q.pgis, i).probes_per_cascade + bmLoadPgiDataElem(q.pgis, i).irr_slot + bmLoadPgiDataElem(q.pgis, i).vis_slot + bmLoadPgiDataElem(q.pgis, i).sampler_slot + bmLoadPgiDataElem(q.pgis, i).irr_storage + bmLoadPgiDataElem(q.pgis, i).vis_storage + bmLoadPgiDataElem(q.pgis, i).flags + bmLoadPgiDataElem(q.pgis, i).gi_half_slot + bmLoadPgiDataElem(q.pgis, i).gi_half_storage);
    acc += bmLoadPgiDataElem(q.pgis, i).hysteresis + bmLoadPgiDataElem(q.pgis, i).vis_hysteresis + bmLoadPgiDataElem(q.pgis, i).normal_bias + bmLoadPgiDataElem(q.pgis, i).view_bias + bmLoadPgiDataElem(q.pgis, i).max_radiance + bmLoadPgiDataElem(q.pgis, i).ambient_fill + bmLoadPgiDataElem(q.pgis, i).reserved + bmLoadPgiDataElem(q.pgis, i).reloc_max + bmLoadPgiDataElem(q.pgis, i).reloc_min_front + bmLoadPgiDataElem(q.pgis, i).off_above + bmLoadPgiDataElem(q.pgis, i).on_below + bmLoadPgiDataElem(q.pgis, i).cascades[3].max_dist + bmLoadPgiDataElem(q.pgis, i).cascades[5].inv_spacing + bmLoadPgiDataElem(q.pgis, i).cascades[2].spacing + float(bmLoadPgiDataElem(q.pgis, i).cascades[1].base.y + bmLoadPgiDataElem(q.pgis, i).cascades[4].base.z);
    acc += float(!bmIsNull(bmLoadPgiDataElem(q.pgis, i).probes)) + float(!bmIsNull(bmLoadPgiDataElem(q.pgis, i).trace)) + float(bmLoadProbeState(q.pgiProbes, i).lattice.y + bmLoadProbeState(q.pgiProbes, i).info) + bmLoadProbeState(q.pgiProbes, i).offset.z + bmLoadProbeState(q.pgiProbes, i).bad;
    acc += float(!bmIsNull(bmLoadGlobalsElem(q.globals, i).lights)) + float(!bmIsNull(bmLoadGlobalsElem(q.globals, i).lights_mask)) + bmLoadGlobalsElem(q.globals, i).light_count + bmLoadGlobalsElem(q.globals, i).lights_pad[0];
    acc += float(bmLoadLight(bmLoadGlobalsElem(q.globals, i).lights, i).intensity) + bmLoadLight(q.lights, i).outer_cos + bmLoadLight(q.lights, i).flags + float(bmLoadLight(q.lights, i).flags) + bmLoadLight(q.lights, i).radius + bmLoadLight(q.lights, i).direction.x + bmLoadLight(q.lights, i).inner_cos + bmLoadLight(q.lights, i).color.y;
    acc += bmLoadLightsRegionElem(q.lightRegions, i).lights[0].position.x + float(bmLoadLightsRegionElem(q.lightRegions, i).mask[0]) + bmLoadLightsRegionElem(q.lightRegions, i).lights[63].direction.z;
    acc += float(bmLoadRtInstance(q.rtInstances, i).mesh_index + bmLoadRtInstance(q.rtInstances, i).entity_index + bmLoadRtInstance(q.rtInstances, i).material_index + bmLoadRtInstance(q.rtInstances, i).reserved);
    acc += float(bmLoadCsmDataElem(q.csm, i).cascade_count + bmLoadCsmDataElem(q.csm, i).sampler_slot + bmLoadCsmDataElem(q.csm, i).flags + bmLoadCsmDataElem(q.csm, i).size + bmLoadCsmDataElem(q.csm, i).depth_slots[2]) + bmLoadCsmDataElem(q.csm, i).splits.z + bmLoadCsmDataElem(q.csm, i).cascades[3].texel_world + bmLoadCsmDataElem(q.csm, i).cascades[1].split_far + bmLoadCsmDataElem(q.csm, i).cascades[2].view_proj[1][2] + bmLoadCsmDataElem(q.csm, i).cascades[0].planes[4].w;
    acc += float(bmLoadCsmCullMeshesElem(q.csmCullMeshes, i).cascade + bmLoadCsmCullMeshesElem(q.csmCullMeshes, i).settings + bmLoadCsmCullMeshesElem(q.csmCullMeshes, i).args_capacity) + float(!bmIsNull(bmLoadCsmCullMeshesElem(q.csmCullMeshes, i).csm));
    acc += float(bmLoadCsmCullMeshletsElem(q.csmCullMeshlets, i).cascade + bmLoadCsmCullMeshletsElem(q.csmCullMeshlets, i).settings + bmLoadCsmCullMeshletsElem(q.csmCullMeshlets, i).capacity + bmLoadCsmCullMeshletsElem(q.csmCullMeshlets, i).args_capacity) + float(!bmIsNull(bmLoadCsmCullMeshletsElem(q.csmCullMeshlets, i).instance_materials));
    acc += float(bmLoadCsmDrawElem(q.csmDraw, i).list + bmLoadCsmDrawElem(q.csmDraw, i).cascade + bmLoadCsmDrawElem(q.csmDraw, i).pass) + float(!bmIsNull(bmLoadCsmDrawElem(q.csmDraw, i).csm));
    { PgiProbeState ps = bmLoadProbeState(q.pgiProbes, i); ps.info = uint(acc); bmStoreProbeState(q.pgiProbes, i, ps); }
    bmStoreUint(bmLoadMeshletHeadElem(q.meshletHeads, i).lists[1], 0u, uint(acc));
    bmStoreUint2(bmLoadWorkHeadElem(q.workHeads, i).args, 0u, uint2(1, 2));
    bmStoreMeshInstance(bmLoadMeshInstancesHeadElem(q.meshInstancesHeads, i).instances, 0u, (MeshInstance)0);
    bmStoreMeshletInstance(bmLoadMeshletHeadElem(q.meshletHeads, i).instances, 0u, (MeshletInstance)0);
    if (!bmIsNull(bmLoadGlobalsElem(q.globals, i).readback)) {
        bmReadbacks[bmLoadGlobalsElem(q.globals, i).readback.slot][bmLoadGlobalsElem(q.globals, i).readback.elem] = (Readback)0;
    }

    // buffer path
    acc += float(globalsBuf[i].frame_index + globalsBuf[i].debug_view + globalsBuf[i].render_size.x + globalsBuf[i].hiz.slot + globalsBuf[i].hiz.mip_count + globalsBuf[i].hiz.size.y) +
           globalsBuf[i].sun_direction.x + globalsBuf[i].sun_color.y + globalsBuf[i].sun_azimuth + globalsBuf[i].sun_elevation + globalsBuf[i].exposure + globalsBuf[i].ambient + globalsBuf[i].camera_prev.near_plane +
           globalsBuf[i].camera.view[1][2] + globalsBuf[i].camera.frustum_planes[3].w;
    acc += camerasBuf[i].view_proj[2][3] + camerasBuf[i].inv_proj[3][1] + camerasBuf[i].position.z + camerasBuf[i].frustum_planes[4].x;
    acc += meshesBuf[i].lod_error + meshesBuf[i].aabb.max.z + meshesBuf[i].bounding_sphere.radius + float(meshesBuf[i].meshlet_count);
    acc += materialsBuf[i].emissive.z + materialsBuf[i].base_color.w + materialsBuf[i].alpha_cutoff + float(materialsBuf[i].sampler_index) + materialsBuf[i].normal_scale;
    acc += materialsBuf[i].transmission + materialsBuf[i].ior + materialsBuf[i].specular_factor + materialsBuf[i].specular_color.y;
    acc += materialsBuf[i].clearcoat + materialsBuf[i].clearcoat_roughness + materialsBuf[i].volume_thickness + materialsBuf[i].attenuation_distance + materialsBuf[i].attenuation_color.z;
    acc += float(materialsBuf[i].blend_mode + materialsBuf[i].material_class + materialsBuf[i].flags2 + materialsBuf[i].transmission_tex + materialsBuf[i].thickness_tex);
    acc += float(materialsBuf[i].clearcoat_tex + materialsBuf[i].clearcoat_roughness_tex + materialsBuf[i].clearcoat_normal_tex);
    acc += materialsBuf[i].clearcoat_normal_scale + float(materialsBuf[i].specular_tex + materialsBuf[i].specular_color_tex + materialsBuf[i].pad_);
    acc += float(meshletsBuf[i].micro_indices_offset) + spheresBuf[i].center.y + aabbsBuf[i].min.x;
    acc += float(meshInstancesBuf[i].flags + uint(meshInstancesBuf[i].radius_scale) + meshletInstancesBuf[i].mesh_instance_index + meshInstancesHeadBuf[i].count);
    acc += float(workHeadBuf[i].dispatchZ + meshletHeadBuf[i].list_count[1] + commandsBuf[i].z + readbackBuf[i].reserved[2] + readbackBuf[i].triangles_culled_occlusion);
    acc += float(rtInstancesBuf[i].mesh_index + rtInstancesBuf[i].entity_index + rtInstancesBuf[i].material_index + rtInstancesBuf[i].reserved);
    acc += float(csmBuf[i].cascade_count + csmBuf[i].sampler_slot + csmBuf[i].flags + csmBuf[i].size + csmBuf[i].depth_slots[2]) + csmBuf[i].splits.z + csmBuf[i].cascades[3].texel_world + csmBuf[i].cascades[1].split_far + csmBuf[i].cascades[2].view_proj[1][2] + csmBuf[i].cascades[0].planes[4].w + csmCascadeBuf[i].inv_view_proj[3][0] + csmCascadeBuf[i].split_far;
    acc += float(csmCullMeshesBuf[i].cascade + csmCullMeshesBuf[i].settings + csmCullMeshesBuf[i].args_capacity) + float(!bmIsNull(csmCullMeshesBuf[i].csm));
    acc += float(csmCullMeshletsBuf[i].cascade + csmCullMeshletsBuf[i].settings + csmCullMeshletsBuf[i].capacity + csmCullMeshletsBuf[i].args_capacity) + float(!bmIsNull(csmCullMeshletsBuf[i].instance_materials));
    acc += float(csmDrawBuf[i].list + csmDrawBuf[i].cascade + csmDrawBuf[i].pass) + float(!bmIsNull(csmDrawBuf[i].csm));
    acc += float(!bmIsNull(scenePtrsBuf[i].meshes)) + float(!bmIsNull(scenePtrsBuf[i].entity_prev_transforms)) + float(!bmIsNull(scenePtrsBuf[i].instance_flags)) + exposureBuf[i].exposure + exposureBuf[i].avg_luminance + float(!bmIsNull(globalsBuf[i].exposure_state)) + float(globalsBuf[i].shading_flags) + globalsBuf[i].shadow_bias + float(globalsBuf[i].enable_shadows + globalsBuf[i].shadow_rays) + float(!bmIsNull(globalsBuf[i].pgi)) + globalsBuf[i].view_proj_unjittered[1][2] + globalsBuf[i].prev_view_proj_unjittered[3][1] + globalsBuf[i].taa_jitter.y + globalsBuf[i].taa_jitter_prev.x + float(globalsBuf[i].taa_enabled + globalsBuf[i].taa_debug + globalsBuf[i].taa_pad) + globalsBuf[i].taa_sharpen + globalsBuf[i].sun_tan_radius + float(globalsBuf[i].shadow_filter_iterations + globalsBuf[i].shadow_flags) + globalsBuf[i].shadow_max_t;
    acc += float(pgiBuf[i].grid_dim.z + pgiBuf[i].cascade_count + pgiBuf[i].trace_res + pgiBuf[i].rays + pgiBuf[i].update_period + pgiBuf[i].warm_updates + pgiBuf[i].tiles_x + pgiBuf[i].tiles_y + pgiBuf[i].probes_per_cascade + pgiBuf[i].irr_slot + pgiBuf[i].vis_slot + pgiBuf[i].sampler_slot + pgiBuf[i].irr_storage + pgiBuf[i].vis_storage + pgiBuf[i].flags + pgiBuf[i].gi_half_slot + pgiBuf[i].gi_half_storage);
    acc += pgiBuf[i].hysteresis + pgiBuf[i].vis_hysteresis + pgiBuf[i].normal_bias + pgiBuf[i].view_bias + pgiBuf[i].max_radiance + pgiBuf[i].ambient_fill + pgiBuf[i].reserved + pgiBuf[i].reloc_max + pgiBuf[i].reloc_min_front + pgiBuf[i].off_above + pgiBuf[i].on_below + pgiBuf[i].cascades[3].max_dist + pgiBuf[i].cascades[5].inv_spacing + pgiBuf[i].cascades[2].spacing + float(pgiBuf[i].cascades[1].base.y + pgiBuf[i].cascades[4].base.z);
    acc += float(!bmIsNull(pgiBuf[i].probes)) + float(!bmIsNull(pgiBuf[i].trace)) + float(pgiProbeBuf[i].lattice.y + pgiProbeBuf[i].info) + pgiProbeBuf[i].offset.z + pgiProbeBuf[i].bad;
    acc += float(!bmIsNull(globalsBuf[i].lights)) + float(!bmIsNull(globalsBuf[i].lights_mask)) + globalsBuf[i].light_count + globalsBuf[i].lights_pad[0];
    acc += bmLoadLight(globalsBuf[i].lights, 0u).intensity + lightsBuf[i].outer_cos + float(lightsBuf[i].flags) + lightsBuf[i].radius + lightsBuf[i].direction.x + lightsBuf[i].inner_cos + lightsBuf[i].color.y;
    acc += lightsRegionBuf[i].lights[0].position.x + float(lightsRegionBuf[i].mask[0]) + lightsRegionBuf[i].lights[63].direction.z;
    bmStoreFloat(v.ptr, 0u, acc);
}
