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
    BM_PTR(CameraInfo) cameras;
    BM_PTR(GPUMesh) meshes;
    BM_PTR(GPUMaterial) materials;
    BM_PTR(Meshlet) meshlets;
    BM_PTR(BoundingSphere) spheres;
    BM_PTR(Aabb) aabbs;
    BM_PTR(MeshInstance) meshInstances;
    BM_PTR(MeshletInstance) meshletInstances;
    BM_PTR(MeshInstancesHead) meshInstancesHeads;
    BM_PTR(WorkExpansionHead) workHeads;
    BM_PTR(MeshletInstancesHead) meshletHeads;
    BM_PTR(VisbufferDrawCommand) commands;
    BM_PTR(Readback) readback;
    BM_PTR(GPUScenePointers) scenePtrs;
    BM_PTR(AutoExposureState) exposureStates;
    BM_PTR(PgiData) pgis;
    BM_PTR(PgiProbeState) pgiProbes;
    BM_PTR(GpuLight) lights;
    BM_PTR(LightsRegion) lightRegions;
    BM_PTR(RtInstance) rtInstances;
    BM_PTR(CsmData) csm;
    BM_PTR(CsmCullMeshesPush) csmCullMeshes;
    BM_PTR(CsmCullMeshletsPush) csmCullMeshlets;
    BM_PTR(CsmDrawPush) csmDraw;
};

struct Push {
    BM_PTR(LayoutCheck) probe;
    BM_PTR(ProbePtrs) ptrs;
};
[[vk::push_constant]] Push pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void csMain(uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    // Touch every member through the pointer so none can be dropped.
    LayoutCheck v = *pc.probe;
    v.c += probes[tid.x].c;
    v.a += probes[tid.x].a + probes[tid.x].b;
    v.xf.row[0] += probes[tid.x].xf.row[1];
    float3 p = transformPoint(v.xf, v.a + v.b) + transformDirection(v.xf, v.a);
    float acc = p.x + p.y + p.z + float(v.c);

    ProbePtrs q = *pc.ptrs;
    // pointer path
    acc += float(bmLoadGlobalsElem(q.globals, i).frame_index + bmLoadGlobalsElem(q.globals, i).debug_view + bmLoadGlobalsElem(q.globals, i).render_size.x + bmLoadGlobalsElem(q.globals, i).hiz.slot + bmLoadGlobalsElem(q.globals, i).hiz.mip_count + bmLoadGlobalsElem(q.globals, i).hiz.size.y) +
           bmLoadGlobalsElem(q.globals, i).sun_direction.x + bmLoadGlobalsElem(q.globals, i).sun_color.y + bmLoadGlobalsElem(q.globals, i).sun_azimuth + bmLoadGlobalsElem(q.globals, i).sun_elevation + bmLoadGlobalsElem(q.globals, i).exposure + bmLoadGlobalsElem(q.globals, i).ambient + bmLoadGlobalsElem(q.globals, i).camera_prev.near_plane +
           bmLoadGlobalsElem(q.globals, i).camera.view[1][2] + bmLoadGlobalsElem(q.globals, i).camera.frustum_planes[3].w;
    acc += q.cameras[i].view_proj[2][3] + q.cameras[i].inv_proj[3][1] + q.cameras[i].position.z + q.cameras[i].frustum_planes[4].x;
    acc += q.meshes[i].lod_error + q.meshes[i].aabb.max.z + q.meshes[i].bounding_sphere.radius + float(q.meshes[i].meshlet_count);
    acc += q.materials[i].emissive.z + q.materials[i].base_color.w + q.materials[i].alpha_cutoff + float(q.materials[i].sampler_index) + q.materials[i].normal_scale;
    acc += float(q.meshlets[i].micro_indices_offset) + q.spheres[i].center.y + q.aabbs[i].min.x;
    acc += float(q.meshInstances[i].flags + uint(q.meshInstances[i].radius_scale) + q.meshletInstances[i].mesh_instance_index + q.meshInstancesHeads[i].count);
    acc += float(q.workHeads[i].dispatchZ + q.meshletHeads[i].list_count[1] + q.commands[i].z + q.readback[i].reserved[2] + q.readback[i].triangles_culled_occlusion);
    acc += float(!bmIsNull(q.scenePtrs[i].meshes)) + float(!bmIsNull(q.scenePtrs[i].entity_prev_transforms)) + float(!bmIsNull(q.scenePtrs[i].instance_flags)) + float(!bmIsNull(q.scenePtrs[i].joint_matrices)) + float(!bmIsNull(q.scenePtrs[i].entity_skins)) + float(q.meshes[i].joints != nullptr) + float(q.meshes[i].weights != nullptr) + float(!bmIsNull(q.scenePtrs[i].entity_bounds)) + float(!bmIsNull(q.scenePtrs[i].entity_skin_offsets)) + float(!bmIsNull(q.scenePtrs[i].morph_weights)) + float(q.scenePtrs[i].morph_stride + q.scenePtrs[i].joint_stride) + float(q.meshes[i].morph_positions != nullptr) + float(q.meshes[i].morph_normals != nullptr) + float(q.meshes[i].morph_count) + q.exposureStates[i].exposure + q.exposureStates[i].avg_luminance + float(bmLoadGlobalsElem(q.globals, i).exposure_state != nullptr) + float(bmLoadGlobalsElem(q.globals, i).shading_flags) + bmLoadGlobalsElem(q.globals, i).shadow_bias + float(bmLoadGlobalsElem(q.globals, i).enable_shadows + bmLoadGlobalsElem(q.globals, i).shadow_rays) + float(bmLoadGlobalsElem(q.globals, i).pgi != nullptr) + bmLoadGlobalsElem(q.globals, i).view_proj_unjittered[1][2] + bmLoadGlobalsElem(q.globals, i).prev_view_proj_unjittered[3][1] + bmLoadGlobalsElem(q.globals, i).taa_jitter.y + bmLoadGlobalsElem(q.globals, i).taa_jitter_prev.x + float(bmLoadGlobalsElem(q.globals, i).taa_enabled + bmLoadGlobalsElem(q.globals, i).taa_debug + bmLoadGlobalsElem(q.globals, i).taa_pad) + bmLoadGlobalsElem(q.globals, i).taa_sharpen + bmLoadGlobalsElem(q.globals, i).sun_tan_radius + float(bmLoadGlobalsElem(q.globals, i).shadow_filter_iterations + bmLoadGlobalsElem(q.globals, i).shadow_flags + bmLoadGlobalsElem(q.globals, i).shadow_pad);
    acc += float(q.pgis[i].grid_dim.z + q.pgis[i].cascade_count + q.pgis[i].trace_res + q.pgis[i].rays + q.pgis[i].update_period + q.pgis[i].warm_updates + q.pgis[i].tiles_x + q.pgis[i].tiles_y + q.pgis[i].probes_per_cascade + q.pgis[i].irr_slot + q.pgis[i].vis_slot + q.pgis[i].sampler_slot + q.pgis[i].irr_storage + q.pgis[i].vis_storage + q.pgis[i].flags + q.pgis[i].gi_half_slot + q.pgis[i].gi_half_storage);
    acc += q.pgis[i].hysteresis + q.pgis[i].vis_hysteresis + q.pgis[i].normal_bias + q.pgis[i].view_bias + q.pgis[i].max_radiance + q.pgis[i].ambient_fill + q.pgis[i].reserved + q.pgis[i].reloc_max + q.pgis[i].reloc_min_front + q.pgis[i].off_above + q.pgis[i].on_below + q.pgis[i].cascades[3].max_dist + q.pgis[i].cascades[5].inv_spacing + q.pgis[i].cascades[2].spacing + float(q.pgis[i].cascades[1].base.y + q.pgis[i].cascades[4].base.z);
    acc += float(q.pgis[i].probes != nullptr) + float(q.pgis[i].trace != nullptr) + float(q.pgiProbes[i].lattice.y + q.pgiProbes[i].info) + q.pgiProbes[i].offset.z + q.pgiProbes[i].bad;
    acc += float(bmLoadGlobalsElem(q.globals, i).lights != nullptr) + float(bmLoadGlobalsElem(q.globals, i).lights_mask != nullptr) + bmLoadGlobalsElem(q.globals, i).light_count + bmLoadGlobalsElem(q.globals, i).lights_pad[0];
    acc += float(bmLoadGlobalsElem(q.globals, i).lights[i].intensity) + q.lights[i].outer_cos + q.lights[i].flags + float(q.lights[i].flags) + q.lights[i].radius + q.lights[i].direction.x + q.lights[i].inner_cos + q.lights[i].color.y;
    acc += q.lightRegions[i].lights[0].position.x + float(q.lightRegions[i].mask[0]) + q.lightRegions[i].lights[63].direction.z;
    acc += float(q.rtInstances[i].mesh_index + q.rtInstances[i].entity_index + q.rtInstances[i].material_index + q.rtInstances[i].reserved);
    acc += float(q.csm[i].cascade_count + q.csm[i].sampler_slot + q.csm[i].flags + q.csm[i].size + q.csm[i].depth_slots[2]) + q.csm[i].splits.z + q.csm[i].cascades[3].texel_world + q.csm[i].cascades[1].split_far + q.csm[i].cascades[2].view_proj[1][2] + q.csm[i].cascades[0].planes[4].w;
    acc += float(q.csmCullMeshes[i].cascade + q.csmCullMeshes[i].settings + q.csmCullMeshes[i].args_capacity) + float(q.csmCullMeshes[i].csm != nullptr);
    acc += float(q.csmCullMeshlets[i].cascade + q.csmCullMeshlets[i].settings + q.csmCullMeshlets[i].capacity + q.csmCullMeshlets[i].args_capacity) + float(q.csmCullMeshlets[i].instance_materials != nullptr);
    acc += float(q.csmDraw[i].list + q.csmDraw[i].cascade + q.csmDraw[i].pass) + float(q.csmDraw[i].csm != nullptr);
    q.pgiProbes[i].info = uint(acc);
    *q.meshletHeads[i].lists[1] = uint(acc);
    *q.workHeads[i].args = uint2(1, 2);
    *q.meshInstancesHeads[i].instances = (MeshInstance)0;
    *q.meshletHeads[i].instances = (MeshletInstance)0;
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
    acc += float(csmCullMeshesBuf[i].cascade + csmCullMeshesBuf[i].settings + csmCullMeshesBuf[i].args_capacity) + float(csmCullMeshesBuf[i].csm != nullptr);
    acc += float(csmCullMeshletsBuf[i].cascade + csmCullMeshletsBuf[i].settings + csmCullMeshletsBuf[i].capacity + csmCullMeshletsBuf[i].args_capacity) + float(csmCullMeshletsBuf[i].instance_materials != nullptr);
    acc += float(csmDrawBuf[i].list + csmDrawBuf[i].cascade + csmDrawBuf[i].pass) + float(csmDrawBuf[i].csm != nullptr);
    acc += float(!bmIsNull(scenePtrsBuf[i].meshes)) + float(!bmIsNull(scenePtrsBuf[i].entity_prev_transforms)) + float(!bmIsNull(scenePtrsBuf[i].instance_flags)) + exposureBuf[i].exposure + exposureBuf[i].avg_luminance + float(globalsBuf[i].exposure_state != nullptr) + float(globalsBuf[i].shading_flags) + globalsBuf[i].shadow_bias + float(globalsBuf[i].enable_shadows + globalsBuf[i].shadow_rays) + float(globalsBuf[i].pgi != nullptr) + globalsBuf[i].view_proj_unjittered[1][2] + globalsBuf[i].prev_view_proj_unjittered[3][1] + globalsBuf[i].taa_jitter.y + globalsBuf[i].taa_jitter_prev.x + float(globalsBuf[i].taa_enabled + globalsBuf[i].taa_debug + globalsBuf[i].taa_pad) + globalsBuf[i].taa_sharpen + globalsBuf[i].sun_tan_radius + float(globalsBuf[i].shadow_filter_iterations + globalsBuf[i].shadow_flags + globalsBuf[i].shadow_pad);
    acc += float(pgiBuf[i].grid_dim.z + pgiBuf[i].cascade_count + pgiBuf[i].trace_res + pgiBuf[i].rays + pgiBuf[i].update_period + pgiBuf[i].warm_updates + pgiBuf[i].tiles_x + pgiBuf[i].tiles_y + pgiBuf[i].probes_per_cascade + pgiBuf[i].irr_slot + pgiBuf[i].vis_slot + pgiBuf[i].sampler_slot + pgiBuf[i].irr_storage + pgiBuf[i].vis_storage + pgiBuf[i].flags + pgiBuf[i].gi_half_slot + pgiBuf[i].gi_half_storage);
    acc += pgiBuf[i].hysteresis + pgiBuf[i].vis_hysteresis + pgiBuf[i].normal_bias + pgiBuf[i].view_bias + pgiBuf[i].max_radiance + pgiBuf[i].ambient_fill + pgiBuf[i].reserved + pgiBuf[i].reloc_max + pgiBuf[i].reloc_min_front + pgiBuf[i].off_above + pgiBuf[i].on_below + pgiBuf[i].cascades[3].max_dist + pgiBuf[i].cascades[5].inv_spacing + pgiBuf[i].cascades[2].spacing + float(pgiBuf[i].cascades[1].base.y + pgiBuf[i].cascades[4].base.z);
    acc += float(pgiBuf[i].probes != nullptr) + float(pgiBuf[i].trace != nullptr) + float(pgiProbeBuf[i].lattice.y + pgiProbeBuf[i].info) + pgiProbeBuf[i].offset.z + pgiProbeBuf[i].bad;
    acc += float(globalsBuf[i].lights != nullptr) + float(globalsBuf[i].lights_mask != nullptr) + globalsBuf[i].light_count + globalsBuf[i].lights_pad[0];
    acc += globalsBuf[i].lights[0].intensity + lightsBuf[i].outer_cos + float(lightsBuf[i].flags) + lightsBuf[i].radius + lightsBuf[i].direction.x + lightsBuf[i].inner_cos + lightsBuf[i].color.y;
    acc += lightsRegionBuf[i].lights[0].position.x + float(lightsRegionBuf[i].mask[0]) + lightsRegionBuf[i].lights[63].direction.z;
    *v.ptr = acc;
}
