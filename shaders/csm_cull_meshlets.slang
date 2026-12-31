#include "common/buffer_heap.slang"
#include "common/cull_util.slang"
#include "../src/shared/csm.inl"

[[vk::push_constant]] CsmCullMeshletsPush pc;

bool sphereInCsmFrustum(CsmCascade cascade, WorldSphere s)
{
    for (uint i = 0; i < 6; ++i) {
        const float4 plane = cascade.planes[i];
        if (dot(plane.xyz, s.center) + plane.w < -s.radius) {
            return false;
        }
    }
    return true;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void cullMeshlets(uint3 tid : SV_DispatchThreadID)
{
    BMRef work = pc.work;
    BMRef head = pc.meshlet_head;
    const WorkExpansionHead workHead = bmLoadWorkHead(work);
    const MeshletInstancesHead meshletHead = bmLoadMeshletHead(head);
    GlobalData g = bmLoadGlobals(pc.globals);
    BMRef meshes = g.scene.meshes;
    const uint threadCount = workHead.thread_count;
    const uint argCount = min(workHead.arg_count, pc.args_capacity);
    const uint t = tid.x;
    bool visible = false;
    bool masked = false;
    uint entityIndex = 0;
    uint meshletIndex = 0;
    uint meshIndex = 0;
    uint materialIndex = 0;
    uint inGroupIndex = 0;
    uint meshInstanceIndex = 0;
    if (t < threadCount && argCount > 0) {
        const uint slot = bmLoadUint(workHead.owners, t);
        const uint2 arg = slot < argCount ? bmLoadUint2(workHead.args, slot) : uint2(0, 0xffffffffu);
        const MeshInstance inst = bmLoadMeshInstance(bmLoadMeshInstancesHead(pc.mesh_instances).instances, arg.x);
        meshletIndex = t - arg.y;
        meshIndex = inst.mesh_index;
        if (meshletIndex < bmLoadMesh(meshes, meshIndex).meshlet_count) {
            entityIndex = inst.entity_index;
            inGroupIndex = inst.in_mesh_group_index;
            meshInstanceIndex = arg.x;
            const uint overrideMaterial =
                !bmIsNull(pc.instance_materials) ? bmLoadUint(pc.instance_materials, entityIndex) : MESH_INSTANCE_MATERIAL_USE_MESH;
            materialIndex = overrideMaterial != MESH_INSTANCE_MATERIAL_USE_MESH ? overrideMaterial
                                                                                : bmLoadMesh(meshes, meshIndex).material_index;
            materialIndex = bmMaterialRow(g.scene, materialIndex);
            masked = (inst.flags & MESH_INSTANCE_FLAG_ALPHA_MASKED) != 0;
            visible = true;
            if ((pc.settings & CULL_SETTING_DISABLE_CULLING) == 0) {
                const bool skinned = !bmIsNull(bmLoadMesh(meshes, meshIndex).joints);
                WorldSphere s = transformSphere(bmLoadTransform(g.scene.entity_transforms, entityIndex),
                                                skinned ? bmLoadMesh(meshes, meshIndex).bounding_sphere
                                                        : bmLoadSphere(bmLoadMesh(meshes, meshIndex).meshlet_bounds, meshletIndex),
                                                inst.radius_scale);
                if (skinned && !bmIsNull(g.scene.entity_bounds)) {
                    const float4 bounds = bmLoadFloat4(g.scene.entity_bounds, entityIndex);
                    if (bounds.w > 0.0) {
                        s.center = bounds.xyz;
                        s.radius = bounds.w;
                    } else {
                        s.radius *= 2.0;
                    }
                }
                const CsmCascade cas = bmLoadCsmData(pc.csm).cascades[pc.cascade];
                visible = sphereInCsmFrustum(cas, s) && (s.radius * 2.0 >= cas.texel_world * 0.5);
            }
        }
    }
    const uint visibleCount = WaveActiveCountBits(visible);
    uint base = 0;
    if (visibleCount > 0 && WaveIsFirstLane()) {
        base = bmMeshletHeadAddCount(head, visibleCount);
    }
    base = WaveReadLaneFirst(base);
    const uint slot = base + WavePrefixCountBits(visible);
    const bool stored = visible && slot < pc.capacity;
    if (visible && !stored) {
        bmMeshletHeadOrOverflow(head, CULL_OVERFLOW_INSTANCES);
    }

    if (stored) {
        MeshletInstance mi;
        mi.entity_index = entityIndex;
        mi.meshlet_index = meshletIndex;
        mi.mesh_index = meshIndex;
        mi.material_index = materialIndex;
        mi.in_mesh_group_index = inGroupIndex;
        mi.mesh_instance_index = meshInstanceIndex;
        bmStoreMeshletInstance(meshletHead.instances, slot, mi);
    }
    const bool inOpaque = stored && !masked;
    const bool inMasked = stored && masked;
    const uint opaqueCount = WaveActiveCountBits(inOpaque);
    const uint maskedCount = WaveActiveCountBits(inMasked);
    uint opaqueBase = 0;
    uint maskedBase = 0;
    if (opaqueCount > 0 && WaveIsFirstLane()) {
        opaqueBase = bmMeshletHeadAddListCount(head, MESHLET_LIST_OPAQUE, opaqueCount);
    }
    if (maskedCount > 0 && WaveIsFirstLane()) {
        maskedBase = bmMeshletHeadAddListCount(head, MESHLET_LIST_MASKED, maskedCount);
    }
    opaqueBase = WaveReadLaneFirst(opaqueBase);
    maskedBase = WaveReadLaneFirst(maskedBase);
    const uint opaqueSlot = opaqueBase + WavePrefixCountBits(inOpaque);
    const uint maskedSlot = maskedBase + WavePrefixCountBits(inMasked);
    if (inOpaque) {
        bmStoreUint(meshletHead.lists[MESHLET_LIST_OPAQUE], opaqueSlot, slot);
    }
    if (inMasked) {
        bmStoreUint(meshletHead.lists[MESHLET_LIST_MASKED], maskedSlot, slot);
    }

}
