#include "common/buffer_heap.slang"
#include "common/cull_util.slang"
#include "../src/shared/csm.inl"

[[vk::push_constant]] CsmCullMeshesPush pc;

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
[numthreads(64, 1, 1)]
void cullMeshes(uint3 tid : SV_DispatchThreadID)
{
    BMRef head = pc.mesh_instances;
    const MeshInstancesHead instancesHead = bmLoadMeshInstancesHead(head);
    const uint index = tid.x;
    if (index >= instancesHead.count) {
        return;
    }
    const MeshInstance inst = bmLoadMeshInstance(instancesHead.instances, index);
    if ((inst.flags & MESH_INSTANCE_FLAG_TRANSPARENT) != 0u) {
        return;
    }
    GlobalData g = bmLoadGlobals(pc.globals);
    BMRef meshes = g.scene.meshes;
    const uint meshletCount = bmLoadMesh(meshes, inst.mesh_index).meshlet_count;
    if (meshletCount == 0) {
        return;
    }
    if ((pc.settings & CULL_SETTING_DISABLE_CULLING) == 0) {
        const Transform3x4 xf = bmLoadTransform(g.scene.entity_transforms, inst.entity_index);
        const bool skinned = !bmIsNull(bmLoadMesh(meshes, inst.mesh_index).joints);
        WorldSphere s = transformSphere(xf, bmLoadMesh(meshes, inst.mesh_index).bounding_sphere, inst.radius_scale);
        if (skinned && !bmIsNull(g.scene.entity_bounds)) {
            const float4 bounds = bmLoadFloat4(g.scene.entity_bounds, inst.entity_index);
            if (bounds.w > 0.0) {
                s.center = bounds.xyz;
                s.radius = bounds.w;
            } else {
                s.radius *= 2.0;
            }
        }
        if (!sphereInCsmFrustum(bmLoadCsmData(pc.csm).cascades[pc.cascade], s)) {
            return;
        }
    }
    BMRef work = pc.work;
    const WorkExpansionHead workHead = bmLoadWorkHead(work);
    const uint firstThread = bmWorkAddThreadCount(work, meshletCount);
    const uint slot = bmWorkAddArgCount(work, 1);
    if (slot >= pc.args_capacity) {
        bmMeshletHeadOrOverflow(pc.meshlet_head, CULL_OVERFLOW_ARGS);
        return;
    }
    bmStoreUint2(workHead.args, slot, uint2(index, firstThread));
    const uint writable = min(meshletCount, pc.owners_capacity - min(firstThread, pc.owners_capacity));
    for (uint i = 0; i < writable; ++i) {
        bmStoreUint(workHead.owners, firstThread + i, slot);
    }
    const uint total = firstThread + meshletCount;
    const uint groups = (total + CULL_MESHLETS_GROUP_SIZE - 1) / CULL_MESHLETS_GROUP_SIZE;
    if (groups > MAX_DISPATCH_GROUPS || total < firstThread) {
        bmMeshletHeadOrOverflow(pc.meshlet_head, CULL_OVERFLOW_WORK);
    }
    bmWorkMaxDispatchX(work, min(groups, MAX_DISPATCH_GROUPS));
}
