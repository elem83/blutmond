#include "common/buffer_heap.slang"
#include "common/cull_util.slang"

[[vk::push_constant]] CullMeshesPush pc;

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
        return;  // glass / forward list: drawn by the transparency pass, never in the visbuffer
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
        if (!sphereInFrustum(g, s)) {
            if (statsEnabled(g, pc.pass)) {
                bmReadbackAddMeshesFrustum(g.readback, 1);
            }
            return;
        }
        if ((pc.settings & CULL_SETTING_HIZ) != 0 && (pc.settings & CULL_SETTING_NO_HIZ_MESHES) == 0 && !skinned && hizOccludedMesh(g, xf, bmLoadMesh(meshes, inst.mesh_index).aabb, pc.pass)) {
            if (statsEnabled(g, pc.pass)) {
                bmReadbackAddMeshesOcclusion(g.readback, 1);
            }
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
