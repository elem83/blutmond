#include "common/buffer_heap.slang"
#include "common/cull_util.slang"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<CullMeshesPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] CullMeshesPush pc;
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void cullMeshes(uint3 tid : SV_DispatchThreadID)
{
    MeshInstancesHead* head = pc.mesh_instances;
    const uint index = tid.x;
    if (index >= head->count) {
        return;
    }
    const MeshInstance inst = head->instances[index];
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
        const bool skinned = bmLoadMesh(meshes, inst.mesh_index).joints != nullptr;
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

    WorkExpansionHead* work = pc.work;
    uint firstThread;
    InterlockedAdd(work->thread_count, meshletCount, firstThread);
    uint slot;
    InterlockedAdd(work->arg_count, 1, slot);

    if (slot >= pc.args_capacity) {
        InterlockedOr(pc.meshlet_head->overflow, CULL_OVERFLOW_ARGS);
        return;
    }
    work->args[slot] = uint2(index, firstThread);
    const uint writable = min(meshletCount, pc.owners_capacity - min(firstThread, pc.owners_capacity));
    for (uint i = 0; i < writable; ++i) {
        work->owners[firstThread + i] = slot;
    }

    const uint total = firstThread + meshletCount;
    const uint groups = (total + CULL_MESHLETS_GROUP_SIZE - 1) / CULL_MESHLETS_GROUP_SIZE;
    if (groups > MAX_DISPATCH_GROUPS || total < firstThread) {
        InterlockedOr(pc.meshlet_head->overflow, CULL_OVERFLOW_WORK);
    }
    InterlockedMax(work->dispatchX, min(groups, MAX_DISPATCH_GROUPS));
}
