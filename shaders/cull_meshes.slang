#include "common/cull_util.slang"

[[vk::push_constant]] CullMeshesPush pc;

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
    GlobalData* g = pc.globals;
    GPUMesh* meshes = g->scene.meshes;

    const uint meshletCount = meshes[inst.mesh_index].meshlet_count;
    if (meshletCount == 0) {
        return;
    }

    if ((pc.settings & CULL_SETTING_DISABLE_CULLING) == 0) {
        const Transform3x4 xf = g->scene.entity_transforms[inst.entity_index];
        const bool skinned = meshes[inst.mesh_index].joints != nullptr;
        WorldSphere s = transformSphere(xf, meshes[inst.mesh_index].bounding_sphere, inst.radius_scale);
        if (skinned && g->scene.entity_bounds != nullptr) {
            const float4 bounds = g->scene.entity_bounds[inst.entity_index];
            if (bounds.w > 0.0) {
                s.center = bounds.xyz;
                s.radius = bounds.w;
            } else {
                s.radius *= 2.0;
            }
        }
        if (!sphereInFrustum(g, s)) {
            if (statsEnabled(g, pc.pass)) {
                InterlockedAdd(g->readback->meshes_culled_frustum, 1);
            }
            return;
        }
        if ((pc.settings & CULL_SETTING_HIZ) != 0 && (pc.settings & CULL_SETTING_NO_HIZ_MESHES) == 0 && !skinned && hizOccludedMesh(g, xf, meshes[inst.mesh_index].aabb, pc.pass)) {
            if (statsEnabled(g, pc.pass)) {
                InterlockedAdd(g->readback->meshes_culled_occlusion, 1);
            }
            return;
        }
    }

    WorkExpansionHead* work = pc.work;
    uint locked = 1;
    while (locked != 0) {
        InterlockedCompareExchange(work->lock, 0, 1, locked);
    }
    const uint slot = work->arg_count;
    const uint firstThread = work->thread_count;
    work->arg_count = slot + 1;
    work->thread_count = firstThread + meshletCount;
    uint ignoredLock;
    InterlockedExchange(work->lock, 0, ignoredLock);

    if (slot >= pc.args_capacity) {
        InterlockedOr(pc.meshlet_head->overflow, CULL_OVERFLOW_ARGS);
        return;
    }
    work->args[slot] = uint2(index, firstThread);

    const uint total = firstThread + meshletCount;
    const uint groups = (total + CULL_MESHLETS_GROUP_SIZE - 1) / CULL_MESHLETS_GROUP_SIZE;
    if (groups > MAX_DISPATCH_GROUPS || total < firstThread) {
        InterlockedOr(pc.meshlet_head->overflow, CULL_OVERFLOW_WORK);
    }
    InterlockedMax(work->dispatchX, min(groups, MAX_DISPATCH_GROUPS));
}
