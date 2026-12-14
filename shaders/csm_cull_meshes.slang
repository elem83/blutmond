#include "common/cull_util.slang"
#include "../src/shared/csm.inl"

[[vk::push_constant]] CsmCullMeshesPush pc;

bool sphereInCsmFrustum(CsmCascade* cascade, WorldSphere s)
{
    for (uint i = 0; i < 6; ++i) {
        const float4 plane = cascade->planes[i];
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
    MeshInstancesHead* head = pc.mesh_instances;
    const uint index = tid.x;
    if (index >= head->count) {
        return;
    }
    const MeshInstance inst = head->instances[index];
    if ((inst.flags & MESH_INSTANCE_FLAG_TRANSPARENT) != 0u) {
        return;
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
        if (!sphereInCsmFrustum(&pc.csm->cascades[pc.cascade], s)) {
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
