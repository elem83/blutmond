#include "common/buffer_heap.slang"
#include "common/cull_util.slang"

[[vk::push_constant]] CullMeshesPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void cullMeshes(uint3 tid : SV_DispatchThreadID)
{
    const MeshInstancesHead instancesHead = bmLoadMeshInstancesHead(pc.mesh_instances);
    const uint index = tid.x;
    uint slot = 0;
    uint firstThread = 0;
    uint writable = 0;

    if (index < instancesHead.count) {
        const MeshInstance inst = bmLoadMeshInstance(instancesHead.instances, index);
        if ((inst.flags & MESH_INSTANCE_FLAG_TRANSPARENT) == 0u) {
            GlobalData g = bmLoadGlobals(pc.globals);
            BMRef meshes = g.scene.meshes;
            const uint meshletCount = bmLoadMesh(meshes, inst.mesh_index).meshlet_count;
            bool accepted = meshletCount > 0;

            if (accepted && (pc.settings & CULL_SETTING_DISABLE_CULLING) == 0) {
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
                    accepted = false;
                } else if ((pc.settings & CULL_SETTING_HIZ) != 0 && (pc.settings & CULL_SETTING_NO_HIZ_MESHES) == 0 && !skinned && hizOccludedMesh(g, xf, bmLoadMesh(meshes, inst.mesh_index).aabb, pc.pass)) {
                    if (statsEnabled(g, pc.pass)) {
                        bmReadbackAddMeshesOcclusion(g.readback, 1);
                    }
                    accepted = false;
                }
            }

            if (accepted) {
                BMRef work = pc.work;
                const WorkExpansionHead workHead = bmLoadWorkHead(work);
                firstThread = bmWorkAddThreadCount(work, meshletCount);
                slot = bmWorkAddArgCount(work, 1);
                if (slot >= pc.args_capacity) {
                    bmMeshletHeadOrOverflow(pc.meshlet_head, CULL_OVERFLOW_ARGS);
                } else {
                    bmStoreUint2(workHead.args, slot, uint2(index, firstThread));
                    writable = min(meshletCount, pc.owners_capacity - min(firstThread, pc.owners_capacity));
                    const uint total = firstThread + meshletCount;
                    const uint groups = (total + CULL_MESHLETS_GROUP_SIZE - 1) / CULL_MESHLETS_GROUP_SIZE;
                    if (groups > MAX_DISPATCH_GROUPS || total < firstThread) {
                        bmMeshletHeadOrOverflow(pc.meshlet_head, CULL_OVERFLOW_WORK);
                    }
                    bmWorkMaxDispatchX(work, min(groups, MAX_DISPATCH_GROUPS));
                }
            }
        }
    }

    const WorkExpansionHead workHead = bmLoadWorkHead(pc.work);
    const uint lane = WaveGetLaneIndex();
    const uint waveSize = WaveGetLaneCount();
    uint4 ballot = WaveActiveBallot(writable > 0);
    while (any(ballot != uint4(0, 0, 0, 0))) {
        uint srcLane = 0;
        if (ballot.x != 0) {
            srcLane = firstbitlow(ballot.x);
            ballot.x &= ballot.x - 1u;
        } else if (ballot.y != 0) {
            srcLane = 32u + firstbitlow(ballot.y);
            ballot.y &= ballot.y - 1u;
        } else if (ballot.z != 0) {
            srcLane = 64u + firstbitlow(ballot.z);
            ballot.z &= ballot.z - 1u;
        } else {
            srcLane = 96u + firstbitlow(ballot.w);
            ballot.w &= ballot.w - 1u;
        }
        const uint bFirst = WaveReadLaneAt(firstThread, srcLane);
        const uint bCount = WaveReadLaneAt(writable, srcLane);
        const uint bSlot = WaveReadLaneAt(slot, srcLane);
        for (uint i = lane; i < bCount; i += waveSize) {
            bmStoreUint(workHead.owners, bFirst + i, bSlot);
        }
    }
}
