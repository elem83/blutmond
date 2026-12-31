#include "common/buffer_heap.slang"
#include "common/cull_util.slang"

[[vk::push_constant]] CullMeshletsPush pc;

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
    const bool hizTest = (pc.settings & (CULL_SETTING_HIZ | CULL_SETTING_NO_HIZ_MESHLETS)) == CULL_SETTING_HIZ;

    bool visible = false;
    bool culledFrustum = false;
    bool culledOcclusion = false;
    bool masked = false;
    bool setBit = false;
    uint bitKey = 0;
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

            const uint64_t key64 = uint64_t(arg.x) * uint64_t(pc.key_stride) + uint64_t(meshletIndex);
            const bool tracked = key64 < uint64_t(pc.key_bits) && meshletIndex < pc.key_stride;
            const uint key = uint(key64);
            bool alreadyDrawn = false;
            if (pc.pass == 2 && tracked) {
                alreadyDrawn = ((bmLoadUint(pc.first_pass_bits, key >> 5) >> (key & 31)) & 1u) != 0;
            }
            if (!alreadyDrawn) {
                visible = true;
                if ((pc.settings & CULL_SETTING_DISABLE_CULLING) == 0) {
                    const bool skinned = !bmIsNull(bmLoadMesh(meshes, meshIndex).joints);
                    WorldSphere s = transformSphere(bmLoadTransform(g.scene.entity_transforms, entityIndex),
                                                    skinned ? bmLoadMesh(meshes, meshIndex).bounding_sphere
                                                            : bmLoadSphere(bmLoadMesh(meshes, meshIndex).meshlet_bounds, meshletIndex),
                                                    inst.radius_scale);
                    bool boundsValid = true;
                    if (skinned) {
                        boundsValid = false;
                        if (!bmIsNull(g.scene.entity_bounds)) {
                            const float4 bounds = bmLoadFloat4(g.scene.entity_bounds, entityIndex);
                            if (bounds.w > 0.0) {
                                s.center = bounds.xyz;
                                s.radius = bounds.w;
                                boundsValid = true;
                            }
                        }
                        if (!boundsValid) {
                            s.radius *= 2.0;
                        }
                    }
                    visible = sphereInFrustum(g, s);
                    culledFrustum = !visible;
                    if (visible && hizTest && boundsValid) {
                        culledOcclusion = hizOccludedSphere(g, s, pc.pass);
                        visible = !culledOcclusion;
                    }
                }
                if ((pc.settings & CULL_SETTING_TEST_PASS1_ODD) != 0 && pc.pass == 1 && (meshletIndex & 1u) == 0) {
                    visible = false;
                }
                if (visible && pc.pass == 1 && tracked) {
                    bitKey = key;
                    setBit = true;
                }
            }
        }
    }

    if (pc.pass == 1) {
        const uint word = bitKey >> 5;
        const uint bit = 1u << (bitKey & 31);
        uint4 bitBallot = WaveActiveBallot(setBit);
        while (any(bitBallot != uint4(0, 0, 0, 0))) {
            uint srcLane = 0;
            if (bitBallot.x != 0) {
                srcLane = firstbitlow(bitBallot.x);
            } else if (bitBallot.y != 0) {
                srcLane = 32u + firstbitlow(bitBallot.y);
            } else if (bitBallot.z != 0) {
                srcLane = 64u + firstbitlow(bitBallot.z);
            } else {
                srcLane = 96u + firstbitlow(bitBallot.w);
            }
            const uint targetWord = WaveReadLaneAt(word, srcLane);
            const bool sameWord = setBit && (word == targetWord);
            const uint mask = WaveActiveBitOr(sameWord ? bit : 0u);
            if (WaveGetLaneIndex() == srcLane) {
                bmAtomicOrUint(pc.first_pass_bits, targetWord, mask);
            }
            bitBallot &= ~WaveActiveBallot(sameWord);
        }
    }

    if (statsEnabled(g, pc.pass)) {
        const uint frustumCount = WaveActiveCountBits(culledFrustum);
        const uint occlusionCount = WaveActiveCountBits(culledOcclusion);
        if (WaveIsFirstLane()) {
            if (frustumCount > 0) {
                bmReadbackAddMeshletsFrustum(g.readback, frustumCount);
            }
            if (occlusionCount > 0) {
                bmReadbackAddMeshletsOcclusion(g.readback, occlusionCount);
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
