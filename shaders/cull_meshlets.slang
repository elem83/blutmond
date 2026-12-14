#include "common/buffer_heap.slang"
#include "common/cull_util.slang"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<CullMeshletsPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] CullMeshletsPush pc;
#endif

[shader("compute")]
[numthreads(128, 1, 1)]
void cullMeshlets(uint3 tid : SV_DispatchThreadID)
{
    WorkExpansionHead* work = pc.work;
    MeshletInstancesHead* head = pc.meshlet_head;
    GlobalData g = bmLoadGlobals(pc.globals);
    BMRef meshes = g.scene.meshes;

    const uint threadCount = work->thread_count;
    const uint argCount = min(work->arg_count, pc.args_capacity);
    const uint t = tid.x;
    const bool hizTest = (pc.settings & (CULL_SETTING_HIZ | CULL_SETTING_NO_HIZ_MESHLETS)) == CULL_SETTING_HIZ;

    bool visible = false;
    bool culledFrustum = false;
    bool culledOcclusion = false;
    bool masked = false;
    uint entityIndex = 0;
    uint meshletIndex = 0;
    uint meshIndex = 0;
    uint materialIndex = 0;
    uint inGroupIndex = 0;
    uint meshInstanceIndex = 0;

    if (t < threadCount && argCount > 0) {
        const uint slot = work->owners[t];
        const uint2 arg = slot < argCount ? work->args[slot] : uint2(0, 0xffffffffu);
        const MeshInstance inst = pc.mesh_instances->instances[arg.x];
        meshletIndex = t - arg.y;
        meshIndex = inst.mesh_index;
        if (meshletIndex < bmLoadMesh(meshes, meshIndex).meshlet_count) {
            entityIndex = inst.entity_index;
            inGroupIndex = inst.in_mesh_group_index;
            meshInstanceIndex = arg.x;
            const uint overrideMaterial =
                pc.instance_materials != nullptr ? pc.instance_materials[entityIndex] : MESH_INSTANCE_MATERIAL_USE_MESH;
            materialIndex = overrideMaterial != MESH_INSTANCE_MATERIAL_USE_MESH ? overrideMaterial
                                                                                : bmLoadMesh(meshes, meshIndex).material_index;
            materialIndex = bmMaterialRow(g.scene, materialIndex);
            masked = (inst.flags & MESH_INSTANCE_FLAG_ALPHA_MASKED) != 0;

            const uint64_t key64 = uint64_t(arg.x) * uint64_t(pc.key_stride) + uint64_t(meshletIndex);
            const bool tracked = key64 < uint64_t(pc.key_bits) && meshletIndex < pc.key_stride;
            const uint key = uint(key64);
            bool alreadyDrawn = false;
            if (pc.pass == 2 && tracked) {
                alreadyDrawn = ((pc.first_pass_bits[key >> 5] >> (key & 31)) & 1u) != 0;
            }
            if (!alreadyDrawn) {
                visible = true;
                if ((pc.settings & CULL_SETTING_DISABLE_CULLING) == 0) {
                    const bool skinned = bmLoadMesh(meshes, meshIndex).joints != nullptr;
                    WorldSphere s = transformSphere(bmLoadTransform(g.scene.entity_transforms, entityIndex),
                                                    skinned ? bmLoadMesh(meshes, meshIndex).bounding_sphere
                                                            : bmLoadMesh(meshes, meshIndex).meshlet_bounds[meshletIndex],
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
                    visible = false;  // selftest: leave the even meshlets for pass 2
                }
                if (visible && pc.pass == 1 && tracked) {
                    InterlockedOr(pc.first_pass_bits[key >> 5], 1u << (key & 31));
                }
            }
        }
    }

#ifdef BLUTMOND_METAL
    if (statsEnabled(g, pc.pass)) {
        if (culledFrustum) {
            bmReadbackAddMeshletsFrustum(g.readback, 1);
        }
        if (culledOcclusion) {
            bmReadbackAddMeshletsOcclusion(g.readback, 1);
        }
    }
#else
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
#endif

#ifdef BLUTMOND_METAL
    uint slot = 0;
    bool stored = false;
    if (visible) {
        InterlockedAdd(head->count, 1, slot);
        stored = slot < pc.capacity;
        if (!stored) {
            InterlockedOr(head->overflow, CULL_OVERFLOW_INSTANCES);
        }
    }
#else
    const uint visibleCount = WaveActiveCountBits(visible);
    uint base = 0;
    if (visibleCount > 0 && WaveIsFirstLane()) {
        InterlockedAdd(head->count, visibleCount, base);
    }
    base = WaveReadLaneFirst(base);
    const uint slot = base + WavePrefixCountBits(visible);
    const bool stored = visible && slot < pc.capacity;
    if (visible && !stored) {
        InterlockedOr(head->overflow, CULL_OVERFLOW_INSTANCES);
    }
#endif
    if (stored) {
        MeshletInstance mi;
        mi.entity_index = entityIndex;
        mi.meshlet_index = meshletIndex;
        mi.mesh_index = meshIndex;
        mi.material_index = materialIndex;
        mi.in_mesh_group_index = inGroupIndex;
        mi.mesh_instance_index = meshInstanceIndex;
        head->instances[slot] = mi;
    }

    const bool inOpaque = stored && !masked;
    const bool inMasked = stored && masked;
#ifdef BLUTMOND_METAL
    if (inOpaque) {
        uint opaqueSlot;
        InterlockedAdd(head->list_count[MESHLET_LIST_OPAQUE], 1, opaqueSlot);
        if (opaqueSlot < pc.capacity) {
            head->lists[MESHLET_LIST_OPAQUE][opaqueSlot] = slot;
        }
    }
    if (inMasked) {
        uint maskedSlot;
        InterlockedAdd(head->list_count[MESHLET_LIST_MASKED], 1, maskedSlot);
        if (maskedSlot < pc.capacity) {
            head->lists[MESHLET_LIST_MASKED][maskedSlot] = slot;
        }
    }
#else
    const uint opaqueCount = WaveActiveCountBits(inOpaque);
    const uint maskedCount = WaveActiveCountBits(inMasked);
    uint opaqueBase = 0;
    uint maskedBase = 0;
    if (opaqueCount > 0 && WaveIsFirstLane()) {
        InterlockedAdd(head->list_count[MESHLET_LIST_OPAQUE], opaqueCount, opaqueBase);
    }
    if (maskedCount > 0 && WaveIsFirstLane()) {
        InterlockedAdd(head->list_count[MESHLET_LIST_MASKED], maskedCount, maskedBase);
    }
    opaqueBase = WaveReadLaneFirst(opaqueBase);
    maskedBase = WaveReadLaneFirst(maskedBase);
    const uint opaqueSlot = opaqueBase + WavePrefixCountBits(inOpaque);
    const uint maskedSlot = maskedBase + WavePrefixCountBits(inMasked);
    if (inOpaque) {
        head->lists[MESHLET_LIST_OPAQUE][opaqueSlot] = slot;
    }
    if (inMasked) {
        head->lists[MESHLET_LIST_MASKED][maskedSlot] = slot;
    }
#endif
}
