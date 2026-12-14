#include "common/cull_util.slang"

[[vk::push_constant]] CullMeshletsPush pc;

[shader("compute")]
[numthreads(128, 1, 1)]
void cullMeshlets(uint3 tid : SV_DispatchThreadID)
{
    WorkExpansionHead* work = pc.work;
    MeshletInstancesHead* head = pc.meshlet_head;
    GlobalData* g = pc.globals;
    GPUMesh* meshes = g->scene.meshes;

    const uint64_t counter = work->counter;
    const uint threadCount = uint(counter);
    const uint argCount = min(uint(counter >> 32), pc.args_capacity);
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
        // Largest k with args[k].y <= t (args are sorted by first_thread).
        uint lo = 0;
        uint hi = argCount - 1;
        while (lo < hi) {
            const uint mid = (lo + hi + 1) / 2;
            if (work->args[mid].y <= t) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        const uint2 arg = work->args[lo];
        const MeshInstance inst = pc.mesh_instances->instances[arg.x];
        meshletIndex = t - arg.y;
        meshIndex = inst.mesh_index;
        if (meshletIndex < meshes[meshIndex].meshlet_count) {
            entityIndex = inst.entity_index;
            inGroupIndex = inst.in_mesh_group_index;
            meshInstanceIndex = arg.x;
            const uint overrideMaterial =
                pc.instance_materials != nullptr ? pc.instance_materials[entityIndex] : MESH_INSTANCE_MATERIAL_USE_MESH;
            materialIndex = overrideMaterial != MESH_INSTANCE_MATERIAL_USE_MESH ? overrideMaterial
                                                                                : meshes[meshIndex].material_index;
            materialIndex = bmMaterialRow(g->scene, materialIndex);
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
                    const bool skinned = meshes[meshIndex].joints != nullptr;
                    WorldSphere s = transformSphere(g->scene.entity_transforms[entityIndex],
                                                    skinned ? meshes[meshIndex].bounding_sphere
                                                            : meshes[meshIndex].meshlet_bounds[meshletIndex],
                                                    inst.radius_scale);
                    bool boundsValid = true;
                    if (skinned) {
                        boundsValid = false;
                        if (g->scene.entity_bounds != nullptr) {
                            const float4 bounds = g->scene.entity_bounds[entityIndex];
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
                    if (visible && hizTest && boundsValid && !skinned) {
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

    // Pass 2 statistics: one atomic per wave and counter.
    if (statsEnabled(g, pc.pass)) {
        const uint frustumCount = WaveActiveCountBits(culledFrustum);
        const uint occlusionCount = WaveActiveCountBits(culledOcclusion);
        if (WaveIsFirstLane()) {
            if (frustumCount > 0) {
                InterlockedAdd(g->readback->meshlets_culled_frustum, frustumCount);
            }
            if (occlusionCount > 0) {
                InterlockedAdd(g->readback->meshlets_culled_occlusion, occlusionCount);
            }
        }
    }

    // Wave-aggregated append: one atomic per wave for the instance array...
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

    // ... and one per list. Only stored instances are listed, so a list never exceeds the capacity.
    const bool inOpaque = stored && !masked;
    const bool inMasked = stored && masked;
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
}
