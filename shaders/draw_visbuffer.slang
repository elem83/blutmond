#include "common/visbuffer.slang"
#include "common/bindless.slang"
#include "common/hiz.slang"
#include "common/buffer_heap.slang"

[[vk::push_constant]] VisbufferPush pc;

#if defined(BLUTMOND_RASTER)
struct MeshVertex {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    uint triangleId : TEXCOORD1;
    float3 worldPos : TEXCOORD2;
    float3 worldNormal : TEXCOORD3;
};

struct FragIn {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    uint triangleId : TEXCOORD1;
    float3 worldPos : TEXCOORD2;
    float3 worldNormal : TEXCOORD3;
};

[shader("vertex")]
MeshVertex vsMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    MeshVertex outv;
    outv.position = float4(0.0, 0.0, 0.0, 1.0);
    outv.uv = float2(0.0, 0.0);
    outv.triangleId = INVALID_TRIANGLE_ID;

    BMRef head = pc.head;
    const MeshletInstancesHead headValue = bmLoadMeshletHead(head);
    const uint begin = pc.pass == 1 ? 0u : headValue.pass_begin[pc.list];
    const uint listIndex = begin + instanceId;
    if (listIndex >= headValue.list_count[pc.list]) {
        return outv;
    }

    GlobalData g = bmLoadGlobals(pc.globals);
    const uint instanceIndex = bmLoadUint(headValue.lists[pc.list], listIndex);
    const MeshletInstance mi = bmLoadMeshletInstance(headValue.instances, instanceIndex);
    const GPUMesh mesh = bmLoadMesh(g.scene.meshes, mi.mesh_index);
    const Meshlet ml = bmLoadMeshlet(mesh.meshlets, mi.meshlet_index);
    const uint triangle = vertexId / 3u;
    if (triangle >= ml.triangle_count) {
        return outv;
    }
    const uint corner = vertexId % 3u;
    const uint3 idx = loadTriangleIndices(mesh, ml, triangle);
    const uint vi = corner == 0u ? idx.x : (corner == 1u ? idx.y : idx.z);
    const uint skinBase = skinPaletteBase(g, mesh, mi.entity_index);
    const Transform3x4 xf = bmLoadTransform(g.scene.entity_transforms, mi.entity_index);
    const float3 localPos = morphedPosition(g, mesh, mi.entity_index, vi);
    float3 world = skinBase != INVALID_SKIN ? skinPoint(g, mesh, mi.entity_index, skinBase, vi, localPos)
                                            : transformPoint(xf, localPos);
    float3 normal = !bmIsNull(mesh.normals)
                        ? (skinBase != INVALID_SKIN
                               ? skinNormal(g, mesh, skinBase, vi, morphedNormal(g, mesh, mi.entity_index, vi))
                               : normalize(transformNormal(xf, morphedNormal(g, mesh, mi.entity_index, vi))))
                        : float3(0.0, 1.0, 0.0);
    const float2 uv = !bmIsNull(mesh.uvs) ? bmLoadFloat2(mesh.uvs, vi) : float2(0.0, 0.0);
    bmVertexHook(world, localPos, normal, uv, mi.material_index, mi.entity_index, g);
    outv.position = mul(g.camera.view_proj, float4(world, 1.0));
    outv.uv = uv;
    outv.triangleId = (instanceIndex << TRIANGLE_ID_BITS) | triangle;
    outv.worldPos = world;
    outv.worldNormal = normal;
    return outv;
}

[shader("fragment")]
uint fsOpaque(FragIn i) : SV_Target0
{
    return i.triangleId;
}

[shader("fragment")]
uint fsMasked(FragIn i) : SV_Target0
{
    const MeshletInstance mi = bmLoadMeshletInstance(bmLoadMeshletHead(pc.head).instances, i.triangleId >> TRIANGLE_ID_BITS);
    const GPUMaterial m = bmLoadMaterial(bmLoadGlobals(pc.globals).scene.materials, bmMaterialRow(bmLoadGlobals(pc.globals).scene, mi.material_index));
    const uint opacitySlot = m.opacity_tex != 0u ? m.opacity_tex : m.diffuse_tex;
    float alpha = tex[NonUniformResourceIndex(opacitySlot)].Sample(smp[NonUniformResourceIndex(m.sampler_index)], i.uv).a * m.base_color.a;
#ifdef BM_CUSTOM_ALPHA_HOOK
    {
        const GlobalData g = bmLoadGlobals(pc.globals);
        Fragment f;
        f.world_pos = i.worldPos;
        f.view_dir = normalize(g.camera.position - i.worldPos);
        f.uv = i.uv;
        f.uv_ddx = float2(0.0, 0.0);
        f.uv_ddy = float2(0.0, 0.0);
        f.world_pos_ddx = float3(0.0, 0.0, 0.0);
        f.world_pos_ddy = float3(0.0, 0.0, 0.0);
        f.pixel_world_size = 0.0;
        f.normal = i.worldNormal;
        f.geometric_normal = i.worldNormal;
        f.tangent = float3(1.0, 0.0, 0.0);
        f.bitangent = float3(0.0, 0.0, 1.0);
        f.material_index = mi.material_index;
        f.entity_index = mi.entity_index;
        Alpha a;
        a.alpha = alpha;
        bmAlphaHook(a, f, g);
        alpha = a.alpha;
    }
#endif
    if (alpha < m.alpha_cutoff) {
        discard;
    }
    return i.triangleId;
}

#else

struct MeshVertex {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
#ifdef BM_CUSTOM_ALPHA_HOOK
    float3 worldPos : TEXCOORD1;
    float3 worldNormal : TEXCOORD2;
#endif
};

struct MeshPrim {
    uint triangleId : SV_PrimitiveID;
    bool cull : SV_CullPrimitive;
};

struct FragIn {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
#ifdef BM_CUSTOM_ALPHA_HOOK
    float3 worldPos : TEXCOORD1;
    float3 worldNormal : TEXCOORD2;
#endif
    uint triangleId : SV_PrimitiveID;
};

groupshared float4 sClip[MAX_MESHLET_VERTICES];

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void meshMain(uint lane : SV_GroupIndex,
              uint3 groupId : SV_GroupID,
              out vertices MeshVertex verts[MAX_MESHLET_VERTICES],
              out indices uint3 tris[MAX_MESHLET_TRIANGLES],
              out primitives MeshPrim prims[MAX_MESHLET_TRIANGLES])
{
    BMRef head = pc.head;
    const MeshletInstancesHead headValue = bmLoadMeshletHead(head);
    const uint begin = pc.pass == 1 ? 0u : headValue.pass_begin[pc.list];
    const uint listIndex = begin + groupId.x + groupId.y * DRAW_LIST_WIDTH;
    if (listIndex >= headValue.list_count[pc.list]) {
        SetMeshOutputCounts(0, 0);
        return;
    }

    GlobalData g = bmLoadGlobals(pc.globals);
    const uint instanceIndex = bmLoadUint(headValue.lists[pc.list], listIndex);
    const MeshletInstance mi = bmLoadMeshletInstance(headValue.instances, instanceIndex);
    const GPUMesh mesh = bmLoadMesh(g.scene.meshes, mi.mesh_index);
    const Meshlet ml = bmLoadMeshlet(mesh.meshlets, mi.meshlet_index);
    const Transform3x4 xf = bmLoadTransform(g.scene.entity_transforms, mi.entity_index);
    const uint skinBase = skinPaletteBase(g, mesh, mi.entity_index);
    const uint materialFlags = bmLoadMaterial(g.scene.materials, bmMaterialRow(g.scene, mi.material_index)).flags;
    const bool hasUvs = !bmIsNull(mesh.uvs);
    const bool hasNormals = !bmIsNull(mesh.normals);

    SetMeshOutputCounts(ml.vertex_count, ml.triangle_count);

    for (uint v = lane; v < ml.vertex_count; v += 32) {
        const uint vi = bmLoadUint(mesh.indirect_vertices, ml.indirect_vertex_offset + v);
        const float3 localPos = morphedPosition(g, mesh, mi.entity_index, vi);
        float3 world = skinBase != INVALID_SKIN ? skinPoint(g, mesh, mi.entity_index, skinBase, vi, localPos)
                                                : transformPoint(xf, localPos);
        float3 normal = hasNormals
                            ? (skinBase != INVALID_SKIN
                                   ? skinNormal(g, mesh, skinBase, vi, morphedNormal(g, mesh, mi.entity_index, vi))
                                   : normalize(transformNormal(xf, morphedNormal(g, mesh, mi.entity_index, vi))))
                            : float3(0.0, 1.0, 0.0);
        const float2 uv = hasUvs ? bmLoadFloat2(mesh.uvs, vi) : float2(0.0, 0.0);
        bmVertexHook(world, localPos, normal, uv, mi.material_index, mi.entity_index, g);
        const float4 clip = mul(g.camera.view_proj, float4(world, 1.0));
        sClip[v] = clip;
#ifdef BM_CUSTOM_ALPHA_HOOK
        verts[v] = MeshVertex(clip, uv, world, normal);
#else
        verts[v] = MeshVertex(clip, uv);
#endif
    }
    GroupMemoryBarrierWithGroupSync();

    const bool twoSided = (materialFlags & (MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_ALPHA_DISCARD)) != 0u;
    const float handedness = transformHandedness(xf);
    const float2 screen = float2(g.render_size);
    const bool triangleCulling = (pc.settings & (CULL_SETTING_DISABLE_CULLING | CULL_SETTING_DISABLE_TRI_CULL)) == 0u;
    const bool hizTriangles = pc.pass == 2u && (pc.settings & CULL_SETTING_HIZ) != 0u;
    for (uint t = lane; t < ml.triangle_count; t += 32) {
        const uint3 idx = loadTriangleIndices(mesh, ml, t);
        tris[t] = idx;

        const float4 c0 = sClip[idx.x];
        const float4 c1 = sClip[idx.y];
        const float4 c2 = sClip[idx.z];
        bool culled = false;
        if (triangleCulling && c0.w > 0.0 && c1.w > 0.0 && c2.w > 0.0) {
            const float det = determinant(float3x3(c0.xyw, c1.xyw, c2.xyw)) * handedness;
            if (!twoSided && det >= 0.0) {
                culled = true;  // back face (or zero area)
            }
            const float3 n0 = c0.xyz / c0.w;
            const float3 n1 = c1.xyz / c1.w;
            const float3 n2 = c2.xyz / c2.w;
            const float2 s0 = (n0.xy * 0.5 + 0.5) * screen;
            const float2 s1 = (n1.xy * 0.5 + 0.5) * screen;
            const float2 s2 = (n2.xy * 0.5 + 0.5) * screen;
            const float2 lo = round(min(s0, min(s1, s2)));
            const float2 hi = round(max(s0, max(s1, s2)));
            if (lo.x == hi.x || lo.y == hi.y) {
                culled = true;
            }
            if (!culled && hizTriangles) {
                const float2 e1 = s1 - s0;
                const float2 e2 = s2 - s0;
                const float area = 0.5 * abs(e1.x * e2.y - e1.y * e2.x);
                if (area > HIZ_TRIANGLE_MIN_AREA) {
                    NdcBox box;
                    box.mn = min(n0, min(n1, n2));
                    box.mx = max(n0, max(n1, n2));
                    box.valid = true;
                    if (hizOccluded(box, g.hiz)) {
                        culled = true;
                        if (!bmIsNull(g.readback)) {
                            bmReadbackAddTrianglesOcclusion(g.readback, 1);
                        }
                    }
                }
            }
        }
        prims[t] = MeshPrim((instanceIndex << TRIANGLE_ID_BITS) | t, culled);
    }
}

[shader("fragment")]
uint fsOpaque(FragIn i) : SV_Target0
{
    return i.triangleId;
}

[shader("fragment")]
uint fsMasked(FragIn i) : SV_Target0
{
    const MeshletInstance mi = bmLoadMeshletInstance(bmLoadMeshletHead(pc.head).instances, i.triangleId >> TRIANGLE_ID_BITS);
    const GPUMaterial m = bmLoadMaterial(bmLoadGlobals(pc.globals).scene.materials, bmMaterialRow(bmLoadGlobals(pc.globals).scene, mi.material_index));
    const uint opacitySlot = m.opacity_tex != 0u ? m.opacity_tex : m.diffuse_tex;
    float alpha = tex[NonUniformResourceIndex(opacitySlot)].Sample(smp[NonUniformResourceIndex(m.sampler_index)], i.uv).a * m.base_color.a;
#ifdef BM_CUSTOM_ALPHA_HOOK
    {
        const GlobalData g = bmLoadGlobals(pc.globals);
        Fragment f;
        f.world_pos = i.worldPos;
        f.view_dir = normalize(g.camera.position - i.worldPos);
        f.uv = i.uv;
        f.uv_ddx = float2(0.0, 0.0);
        f.uv_ddy = float2(0.0, 0.0);
        f.world_pos_ddx = float3(0.0, 0.0, 0.0);
        f.world_pos_ddy = float3(0.0, 0.0, 0.0);
        f.pixel_world_size = 0.0;
        f.normal = i.worldNormal;
        f.geometric_normal = i.worldNormal;
        f.tangent = float3(1.0, 0.0, 0.0);
        f.bitangent = float3(0.0, 0.0, 1.0);
        f.material_index = mi.material_index;
        f.entity_index = mi.entity_index;
        Alpha a;
        a.alpha = alpha;
        bmAlphaHook(a, f, g);
        alpha = a.alpha;
    }
#endif
    if (alpha < m.alpha_cutoff) {
        discard;
    }
    return i.triangleId;
}

#endif
