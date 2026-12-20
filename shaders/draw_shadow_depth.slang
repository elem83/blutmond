#include "common/buffer_heap.slang"
#include "common/visbuffer.slang"
#include "common/bindless.slang"
#include "../src/shared/csm.inl"

[[vk::push_constant]] CsmDrawPush pc;

#if defined(BLUTMOND_RASTER)
struct MeshVertex {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    uint triangleId : TEXCOORD1;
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
    const uint listIndex = instanceId;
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
    const float3 localPos = morphedPosition(g, mesh, mi.entity_index, vi);
    float3 world = skinBase != INVALID_SKIN ? skinPoint(g, mesh, mi.entity_index, skinBase, vi, localPos)
                                            : transformPoint(bmLoadTransform(g.scene.entity_transforms, mi.entity_index), localPos);
    float3 normal = !bmIsNull(mesh.normals)
                        ? (skinBase != INVALID_SKIN
                               ? skinNormal(g, mesh, skinBase, vi, morphedNormal(g, mesh, mi.entity_index, vi))
                               : normalize(transformNormal(bmLoadTransform(g.scene.entity_transforms, mi.entity_index), morphedNormal(g, mesh, mi.entity_index, vi))))
                        : float3(0.0, 1.0, 0.0);
    const float2 uv = !bmIsNull(mesh.uvs) ? bmLoadFloat2(mesh.uvs, vi) : float2(0.0, 0.0);
    bmVertexHook(world, localPos, normal, uv, mi.material_index, mi.entity_index, g);
    outv.position = mul(bmLoadCsmViewProj(pc.csm, pc.cascade), float4(world, 1.0));
    outv.uv = uv;
    outv.triangleId = (instanceIndex << TRIANGLE_ID_BITS) | triangle;
    return outv;
}

[shader("fragment")]
void fsOpaque()
{
}

[shader("fragment")]
void fsMasked(float4 pos : SV_Position, float2 uv : TEXCOORD0, uint triangleId : TEXCOORD1)
{
    const MeshletInstance mi = bmLoadMeshletInstance(bmLoadMeshletHead(pc.head).instances, triangleId >> TRIANGLE_ID_BITS);
    const GPUMaterial m = bmLoadMaterial(bmLoadGlobals(pc.globals).scene.materials, bmMaterialRow(bmLoadGlobals(pc.globals).scene, mi.material_index));
    const uint opacitySlot = m.opacity_tex != 0u ? m.opacity_tex : m.diffuse_tex;
    const float alpha = tex[NonUniformResourceIndex(opacitySlot)].Sample(smp[NonUniformResourceIndex(m.sampler_index)], uv).a * m.base_color.a;
    if (alpha < m.alpha_cutoff) {
        discard;
    }
}

#else
struct MeshVertex {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

struct MeshPrim {
    uint triangleId : SV_PrimitiveID;
    bool cull : SV_CullPrimitive;
};

struct FragIn {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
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
    const uint listIndex = groupId.x + groupId.y * DRAW_LIST_WIDTH;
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
    const bool hasUvs = !bmIsNull(mesh.uvs);
    const bool hasNormals = !bmIsNull(mesh.normals);
    const float4x4 viewProj = bmLoadCsmViewProj(pc.csm, pc.cascade);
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
        verts[v] = MeshVertex(mul(viewProj, float4(world, 1.0)), uv);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint t = lane; t < ml.triangle_count; t += 32) {
        const uint3 idx = loadTriangleIndices(mesh, ml, t);
        tris[t] = idx;
        prims[t] = MeshPrim((instanceIndex << TRIANGLE_ID_BITS) | t, false);
    }
}

[shader("fragment")]
void fsOpaque(FragIn i)
{
}

[shader("fragment")]
void fsMasked(FragIn i)
{
    const MeshletInstance mi = bmLoadMeshletInstance(bmLoadMeshletHead(pc.head).instances, i.triangleId >> TRIANGLE_ID_BITS);
    const GPUMaterial m = bmLoadMaterial(bmLoadGlobals(pc.globals).scene.materials, bmMaterialRow(bmLoadGlobals(pc.globals).scene, mi.material_index));
    const uint opacitySlot = m.opacity_tex != 0u ? m.opacity_tex : m.diffuse_tex;
    const float alpha = tex[NonUniformResourceIndex(opacitySlot)].Sample(smp[NonUniformResourceIndex(m.sampler_index)], i.uv).a * m.base_color.a;
    if (alpha < m.alpha_cutoff) {
        discard;
    }
}

#endif
