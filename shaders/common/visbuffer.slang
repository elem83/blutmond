#pragma once
#include "globals.slang"
#include "../../src/shared/visbuffer.inl"

uint3 loadTriangleIndices(GPUMesh mesh, Meshlet ml, uint t)
{
    const uint byteBase = ml.micro_indices_offset + t * 3u;
    uint3 idx;
    [ForceUnroll]
    for (uint k = 0; k < 3; ++k) {
        const uint byteIndex = byteBase + k;
        const uint word = bmLoadUint(mesh.micro_indices, byteIndex >> 2);
        idx[k] = (word >> ((byteIndex & 3u) * 8u)) & 0xFFu;
    }
    return idx;
}

float transformHandedness(Transform3x4 xf)
{
    const float d = dot(cross(xf.row[0].xyz, xf.row[1].xyz), xf.row[2].xyz);
    return d < 0.0 ? -1.0 : 1.0;
}

uint skinPaletteBase(GlobalData g, GPUMesh mesh, uint entity)
{
    if (bmIsNull(mesh.joints) || bmIsNull(mesh.weights) || bmIsNull(g.scene.joint_matrices) ||
        bmIsNull(g.scene.entity_skins))
    {
        return INVALID_SKIN;
    }
    return bmLoadUint(g.scene.entity_skins, entity);
}

float3 morphedPositionAt(GlobalData g, GPUMesh mesh, uint entity, uint vi, uint weightOffset)
{
    if (!bmIsNull(mesh.joints)) { vi = min(vi, mesh.vertex_count - 1u); }
    float3 p = bmLoadFloat3(mesh.positions, vi);
    if (!bmIsNull(mesh.morph_positions) && !bmIsNull(g.scene.morph_weights) && g.scene.morph_stride != 0u)
    {
        const uint targets = min(mesh.morph_count, g.scene.morph_stride);
        for (uint t = 0; t < targets; ++t)
        {
            const float w = bmLoadFloat(g.scene.morph_weights, entity * g.scene.morph_stride * 2u + weightOffset + t);
            if (w != 0.0)
            {
                p += w * bmLoadFloat3(mesh.morph_positions, t * mesh.vertex_count + vi);
            }
        }
    }
    return p;
}

float3 morphedNormalAt(GlobalData g, GPUMesh mesh, uint entity, uint vi, uint weightOffset)
{
    if (!bmIsNull(mesh.joints)) { vi = min(vi, mesh.vertex_count - 1u); }
    float3 n = bmLoadFloat3(mesh.normals, vi);
    if (!bmIsNull(mesh.morph_normals) && !bmIsNull(g.scene.morph_weights) && g.scene.morph_stride != 0u)
    {
        const uint targets = min(mesh.morph_count, g.scene.morph_stride);
        for (uint t = 0; t < targets; ++t)
        {
            const float w = bmLoadFloat(g.scene.morph_weights, entity * g.scene.morph_stride * 2u + weightOffset + t);
            if (w != 0.0)
            {
                n += w * bmLoadFloat3(mesh.morph_normals, t * mesh.vertex_count + vi);
            }
        }
        const float len = length(n);
        n = len > 1e-12 ? n / len : n;
    }
    return n;
}

float3 morphedPosition(GlobalData g, GPUMesh mesh, uint entity, uint vi)
{
    return morphedPositionAt(g, mesh, entity, vi, 0u);
}

float3 morphedPositionPrev(GlobalData g, GPUMesh mesh, uint entity, uint vi)
{
    return morphedPositionAt(g, mesh, entity, vi, g.scene.morph_stride);
}

float3 morphedNormal(GlobalData g, GPUMesh mesh, uint entity, uint vi)
{
    return morphedNormalAt(g, mesh, entity, vi, 0u);
}

float3 skinPoint(GlobalData g, GPUMesh mesh, uint entity, uint paletteBase, uint vi, float3 localPos)
{
    float3 result = float3(0.0, 0.0, 0.0);
    [unroll]
    for (uint k = 0; k < 8; ++k)
    {
        const uint setIndex = k >> 2;
        const uint4 joints = bmLoadUint4(mesh.joints, vi * 2u + setIndex);
        const float4 weights = bmLoadFloat4(mesh.weights, vi * 2u + setIndex);
        const float w = weights[k & 3u];
        if (w > 0.0)
        {
            result += w * transformPoint(bmLoadTransform(g.scene.joint_matrices, min(paletteBase + joints[k & 3u], 2u * g.scene.joint_stride - 1u)), localPos);
        }
    }
    return result;
}

BMRef dynSkinVerts(GlobalData g, uint entity)
{
    if (bmIsNull(g.scene.entity_skin_offsets))
    {
        return BMRef(0xFFFFFFFFu, 0u);
    }
    const uint slot = bmLoadUint(g.scene.entity_skin_offsets, entity);
    return BMRef(slot, 0u);
}

float3 transformNormal(Transform3x4 xf, float3 n)
{
    const float3 a0 = xf.row[0].xyz;
    const float3 a1 = xf.row[1].xyz;
    const float3 a2 = xf.row[2].xyz;
    const float3 r = float3(dot(cross(a1, a2), n), dot(cross(a2, a0), n), dot(cross(a0, a1), n));
    return r * transformHandedness(xf);
}

float3 skinNormal(GlobalData g, GPUMesh mesh, uint paletteBase, uint vi, float3 localNormal)
{
    float3 result = float3(0.0, 0.0, 0.0);
    [unroll]
    for (uint k = 0; k < 8; ++k)
    {
        const uint setIndex = k >> 2;
        const uint4 joints = bmLoadUint4(mesh.joints, vi * 2u + setIndex);
        const float4 weights = bmLoadFloat4(mesh.weights, vi * 2u + setIndex);
        const float w = weights[k & 3u];
        if (w > 0.0)
        {
            result += w * transformNormal(bmLoadTransform(g.scene.joint_matrices, min(paletteBase + joints[k & 3u], 2u * g.scene.joint_stride - 1u)), localNormal);
        }
    }
    const float len = length(result);
    return len > 1e-12 ? result / len : localNormal;
}

// Artist vertex-shader hook (project shaders, shader_type spatial). The generated wrapper
// defines BM_CUSTOM_VERTEX_HOOK and supplies the definition after including the pass shader.
#ifdef BM_CUSTOM_ALPHA_HOOK
void bmAlphaHook(inout Alpha a, Fragment f, GlobalData g);
#endif

#ifdef BM_CUSTOM_VERTEX_HOOK
void bmVertexHook(inout float3 worldPos, float3 localPos, inout float3 normal, float2 uv,
                  uint materialIndex, uint entityIndex, GlobalData g);
void bmVertexHookPrev(inout float3 worldPos, float3 localPos, float2 uv,
                      uint materialIndex, uint entityIndex, GlobalData g);
#else
void bmVertexHook(inout float3 worldPos, float3 localPos, inout float3 normal, float2 uv,
                  uint materialIndex, uint entityIndex, GlobalData g)
{
}
void bmVertexHookPrev(inout float3 worldPos, float3 localPos, float2 uv,
                      uint materialIndex, uint entityIndex, GlobalData g)
{
}
#endif

float3 clipBarycentrics(float4 c0, float4 c1, float4 c2, float2 ndc)
{
    const float3 p0 = c0.xyw;
    const float3 p1 = c1.xyw;
    const float3 p2 = c2.xyw;
    const float3 q = float3(ndc, 1.0);
    // rows of the inverse (up to the common 1 / det): cross products of the other two columns
    const float3 a = float3(dot(cross(p1, p2), q), dot(cross(p2, p0), q), dot(cross(p0, p1), q));
    return a / (a.x + a.y + a.z);
}

// Everything a pass needs to know about one visible triangle.
struct VisTriangle {
    float3 worldPos[3];
    float3 prevWorldPos[3];
    float4 clip[3];
    float3 normal[3];   // world space, normalised (geometric normal when the mesh has none)
    float2 uv[3];       // 0 when the mesh has no uvs
    float4 color[3];
    float3 geoNormal;   // world space, normalised, facing like the winding (front face)
    uint material;
    uint entity;
    uint meshletInstance;
    bool moved;
    bool teleport;
};

VisTriangle loadVisTriangle(GlobalData g, BMRef head, uint triangleId, bool needUvs = true)
{
    VisTriangle r;
    const uint instanceIndex = triangleId >> TRIANGLE_ID_BITS;
    const uint tri = triangleId & TRIANGLE_ID_MASK;
    const MeshletInstance mi = bmLoadMeshletInstance(bmLoadMeshletHead(head).instances, instanceIndex);
    const GPUMesh mesh = bmLoadMesh(g.scene.meshes, mi.mesh_index);
    const Meshlet ml = bmLoadMeshlet(mesh.meshlets, mi.meshlet_index);
    const Transform3x4 xf = bmLoadTransform(g.scene.entity_transforms, mi.entity_index);
    const uint instanceFlags = !bmIsNull(g.scene.instance_flags) ? bmLoadUint(g.scene.instance_flags, mi.entity_index) : 0u;
    const bool moved = (instanceFlags & MESH_INSTANCE_FLAG_MOVED) != 0u;
    const bool teleport = (instanceFlags & MESH_INSTANCE_FLAG_TELEPORT) != 0u;
    const Transform3x4 prevXf = (moved || teleport) && !bmIsNull(g.scene.entity_prev_transforms)
                                    ? bmLoadTransform(g.scene.entity_prev_transforms, mi.entity_index)
                                    : xf;
    const uint3 local = loadTriangleIndices(mesh, ml, tri);
    r.material = mi.material_index;
    r.entity = mi.entity_index;
    r.meshletInstance = instanceIndex;
    r.moved = moved;
    r.teleport = teleport;
    const bool hasNormals = !bmIsNull(mesh.normals);
    const bool hasUvs = needUvs && !bmIsNull(mesh.uvs);
    const bool hasColors = !bmIsNull(mesh.colors);
    const uint skinBase = skinPaletteBase(g, mesh, mi.entity_index);
    for (uint k = 0; k < 3; ++k) {
        const uint vi = bmLoadUint(mesh.indirect_vertices, ml.indirect_vertex_offset + local[k]);
        const float3 localPos = morphedPosition(g, mesh, mi.entity_index, vi);
        const float2 vertexUv = !bmIsNull(mesh.uvs) ? bmLoadFloat2(mesh.uvs, vi) : float2(0.0, 0.0);
        if (skinBase != INVALID_SKIN) {
            r.worldPos[k] = skinPoint(g, mesh, mi.entity_index, skinBase, vi, localPos);
            const uint prevBase = g.scene.joint_stride != 0u ? skinBase + g.scene.joint_stride : skinBase;
            r.prevWorldPos[k] = g.scene.joint_stride != 0u
                                    ? skinPoint(g, mesh, mi.entity_index, prevBase, vi,
                                                morphedPositionPrev(g, mesh, mi.entity_index, vi))
                                    : r.worldPos[k];
            r.normal[k] = hasNormals ? skinNormal(g, mesh, skinBase, vi, morphedNormal(g, mesh, mi.entity_index, vi))
                                     : float3(0.0, 1.0, 0.0);
        } else {
            r.worldPos[k] = transformPoint(xf, localPos);
            r.prevWorldPos[k] = moved || teleport
                                    ? transformPoint(prevXf, morphedPositionPrev(g, mesh, mi.entity_index, vi))
                                    : r.worldPos[k];
            r.normal[k] = hasNormals ? normalize(transformNormal(xf, morphedNormal(g, mesh, mi.entity_index, vi)))
                                     : float3(0.0, 1.0, 0.0);
        }
        bmVertexHook(r.worldPos[k], localPos, r.normal[k], vertexUv, mi.material_index, mi.entity_index, g);
        bmVertexHookPrev(r.prevWorldPos[k], localPos, vertexUv, mi.material_index, mi.entity_index, g);
        r.clip[k] = mul(g.camera.view_proj, float4(r.worldPos[k], 1.0));
        r.uv[k] = hasUvs ? vertexUv : float2(0.0, 0.0);
        r.color[k] = hasColors ? bmLoadFloat4(mesh.colors, vi) : float4(1.0, 1.0, 1.0, 1.0);
    }
    r.geoNormal = normalize(cross(r.worldPos[1] - r.worldPos[0], r.worldPos[2] - r.worldPos[0])) * transformHandedness(xf);
    if (!hasNormals) {
        for (uint k = 0; k < 3; ++k) {
            r.normal[k] = r.geoNormal;
        }
    }
    return r;
}
