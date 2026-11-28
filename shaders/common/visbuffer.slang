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
        const uint word = mesh.micro_indices[byteIndex >> 2];
        idx[k] = (word >> ((byteIndex & 3u) * 8u)) & 0xFFu;
    }
    return idx;
}

float transformHandedness(Transform3x4 xf)
{
    const float d = dot(cross(xf.row[0].xyz, xf.row[1].xyz), xf.row[2].xyz);
    return d < 0.0 ? -1.0 : 1.0;
}

float3 transformNormal(Transform3x4 xf, float3 n)
{
    const float3 a0 = xf.row[0].xyz;
    const float3 a1 = xf.row[1].xyz;
    const float3 a2 = xf.row[2].xyz;
    const float3 r = float3(dot(cross(a1, a2), n), dot(cross(a2, a0), n), dot(cross(a0, a1), n));
    return r * transformHandedness(xf);
}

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
    float3 geoNormal;   // world space, normalised, facing like the winding (front face)
    uint material;
    uint entity;
    uint meshletInstance;
    bool moved;
    bool teleport;
};

VisTriangle loadVisTriangle(GlobalData* g, MeshletInstancesHead* head, uint triangleId, bool needUvs = true)
{
    VisTriangle r;
    const uint instanceIndex = triangleId >> TRIANGLE_ID_BITS;
    const uint tri = triangleId & TRIANGLE_ID_MASK;
    const MeshletInstance mi = head->instances[instanceIndex];
    const GPUMesh mesh = g->scene.meshes[mi.mesh_index];
    const Meshlet ml = mesh.meshlets[mi.meshlet_index];
    const Transform3x4 xf = g->scene.entity_transforms[mi.entity_index];
    const uint instanceFlags = g->scene.instance_flags != nullptr ? g->scene.instance_flags[mi.entity_index] : 0u;
    const bool moved = (instanceFlags & MESH_INSTANCE_FLAG_MOVED) != 0u;
    const bool teleport = (instanceFlags & MESH_INSTANCE_FLAG_TELEPORT) != 0u;
    const Transform3x4 prevXf = (moved || teleport) && g->scene.entity_prev_transforms != nullptr
                                    ? g->scene.entity_prev_transforms[mi.entity_index]
                                    : xf;
    const uint3 local = loadTriangleIndices(mesh, ml, tri);
    r.material = mi.material_index;
    r.entity = mi.entity_index;
    r.meshletInstance = instanceIndex;
    r.moved = moved;
    r.teleport = teleport;
    const bool hasNormals = mesh.normals != nullptr;
    const bool hasUvs = needUvs && mesh.uvs != nullptr;
    for (uint k = 0; k < 3; ++k) {
        const uint vi = mesh.indirect_vertices[ml.indirect_vertex_offset + local[k]];
        r.worldPos[k] = transformPoint(xf, mesh.positions[vi]);
        r.prevWorldPos[k] = moved || teleport ? transformPoint(prevXf, mesh.positions[vi]) : r.worldPos[k];
        r.clip[k] = mul(g->camera.view_proj, float4(r.worldPos[k], 1.0));
        r.normal[k] = hasNormals ? normalize(transformNormal(xf, mesh.normals[vi])) : float3(0.0, 1.0, 0.0);
        r.uv[k] = hasUvs ? mesh.uvs[vi] : float2(0.0, 0.0);
    }
    r.geoNormal = normalize(cross(r.worldPos[1] - r.worldPos[0], r.worldPos[2] - r.worldPos[0])) * transformHandedness(xf);
    if (!hasNormals) {
        for (uint k = 0; k < 3; ++k) {
            r.normal[k] = r.geoNormal;
        }
    }
    return r;
}
