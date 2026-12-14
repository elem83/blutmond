#include "common/buffer_heap.slang"
#include "common/visbuffer.slang"
#include "../src/shared/skinjob.inl"

struct SkinPush {
    BM_REF(GlobalData) globals;
    BM_PTR(SkinJob) jobs;
};

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<SkinPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] SkinPush pc;
#endif

float3 inverseAffinePoint(Transform3x4 xf, float3 p)
{
    const float3 r0 = xf.row[0].xyz;
    const float3 r1 = xf.row[1].xyz;
    const float3 r2 = xf.row[2].xyz;
    const float3 t = float3(xf.row[0].w, xf.row[1].w, xf.row[2].w);
    const float3 c0 = cross(r1, r2);
    const float3 c1 = cross(r2, r0);
    const float3 c2 = cross(r0, r1);
    const float det = dot(r0, c0);
    if (abs(det) < 1e-20)
    {
        return p;
    }
    const float3 d = p - t;
    const float3 invRow0 = float3(c0.x, c1.x, c2.x) / det;
    const float3 invRow1 = float3(c0.y, c1.y, c2.y) / det;
    const float3 invRow2 = float3(c0.z, c1.z, c2.z) / det;
    return float3(dot(invRow0, d), dot(invRow1, d), dot(invRow2, d));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void skinMain(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    SkinJob job = pc.jobs[gid.x];
    const uint vi = gid.y * 64u + tid.x;
    if (vi >= job.vertex_count)
    {
        return;
    }
    GlobalData g = bmLoadGlobals(pc.globals);
    const GPUMesh mesh = bmLoadMesh(g.scene.meshes, job.mesh_index);
    const float3 localPos = morphedPosition(g, mesh, job.entity_index, vi);
    float3 pos = localPos;
    float3 nrm = mesh.normals != nullptr ? morphedNormal(g, mesh, job.entity_index, vi) : float3(0.0, 0.0, 1.0);
    const uint skinBase = skinPaletteBase(g, mesh, job.entity_index);
    if (skinBase != INVALID_SKIN)
    {
        const float3 world = skinPoint(g, mesh, job.entity_index, skinBase, vi, localPos);
        const Transform3x4 xf = bmLoadTransform(g.scene.entity_transforms, job.entity_index);
        pos = inverseAffinePoint(xf, world);
        if (mesh.normals != nullptr)
        {
            const float3 worldNrm = skinNormal(g, mesh, skinBase, vi, nrm);
            const float3 r0 = xf.row[0].xyz;
            const float3 r1 = xf.row[1].xyz;
            const float3 r2 = xf.row[2].xyz;
            const float3 c0 = cross(r1, r2);
            const float3 c1 = cross(r2, r0);
            const float3 c2 = cross(r0, r1);
            const float det = dot(r0, c0);
            if (abs(det) > 1e-20)
            {
                const float3 invRow0 = float3(c0.x, c1.x, c2.x) / det;
                const float3 invRow1 = float3(c0.y, c1.y, c2.y) / det;
                const float3 invRow2 = float3(c0.z, c1.z, c2.z) / det;
                nrm = float3(dot(invRow0, worldNrm), dot(invRow1, worldNrm), dot(invRow2, worldNrm));
            }
        }
    }
    const float len = length(nrm);
    job.verts[vi * 2u] = pos;
    job.verts[vi * 2u + 1u] = len > 1e-12 ? nrm / len : float3(0.0, 0.0, 1.0);
}
