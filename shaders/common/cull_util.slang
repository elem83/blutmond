// Shared helpers of the culling passes (cull_meshes, cull_meshlets, write_commands).
#include "../../src/shared/cull.inl"
#include "hiz.slang"
#include "buffer_heap.slang"

struct WorldSphere {
    float3 center;
    float radius;
};

WorldSphere transformSphere(Transform3x4 xf, BoundingSphere s, float radiusScale)
{
    WorldSphere w;
    w.center = transformPoint(xf, s.center);
    w.radius = s.radius * radiusScale;
    return w;
}

bool sphereInFrustum(GlobalData* g, WorldSphere s)
{
    for (uint i = 0; i < 5; ++i) {
        const float4 plane = g->camera.frustum_planes[i];
        if (dot(plane.xyz, s.center) + plane.w < -s.radius) {
            return false;
        }
    }
    return true;
}

bool hizOccludedMesh(GlobalData* g, Transform3x4 xf, Aabb box, uint pass)
{
    if (pass != 1u) {
        return hizOccluded(ndcBoxOfAabb(xf, box, g->camera.view_proj), g->hiz);
    }
    const NdcBox prev = ndcBoxOfAabb(xf, box, g->camera_prev.view_proj);
    const NdcBox cur = ndcBoxOfAabb(xf, box, g->camera.view_proj);
    return hizOccluded(ndcBoxUnion(prev, cur), g->hiz);
}

bool hizOccludedSphere(GlobalData* g, WorldSphere s, uint pass)
{
    const float4x4 view = pass == 1u ? g->camera_prev.view : g->camera.view;
    const float4x4 proj = pass == 1u ? g->camera_prev.proj : g->camera.proj;
    const float3 viewCenter = mul(view, float4(s.center, 1.0)).xyz;  // the view matrix is rigid: the radius is unchanged
    return hizOccluded(ndcBoxOfViewSphere(viewCenter, s.radius, proj), g->hiz);
}

bool statsEnabled(GlobalData* g, uint pass)
{
    return pass == 2u && !bmIsNull(g->readback);
}
