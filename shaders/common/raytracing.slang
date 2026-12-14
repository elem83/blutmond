#pragma once
// Ray-query shadow rays against the scene TLAS (bindless set binding 3, see src/render/rt_scene.hpp).
//
//   rayShadow(g, origin, dir, tMax, Ng)   true when something blocks the segment. origin is the shaded SURFACE point (not yet
//                                         offset), Ng its geometric normal facing the viewer; the offset is applied here.
//   rayShadowHit(..., out hitT)           the same, additionally the distance of the blocking hit along `dir` (any accepted hit: the first
//                                         one the traversal finds, not necessarily the nearest) for the soft shadow penumbra estimate.
//   sunShadowed(g, worldPos, Ng, L)       the HARD sun shadow of a pixel (one ray towards the sun centre): the --hard-shadows path of the
//                                         shading pass. The soft shadows are traced by shadow_sun.slang.
//   rayShadowTransmittance(g, origin, dir, tMax, Ng, maxLayers)
//                                         the COLOURED transmittance of the same segment: walks the candidate
//                                         loop through transmissive geometry, tinting by base colour x Beer-Lambert over the segment,
//                                         and returns (0, 0, 0) at the first opaque blocker. No Fresnel: a shadow ray is an
//                                         irradiance path, not a view path.
//
// The TLAS holds LOD 0 of every mesh group (one instance per entity). Instance custom index = GPUMesh index (group * MAX_LODS),
// so a candidate hit of an ALPHA-MASKED mesh finds its uvs / primitive indices / material through g.scene.meshes: opaque
// geometry never reaches the candidate loop (the BLAS geometry is flagged OPAQUE), only masked geometry does.
//
// Ray-origin offset: the origin is moved along the geometric normal AND towards the light by
// shadow_bias + RAY_BIAS_PER_METER x distance(origin, camera) (float precision of the reconstructed position degrades with the
// distance to the camera / world origin); t_min is 0. Triangle face culling is off (instance flag), so thin single sided walls
// block the sun from either side.
//
// Structure of the candidate loop after rayquery_shadow_path in Timberdoodle (src/shader_lib/raytracing.hlsl), Copyright 2023
// Patrick Ahrens, Matej Sakmary, Apache License 2.0 (Timberdoodle LICENSE). Rewritten for Slang / this engine's GPUMesh
// layout; fixes: the opacity result gates CommitNonOpaqueTriangleHit exactly once, barycentrics follow the HLSL convention.
#include "bindless.slang"
#include "../../src/shared/globals.inl"

static const float RAY_BIAS_PER_METER = 1.0e-4;
static const float SHADOW_RAY_MAX_T = 1.0e4;
static const float RT_ALPHA_MIP = 1.0;

#if defined(BLUTMOND_RASTER)

bool rtMaterialIsTransmissive(const GPUMaterial m)
{
    return m.transmission > 0.0 || m.volume_thickness > 0.0;
}

float3 rtGlassTint(const GPUMaterial m)
{
    const float scale = m.transmission > 0.0 ? m.transmission : 1.0;
    return m.base_color.rgb * scale;
}

bool rtCandidateBlocks(GlobalData g, uint meshIndex, uint primitive, float2 bary, bool skipTransmissive = false)
{
    return true;
}

bool rayShadowHit(GlobalData g, float3 origin, float3 dir, float tMax, float3 normal, out float hitT)
{
    hitT = 0.0;
    return false;
}

bool rayShadow(GlobalData g, float3 origin, float3 dir, float tMax, float3 normal)
{
    return false;
}

bool sunShadowed(GlobalData g, float3 worldPos, float3 Ng, float3 L)
{
    return false;
}

float3 rayShadowTransmittance(GlobalData g, float3 origin, float3 dir, float tMax, float3 normal, uint maxLayers,
                              uint mask = RT_MASK_SHADOW)
{
    return float3(1.0);
}

#else

[[vk::binding(3, 0)]] RaytracingAccelerationStructure sceneTlas[2];

bool rtMaterialIsTransmissive(const GPUMaterial m)
{
    return m.transmission > 0.0 || m.volume_thickness > 0.0;
}

float3 rtGlassTint(const GPUMaterial m)
{
    const float scale = m.transmission > 0.0 ? m.transmission : 1.0;
    return m.base_color.rgb * scale;
}

bool rtCandidateBlocks(GlobalData g, uint meshIndex, uint primitive, float2 bary, bool skipTransmissive = false)
{
    const GPUMesh mesh = bmLoadMesh(g.scene.meshes, meshIndex);
    const GPUMaterial m = bmLoadMaterial(g.scene.materials, bmMaterialRow(g.scene, mesh.material_index));
    if (skipTransmissive && rtMaterialIsTransmissive(m)) {
        return false;
    }
    if ((m.flags & MATERIAL_FLAG_ALPHA_DISCARD) == 0u || bmIsNull(mesh.uvs)) {
        return true;
    }
    const uint i0 = bmLoadUint(mesh.primitive_indices, 3 * primitive + 0);
    const uint i1 = bmLoadUint(mesh.primitive_indices, 3 * primitive + 1);
    const uint i2 = bmLoadUint(mesh.primitive_indices, 3 * primitive + 2);
    // HLSL barycentrics: (b1, b2) are the weights of vertices 1 and 2.
    const float2 uv = bmLoadFloat2(mesh.uvs, i0) * (1.0 - bary.x - bary.y) + bmLoadFloat2(mesh.uvs, i1) * bary.x + bmLoadFloat2(mesh.uvs, i2) * bary.y;
    const uint slot = m.opacity_tex != 0u ? m.opacity_tex : m.diffuse_tex;
    const float alpha = tex[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(m.sampler_index)], uv, RT_ALPHA_MIP).a * m.base_color.a;
    return alpha >= m.alpha_cutoff;
}

bool rayShadowHit(GlobalData g, float3 origin, float3 dir, float tMax, float3 normal, out float hitT)
{
    const float bias = g.shadow_bias + RAY_BIAS_PER_METER * length(origin - g.camera.position);
    RayDesc ray;
    ray.Origin = origin + normal * bias + dir * bias;
    ray.TMin = 0.0;
    ray.Direction = dir;
    ray.TMax = tMax;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(sceneTlas[g.frame_index & 1u], RAY_FLAG_NONE, RT_MASK_SHADOW, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (rtCandidateBlocks(g, q.CandidateInstanceID(), q.CandidatePrimitiveIndex(),
                                  q.CandidateTriangleBarycentrics(),
                                  (g.shading_flags & SHADE_FLAG_TRANSPARENT_SHADOWS) != 0u)) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    const bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    hitT = hit ? q.CommittedRayT() : 0.0;
    return hit;
}

bool rayShadow(GlobalData g, float3 origin, float3 dir, float tMax, float3 normal)
{
    float hitT;
    return rayShadowHit(g, origin, dir, tMax, normal, hitT);
}

bool sunShadowed(GlobalData g, float3 worldPos, float3 Ng, float3 L)
{
    return rayShadow(g, worldPos, L, SHADOW_RAY_MAX_T, Ng);
}

float3 rayShadowTransmittance(GlobalData g, float3 origin, float3 dir, float tMax, float3 normal, uint maxLayers,
                              uint mask = RT_MASK_SHADOW)
{
    const float bias = g.shadow_bias + RAY_BIAS_PER_METER * length(origin - g.camera.position);
    float3 t = float3(1.0);
    // Never start exactly on the shaded triangle: same offset rule as rayShadowHit.
    float3 o = origin + normal * bias + dir * bias;
    float remaining = tMax - 2.0 * bias;
    uint layers = 0u;
    for (; remaining > 0.0; ++layers) {
        RayDesc ray;
        ray.Origin = o;
        ray.TMin = 0.0;
        ray.Direction = dir;
        ray.TMax = remaining;
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(sceneTlas[g.frame_index & 1u], RAY_FLAG_NONE, mask, ray);
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                const uint meshIndex = q.CandidateInstanceID();
                const GPUMaterial m = bmLoadMaterial(g.scene.materials, bmMaterialRow(g.scene, bmLoadMesh(g.scene.meshes, meshIndex).material_index));
                const bool transmissive = rtMaterialIsTransmissive(m);
                if (transmissive) {
                    q.CommitNonOpaqueTriangleHit();
                } else if (rtCandidateBlocks(g, meshIndex, q.CandidatePrimitiveIndex(),
                                             q.CandidateTriangleBarycentrics())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            }
        }
        const bool blocked = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
        if (!blocked) {
            return t;
        }
        if (layers >= maxLayers) {
            return float3(0.0);
        }
        const uint meshIndex = q.CommittedInstanceID();
        const GPUMaterial m = bmLoadMaterial(g.scene.materials, bmMaterialRow(g.scene, bmLoadMesh(g.scene.meshes, meshIndex).material_index));
        const bool transmissive = rtMaterialIsTransmissive(m);
        if (!transmissive) {
            return float3(0.0);
        }
        const uint entryMesh = meshIndex;
        const float entryT = q.CommittedRayT();
        float segment = 0.0;
        float advance = entryT;
        {
            const float probeOffset = 2.0 * bias;
            RayDesc probe;
            probe.Origin = o + dir * (entryT + probeOffset);
            probe.TMin = 0.0;
            probe.Direction = dir;
            probe.TMax = max(remaining - entryT - probeOffset, 0.0);
            RayQuery<RAY_FLAG_NONE> pq;
            pq.TraceRayInline(sceneTlas[g.frame_index & 1u], RAY_FLAG_NONE, mask, probe);
            while (pq.Proceed()) {
                if (pq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                    pq.CommitNonOpaqueTriangleHit();
                }
            }
            if (pq.CommittedStatus() == COMMITTED_TRIANGLE_HIT && pq.CommittedInstanceID() == entryMesh) {
                segment = pq.CommittedRayT() + probeOffset;
                advance = entryT + segment;
            } else {
                segment = max(m.volume_thickness, 0.0);
            }
        }
        const float3 tint = rtGlassTint(m);
        float3 absorbed = tint;
        if (m.attenuation_distance > 0.0 && segment > 0.0) {
            absorbed *= pow(max(m.attenuation_color, float3(1.0e-4)), segment / max(m.attenuation_distance, 1.0e-4));
        }
        t *= absorbed;
        if (max(t.x, max(t.y, t.z)) < 1.0e-3) {
            return float3(0.0);
        }
        o = o + dir * (advance + 2.0 * bias);
        remaining -= advance + 2.0 * bias;
    }
    return t;
}

#endif
