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
#include "visbuffer.slang"
#include "../../src/shared/globals.inl"

static const float RAY_BIAS_PER_METER = 1.0e-4;
static const float SHADOW_RAY_MAX_T = 1.0e4;

float shadowRayMaxT(GlobalData g)
{
    return g.shadow_max_t > 0.0 ? g.shadow_max_t : SHADOW_RAY_MAX_T;
}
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

bool rtCandidateBlocks(GlobalData g, uint meshIndex, uint instanceIndex, uint primitive, float2 bary,
                       float4x3 o2w, bool skipTransmissive = false)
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

bool rtAlphaAllows(GlobalData g, GPUMaterial m, float3 worldPos, float3 worldNormal, float2 uv,
                   uint materialIndex, uint entityIndex)
{
    const uint slot = m.opacity_tex != 0u ? m.opacity_tex : m.diffuse_tex;
    float alpha = tex[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(m.sampler_index)], uv, RT_ALPHA_MIP).a * m.base_color.a;
#ifdef BM_CUSTOM_ALPHA_HOOK
    Fragment f;
    f.world_pos = worldPos;
    f.view_dir = normalize(g.camera.position - worldPos);
    f.uv = uv;
    f.uv_ddx = float2(0.0, 0.0);
    f.uv_ddy = float2(0.0, 0.0);
    f.world_pos_ddx = float3(0.0, 0.0, 0.0);
    f.world_pos_ddy = float3(0.0, 0.0, 0.0);
    f.pixel_world_size = 0.0;
    f.normal = worldNormal;
    f.geometric_normal = worldNormal;
    f.tangent = float3(1.0, 0.0, 0.0);
    f.bitangent = float3(0.0, 0.0, 1.0);
    f.material_index = materialIndex;
    f.entity_index = entityIndex;
    Alpha a;
    a.alpha = alpha;
    bmAlphaHook(a, f, g);
    alpha = a.alpha;
#endif
    return alpha >= m.alpha_cutoff;
}

bool rtCandidateBlocks(GlobalData g, uint meshIndex, uint instanceIndex, uint primitive, float2 bary,
                       float4x3 o2w, bool skipTransmissive = false)
{
    const GPUMesh mesh = bmLoadMesh(g.scene.meshes, meshIndex);
    const RtInstance inst = !bmIsNull(g.rt_instances) && instanceIndex < g.rt_instance_count
                                ? bmLoadRtInstance(g.rt_instances, instanceIndex)
                                : RtInstance(meshIndex, 0u, MESH_INSTANCE_MATERIAL_USE_MESH, 0u);
    const uint resolvedMaterial = inst.material_index != MESH_INSTANCE_MATERIAL_USE_MESH ? inst.material_index : mesh.material_index;
    const GPUMaterial m = bmLoadMaterial(g.scene.materials, bmMaterialRow(g.scene, resolvedMaterial));
    if (skipTransmissive && rtMaterialIsTransmissive(m)) {
        return false;
    }
#ifndef BM_CUSTOM_ALPHA_HOOK
    if ((m.flags & MATERIAL_FLAG_ALPHA_DISCARD) == 0u || bmIsNull(mesh.uvs)) {
        return true;
    }
#endif
    const uint i0 = bmLoadUint(mesh.primitive_indices, 3 * primitive + 0);
    const uint i1 = bmLoadUint(mesh.primitive_indices, 3 * primitive + 1);
    const uint i2 = bmLoadUint(mesh.primitive_indices, 3 * primitive + 2);
    const float2 uv = bmIsNull(mesh.uvs)
                          ? float2(0.0, 0.0)
                          : bmLoadFloat2(mesh.uvs, i0) * (1.0 - bary.x - bary.y) + bmLoadFloat2(mesh.uvs, i1) * bary.x +
                                bmLoadFloat2(mesh.uvs, i2) * bary.y;
    BMRef dynVerts = dynSkinVerts(g, inst.entity_index);
    const float3 p0 = mul(float4(!bmIsNull(dynVerts) ? bmLoadFloat3(dynVerts, i0 * 2u) : bmLoadFloat3(mesh.positions, i0), 1.0), o2w);
    const float3 p1 = mul(float4(!bmIsNull(dynVerts) ? bmLoadFloat3(dynVerts, i1 * 2u) : bmLoadFloat3(mesh.positions, i1), 1.0), o2w);
    const float3 p2 = mul(float4(!bmIsNull(dynVerts) ? bmLoadFloat3(dynVerts, i2 * 2u) : bmLoadFloat3(mesh.positions, i2), 1.0), o2w);
    const float w0 = 1.0 - bary.x - bary.y;
    const float3 worldPos = p0 * w0 + p1 * bary.x + p2 * bary.y;
    float3 worldNormal = normalize(cross(p1 - p0, p2 - p0));
    if (!bmIsNull(dynVerts)) {
        const float3 n = bmLoadFloat3(dynVerts, i0 * 2u + 1u) * w0 + bmLoadFloat3(dynVerts, i1 * 2u + 1u) * bary.x +
                         bmLoadFloat3(dynVerts, i2 * 2u + 1u) * bary.y;
        worldNormal = mul(float4(n, 0.0), o2w);
    } else if (!bmIsNull(mesh.normals)) {
        const float3 n = bmLoadFloat3(mesh.normals, i0) * w0 + bmLoadFloat3(mesh.normals, i1) * bary.x +
                         bmLoadFloat3(mesh.normals, i2) * bary.y;
        worldNormal = mul(float4(n, 0.0), o2w);
    }
    worldNormal = dot(worldNormal, worldNormal) > 1.0e-12 ? normalize(worldNormal) : normalize(cross(p1 - p0, p2 - p0));
    return rtAlphaAllows(g, m, worldPos, worldNormal, uv, resolvedMaterial, inst.entity_index);
}

bool rayShadowHit(GlobalData g, float3 origin, float3 dir, float tMax, float3 normal, out float hitT)
{
    const float bias = g.shadow_bias + RAY_BIAS_PER_METER * length(origin - g.camera.position);
    RayDesc ray;
    ray.Origin = origin + normal * bias + dir * bias;
    ray.TMin = 0.0;
    ray.Direction = dir;
    ray.TMax = tMax;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
    q.TraceRayInline(sceneTlas[g.frame_index & 1u], RAY_FLAG_NONE, RT_MASK_SHADOW, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (rtCandidateBlocks(g, q.CandidateInstanceID(), q.CandidateInstanceIndex(), q.CandidatePrimitiveIndex(),
                                  q.CandidateTriangleBarycentrics(), q.CandidateObjectToWorld4x3(),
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
    return rayShadow(g, worldPos, L, shadowRayMaxT(g), Ng);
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
                const uint instanceIndex = q.CandidateInstanceIndex();
                const GPUMesh mesh = bmLoadMesh(g.scene.meshes, meshIndex);
                const RtInstance inst = !bmIsNull(g.rt_instances) && instanceIndex < g.rt_instance_count
                                            ? bmLoadRtInstance(g.rt_instances, instanceIndex)
                                            : RtInstance(meshIndex, 0u, MESH_INSTANCE_MATERIAL_USE_MESH, 0u);
                const uint resolvedMaterial = inst.material_index != MESH_INSTANCE_MATERIAL_USE_MESH ? inst.material_index : mesh.material_index;
                const GPUMaterial m = bmLoadMaterial(g.scene.materials, bmMaterialRow(g.scene, resolvedMaterial));
                const bool transmissive = rtMaterialIsTransmissive(m);
                if (transmissive) {
                    q.CommitNonOpaqueTriangleHit();
                } else if (rtCandidateBlocks(g, meshIndex, instanceIndex, q.CandidatePrimitiveIndex(),
                                             q.CandidateTriangleBarycentrics(), q.CandidateObjectToWorld4x3())) {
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
