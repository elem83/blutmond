#pragma once
#include "bindless.slang"
#include "brdf.slang"
#include "visbuffer_decode.slang"
#include "raytracing.slang"
#include "sky_analytic.slang"
#include "pgi.slang"
#include "lights.slang"
#include "exposure_math.slang"
#include "../../src/shared/globals.inl"
#include "../../src/shared/cull.inl"

static const uint TRACE_SKY = 1u;
static const uint TRACE_PGI = 2u;
static const uint TRACE_ALPHA = 4u;
static const uint TRACE_SUN_ONLY = 16u;
static const uint TRACE_GI_ONLY = 32u;
static const uint TRACE_NO_AMBIENT = 64u;
static const uint TRACE_MAX_STACK = 8u;
static const uint TRACE_MAX_ITERATIONS = 16u;

struct TraceParams {
    uint max_bounces;
    uint max_transmissive;
    uint shadow_rays;
    uint flags;
    float min_roughness;
    float max_distance;
};

struct TraceResult {
    float3 radiance;
    float hit_distance;
    uint hit_mesh;
    uint events;
};

struct TraceSegment {
    float3 origin;
    float3 dir;
    float3 throughput;
    float3 sigma;
    uint bounces;
    uint transmissive;
    uint inside;
};

float traceLeakGuard(float3 geometricNormal, float3 L)
{
    return smoothstep(0.0, 0.1, dot(geometricNormal, L));
}

float traceSkyScale(GlobalData g)
{
    if (bmIsNull(g.exposure_state)) {
        return 1.0;
    }
    const AutoExposureState state = bmLoadExposureState(g.exposure_state);
    return state.avg_luminance > 0.0 ? skyBackdropScale(state.exposure * g.exposure) : 1.0;
}

float3 traceOneLight(GlobalData g, GpuLight l, float3 P, float3 Ng, float3 N, float3 V, float3 albedo,
                     float roughness, float metalness, float3 coatN, float coatRough, float coatW)
{
    const float3 delta = l.position - P;
    const float dist2 = dot(delta, delta);
    if ((l.flags & LIGHT_FLAG_WINDOWED) != 0u && dist2 > l.radius * l.radius) {
        return float3(0.0, 0.0, 0.0);
    }
    const float dist = sqrt(dist2);
    const float3 L = dist > 0.0 ? delta / dist : float3(0.0, 1.0, 0.0);
    const float cone = lightSpotFactor(l, L);
    if (cone <= 0.0 || dot(N, L) <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    const float guard = traceLeakGuard(Ng, L);
    if (guard <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float visibility = 1.0;
    if ((l.flags & LIGHT_FLAG_NO_SHADOW) == 0u) {
        visibility = rayShadow(g, P, L, dist, Ng) ? 0.0 : 1.0;
    }
    if (visibility <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 result = l.color * (l.intensity * lightFalloff(dist2, l)) * cone * guard * visibility *
           brdfTimesCosine(N, V, L, albedo, roughness, metalness);
    if (coatW > 0.0) {
        const float3 coat = l.color * (l.intensity * lightFalloff(dist2, l)) * cone * guard * visibility *
                            clearcoatDirect(coatN, V, L, coatRough);
        result = lerp(result, coat, coatW);
    }
    return result;
}

float3 tracePunctual(GlobalData g, float3 P, float3 Ng, float3 N, float3 V, float3 albedo, float roughness,
                     float metalness, float3 coatN, float coatRough, float coatW)
{
    if (bmIsNull(g.lights) || g.light_count == 0u) {
        return float3(0.0, 0.0, 0.0);
    }
    const uint count = min(g.light_count, MAX_LIGHTS);
    const uint3 cell = lightsCellIndexForPoint(mul(g.camera.view, float4(P, 1.0)).xyz, lightCullParams(g));
    float3 total = float3(0.0, 0.0, 0.0);
    [unroll]
    for (uint w = 0u; w < 4u; ++w) {
        uint word = bmLoadUint(g.lights_mask, lightsMaskWordIndex(cell, w));
        while (word != 0u) {
            const uint i = w * 32u + firstbitlow(word);
            word &= word - 1u;
            if (i < count) {
                total += traceOneLight(g, bmLoadLight(g.lights, i), P, Ng, N, V, albedo, roughness, metalness, coatN, coatRough,
                                      coatW);
            }
        }
    }
    return total;
}

float3 traceShadeOpaque(GlobalData g, TraceParams p, SurfaceSample s, TriangleGeometry geo, float3 V)
{
    const float3 N = s.normal;
    const float3 L = g.sun_direction;
    const bool sunOnly = (p.flags & TRACE_SUN_ONLY) != 0u;
    const bool giOnly = (p.flags & TRACE_GI_ONLY) != 0u;
    const bool noAmbient = (p.flags & TRACE_NO_AMBIENT) != 0u;
    const float3 Nc = s.clearcoat_normal;
    const float coatF0 = iorF0(s.ior);
    const float coatW = clearcoatWeight(s.clearcoat, coatF0, dot(Nc, V));
    const float guard = traceLeakGuard(geo.geometricNormal, L);
    float3 radiance = giOnly
                          ? float3(0.0, 0.0, 0.0)
                          : g.sun_color * brdfTimesCosine(N, V, L, s.albedo, s.roughness, s.metalness) * guard;
    float3 sunCoat = float3(0.0, 0.0, 0.0);
    if (coatW > 0.0) {
        sunCoat = g.sun_color * clearcoatDirect(Nc, V, L, s.clearcoat_roughness) * guard;
    }
    if (g.enable_shadows != 0u && p.shadow_rays != 0u && guard > 0.0 && any(radiance > 0.0 || sunCoat > 0.0)) {
        if (rayShadow(g, geo.worldPos, L, SHADOW_RAY_MAX_T, geo.geometricNormal)) {
            radiance = float3(0.0, 0.0, 0.0);
            sunCoat = float3(0.0, 0.0, 0.0);
        }
    }
    if (coatW > 0.0) {
        radiance = lerp(radiance, sunCoat, coatW);
    }
    if (sunOnly) {
        return radiance;
    }
    const float NoV = saturate(dot(N, V));
    const float NoVc = saturate(dot(Nc, V));
    const float3 f0 = specularF0Ior(s.albedo, s.metalness, s.ior);
    const float3 envSpec = envBrdfApprox(f0, s.roughness, NoV);
    const float3 coatEnvSpec = envBrdfApprox(float3(coatF0), s.clearcoat_roughness, NoVc);
    const float3 diffuseColor = s.albedo * (1.0 - s.metalness);
    const float layerAo = saturate(s.ambient_occlusion);
    if (noAmbient) {
        if (giOnly) {
            return float3(0.0, 0.0, 0.0);
        }
    } else if (!bmIsNull(g.pgi) && (p.flags & TRACE_PGI) != 0u) {
        float3 spec;
        float confidence;
        const float3 giDiffuse = pgiSampleRadiance(g, geo.worldPos, geo.geometricNormal, N, V, reflect(-V, N), true,
                                                   true, spec, confidence);
        float3 diffuseTerm = giDiffuse * diffuseColor * (1.0 - envSpec) * layerAo;
        if (coatW > 0.0) {
            diffuseTerm *= clearcoatBaseScale(coatW);
        }
        radiance += diffuseTerm;
        float3 specTerm = spec * envSpec * layerAo;
        if (coatW > 0.0) {
            specTerm = lerp(specTerm * clearcoatBaseScale(coatW), spec * coatEnvSpec, coatW);
        }
        radiance += specTerm;
    } else {
        const float3 R = reflect(-V, N);
        float3 ambDiffuse = ambientRadiance(N, g.ambient, g) * diffuseColor * layerAo;
        if (giOnly) {
            if (coatW > 0.0) {
                ambDiffuse *= clearcoatBaseScale(coatW);
            }
            return ambDiffuse;
        }
        if (coatW > 0.0) {
            ambDiffuse *= clearcoatBaseScale(coatW);
        }
        radiance += ambDiffuse * (1.0 - envSpec);
        float3 specTerm = ambientRadiance(R, g.ambient, g) * envSpec * layerAo;
        if (coatW > 0.0) {
            const float3 coatTerm = ambientRadiance(reflect(-V, Nc), g.ambient, g) * coatEnvSpec * layerAo;
            specTerm = lerp(specTerm * clearcoatBaseScale(coatW), coatTerm, coatW);
        }
        radiance += specTerm;
    }
    radiance += tracePunctual(g, geo.worldPos, geo.geometricNormal, N, V, s.albedo, s.roughness, s.metalness, Nc,
                              s.clearcoat_roughness, coatW);
    return radiance + (coatW > 0.0 ? s.emissive * clearcoatBaseScale(coatW) : s.emissive);
}

// Dielectric Fresnel (Schlick at the given f0) and the IOR helper used by the transmission branch.
float traceFresnelIor(float cosTheta, float ior)
{
    const float f0 = (ior - 1.0) / (ior + 1.0);
    return f0 * f0 + (1.0 - f0 * f0) * pow(saturate(1.0 - cosTheta), 5.0);
}

#if !defined(BLUTMOND_RASTER)

struct TraceSurfaceHit {
    float t;
    float3 worldPos;
    uint meshIndex;
    uint primitive;
    uint materialIndex;
    float2 bary;
    bool backFacing;
    RtInstance instance;
    TriangleGeometry geo;
};

bool traceTriangleHit(GlobalData g, float3 origin, float3 dir, float tMax, out TraceSurfaceHit hit)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(sceneTlas[g.frame_index & 1u], RAY_FLAG_NONE, RT_MASK_OPAQUE | RT_MASK_TRANSMISSIVE, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (rtCandidateBlocks(g, q.CandidateInstanceID(), q.CandidateInstanceIndex(), q.CandidatePrimitiveIndex(),
                                  q.CandidateTriangleBarycentrics(), q.CandidateObjectToWorld4x3())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return false;
    }
    const uint instanceIndex = q.CommittedInstanceIndex();
    const uint custom = q.CommittedInstanceID();
    hit.t = q.CommittedRayT();
    hit.meshIndex = custom;
    hit.primitive = q.CommittedPrimitiveIndex();
    hit.bary = q.CommittedTriangleBarycentrics();
    hit.worldPos = origin + dir * hit.t;
    if (!bmIsNull(g.rt_instances) && instanceIndex < g.rt_instance_count) {
        hit.instance = bmLoadRtInstance(g.rt_instances, instanceIndex);
    } else {
        hit.instance.mesh_index = custom;
        hit.instance.entity_index = 0u;
    }
    const GPUMesh mesh = bmLoadMesh(g.scene.meshes, hit.meshIndex);
    const uint i0 = bmLoadUint(mesh.primitive_indices, 3 * hit.primitive + 0);
    const uint i1 = bmLoadUint(mesh.primitive_indices, 3 * hit.primitive + 1);
    const uint i2 = bmLoadUint(mesh.primitive_indices, 3 * hit.primitive + 2);
    const float w0 = 1.0 - hit.bary.x - hit.bary.y;
    const float4x3 o2w = q.CommittedObjectToWorld4x3();
    BMRef dynVerts = dynSkinVerts(g, hit.instance.entity_index);
    const float3 p0 = mul(float4(!bmIsNull(dynVerts) ? bmLoadFloat3(dynVerts, i0 * 2u) : bmLoadFloat3(mesh.positions, i0), 1.0), o2w);
    const float3 p1 = mul(float4(!bmIsNull(dynVerts) ? bmLoadFloat3(dynVerts, i1 * 2u) : bmLoadFloat3(mesh.positions, i1), 1.0), o2w);
    const float3 p2 = mul(float4(!bmIsNull(dynVerts) ? bmLoadFloat3(dynVerts, i2 * 2u) : bmLoadFloat3(mesh.positions, i2), 1.0), o2w);
    float3 ng = normalize(cross(p1 - p0, p2 - p0));
    hit.backFacing = dot(ng, dir) > 0.0;
    float3 n = ng;
    if (!bmIsNull(dynVerts)) {
        const float3 nObj = bmLoadFloat3(dynVerts, i0 * 2u + 1u) * w0 + bmLoadFloat3(dynVerts, i1 * 2u + 1u) * hit.bary.x +
                            bmLoadFloat3(dynVerts, i2 * 2u + 1u) * hit.bary.y;
        n = mul(float4(nObj, 0.0), o2w);
        n = dot(n, n) > 1e-12 ? normalize(n) : ng;
    } else if (!bmIsNull(mesh.normals)) {
        const float3 nObj = bmLoadFloat3(mesh.normals, i0) * w0 + bmLoadFloat3(mesh.normals, i1) * hit.bary.x + bmLoadFloat3(mesh.normals, i2) * hit.bary.y;
        n = mul(float4(nObj, 0.0), o2w);
        n = dot(n, n) > 1e-12 ? normalize(n) : ng;
    }
    float2 uv = float2(0.0, 0.0);
    if (!bmIsNull(mesh.uvs)) {
        uv = bmLoadFloat2(mesh.uvs, i0) * w0 + bmLoadFloat2(mesh.uvs, i1) * hit.bary.x + bmLoadFloat2(mesh.uvs, i2) * hit.bary.y;
    }
    // Tangent frame from the world-space edges, exactly as the raster decode builds it.
    float3 tangent = float3(0.0, 0.0, 0.0);
    float3 bitangent = float3(0.0, 0.0, 0.0);
    float3 dPdu = float3(0.0, 0.0, 0.0);
    float3 dPdv = float3(0.0, 0.0, 0.0);
    if (!bmIsNull(mesh.uvs)) {
        const float2 uv0 = bmLoadFloat2(mesh.uvs, i0);
        const float2 uv1 = bmLoadFloat2(mesh.uvs, i1);
        const float2 uv2 = bmLoadFloat2(mesh.uvs, i2);
        const float2 duv1 = uv1 - uv0;
        const float2 duv2 = uv2 - uv0;
        const float det = duv1.x * duv2.y - duv2.x * duv1.y;
        if (abs(det) > 1e-5 * length(duv1) * length(duv2)) {
            dPdu = ((p1 - p0) * duv2.y - (p2 - p0) * duv1.y) / det;
            dPdv = ((p2 - p0) * duv1.x - (p1 - p0) * duv2.x) / det;
        }
    }
    float3 tu = dPdu - n * dot(n, dPdu);
    const float tuMax = max(abs(tu.x), max(abs(tu.y), abs(tu.z)));
    if (!(tuMax > 1e-30)) {
        const float3 helper = abs(n.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        tu = cross(helper, n);
        dPdv = -cross(n, tu);
    } else {
        tu /= tuMax;
    }
    tangent = normalize(tu);
    const float3 bFromTangent = cross(n, tangent);
    bitangent = dot(bFromTangent, -dPdv) < 0.0 ? -bFromTangent : bFromTangent;
    if (dot(ng, dir) > 0.0) {
        ng = -ng;
        tangent = -tangent;
        bitangent = -bitangent;
    }
    if (dot(n, dir) > 0.0) {
        n = -n;
    }
    if (dot(n, ng) < 0.0) {
        n = ng;
    }
    hit.geo.worldPos = hit.worldPos;
    hit.geo.worldNormal = n;
    hit.geo.geometricNormal = ng;
    hit.geo.uv = uv;
    hit.geo.uvDdx = float2(0.0, 0.0);
    hit.geo.uvDdy = float2(0.0, 0.0);
    hit.geo.worldPosDdx = float3(0.0, 0.0, 0.0);
    hit.geo.worldPosDdy = float3(0.0, 0.0, 0.0);
    hit.geo.tangent = tangent;
    hit.geo.bitangent = bitangent;
    const uint resolvedMaterial = hit.instance.material_index != MESH_INSTANCE_MATERIAL_USE_MESH
                                      ? hit.instance.material_index
                                      : mesh.material_index;
    hit.materialIndex = resolvedMaterial;
    hit.geo.materialIndex = bmMaterialRow(g.scene, resolvedMaterial);
    hit.geo.entityIndex = hit.instance.entity_index;
    hit.geo.backFacing = hit.backFacing;
    return true;
}

TraceResult traceRadiance(GlobalData g, float3 origin, float3 dir, TraceParams p, uint seed)
{
    TraceResult result;
    result.radiance = float3(0.0, 0.0, 0.0);
    result.hit_distance = -1.0;
    result.hit_mesh = 0xFFFFFFFFu;
    result.events = 0u;

    TraceSegment stack[TRACE_MAX_STACK];
    uint sp = 0u;
    TraceSegment root;
    root.origin = origin;
    root.dir = dir;
    root.throughput = float3(1.0, 1.0, 1.0);
    root.sigma = float3(0.0, 0.0, 0.0);
    root.bounces = 0u;
    root.transmissive = 0u;
    root.inside = 0u;
    stack[sp] = root;
    ++sp;
    const float tMax = p.max_distance > 0.0 ? p.max_distance : SHADOW_RAY_MAX_T;
    bool firstHit = true;
    uint iterations = 0u;
    while (sp > 0u && iterations < TRACE_MAX_ITERATIONS) {
        ++iterations;
        TraceSegment seg = stack[--sp];
        TraceSurfaceHit hit;
        if (!traceTriangleHit(g, seg.origin, seg.dir, tMax, hit)) {
            if ((p.flags & TRACE_SKY) != 0u) {
                result.radiance += seg.throughput * analyticSky(seg.dir, g) * traceSkyScale(g);
            } else if ((p.flags & TRACE_PGI) != 0u && !bmIsNull(g.pgi)) {
                float3 spec;
                float confidence;
                result.radiance += seg.throughput *
                                   pgiSampleRadiance(g, seg.origin, seg.dir, seg.dir, -seg.dir, seg.dir, false, true,
                                                     spec, confidence);
            }
            continue;
        }
        if (firstHit) {
            firstHit = false;
            result.hit_distance = hit.t;
            result.hit_mesh = hit.meshIndex;
        }
        if (seg.inside != 0u) {
            seg.throughput *= exp(-seg.sigma * hit.t);
        }
        const GPUMaterial m = bmLoadMaterial(g.scene.materials, hit.geo.materialIndex);
#ifdef BM_CUSTOM_ALPHA_HOOK
        const bool checkAlpha = true;
#else
        const bool checkAlpha = (m.flags & MATERIAL_FLAG_ALPHA_DISCARD) != 0u;
#endif
        if (checkAlpha && !rtAlphaAllows(g, m, hit.geo.worldPos, hit.geo.worldNormal, hit.geo.uv,
                                         hit.materialIndex, hit.geo.entityIndex)) {
            TraceSegment next = seg;
            next.origin = hit.worldPos + seg.dir * 1.0e-4;
            stack[sp] = next;
            ++sp;
            continue;
        }
        const SurfaceSample surface = evalSurfaceRT(g, hit.geo);
        const bool transmissive = m.material_class == MATERIAL_CLASS_TRANSMISSIVE && rtMaterialIsTransmissive(m);
        if (transmissive && seg.transmissive < p.max_transmissive && sp + 2u <= TRACE_MAX_STACK) {
            const float3 N = hit.backFacing ? -hit.geo.geometricNormal : hit.geo.geometricNormal;
            const float eta = hit.backFacing ? m.ior : 1.0 / max(m.ior, 1.0e-3);
            const float3 refr = refract(seg.dir, N, eta);
            const float cosI = saturate(dot(-seg.dir, N));
            const float F = traceFresnelIor(cosI, m.ior);
            if (dot(refr, refr) < 1.0e-8) {
                TraceSegment refl = seg;
                refl.origin = hit.worldPos + N * 1.0e-4;
                refl.dir = reflect(seg.dir, N);
                refl.bounces += 1u;
                stack[sp] = refl;
                ++sp;
            } else {
                TraceSegment refl = seg;
                refl.origin = hit.worldPos + N * 1.0e-4;
                refl.dir = reflect(seg.dir, N);
                refl.throughput *= F;
                refl.bounces += 1u;
                stack[sp] = refl;
                ++sp;
                TraceSegment tr = seg;
                tr.origin = hit.worldPos - N * 1.0e-4;
                tr.dir = normalize(refr);
                tr.throughput *= (1.0 - F);
                tr.bounces += 1u;
                tr.transmissive += 1u;
                tr.inside = hit.backFacing ? 0u : 1u;
                if (tr.inside != 0u && m.attenuation_distance > 0.0) {
                    tr.sigma = -log(max(m.attenuation_color, float3(1.0e-4))) / max(m.attenuation_distance, 1.0e-4);
                } else {
                    tr.sigma = float3(0.0, 0.0, 0.0);
                }
                stack[sp] = tr;
                ++sp;
            }
            continue;
        }
        const float3 V = -seg.dir;
        result.radiance += seg.throughput * traceShadeOpaque(g, p, surface, hit.geo, V);
    }
    return result;
}

#else

TraceResult traceRadiance(GlobalData g, float3 origin, float3 dir, TraceParams p, uint seed)
{
    TraceResult result;
    result.radiance = float3(0.0, 0.0, 0.0);
    result.hit_distance = -1.0;
    result.hit_mesh = 0xFFFFFFFFu;
    result.events = 0u;
    if ((p.flags & TRACE_SKY) != 0u) {
        result.radiance = analyticSky(dir, g) * traceSkyScale(g);
    } else if ((p.flags & TRACE_PGI) != 0u && !bmIsNull(g.pgi)) {
        float3 spec;
        float confidence;
        result.radiance = pgiSampleRadiance(g, origin, dir, dir, -dir, dir, false, true, spec, confidence);
    }
    return result;
}

#endif
