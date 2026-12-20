// Probe GI, pass 1: trace the rays of the probes that are updated this frame (one workgroup per probe slot, one ray per thread,
// ray queries against the scene TLAS) and shade what they hit. Writes PgiData::trace[slot * rays + ray] = (radiance, hit distance;
// negative for a back face hit).
//
// Hit shading: base colour (the material's diffuse texture, sampled at a mip that grows with the hit distance: GI wants the average
// colour, not texel detail) x (sun light with a ray-query shadow ray + the probes' OWN irradiance at the hit (multi bounce, one
// frame late)) + emissive. A miss sees the analytic sky (without the sun disk: the sun is the separate shadowed light).
// Metallic surfaces reflect no diffuse light. The geometric normal of the hit triangle is used for the sun term's leak guard and
// ray offsets; the interpolated vertex normal (when the mesh has one) for the diffuse term.
//
// Structure after Timberdoodle's pgi_trace_probe_lighting.hlsl (Copyright 2023 Patrick Ahrens, Matej Sakmary, Apache License 2.0):
// probe ray directions from a stratified octahedral grid jittered per probe and frame (the update pass reconstructs the same
// directions), back face hits recorded with a negative distance, far hits are cheap. Rewritten for ray queries and this engine's
// GPUMesh layout.
#include "common/buffer_heap.slang"
#include "common/pgi.slang"
#include "common/raytracing.slang"
#include "common/visbuffer_decode.slang"
#include "../src/shared/shading.inl"

[[vk::push_constant]] PgiPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void pgiTrace(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    PgiData d = bmLoadPgiData(g.pgi);
    const uint slot = gid.x;
    uint cascadeIndex;
    int3 stable;
    pgiSlotToStable(d, slot, cascadeIndex, stable);
    const PgiCascade cas = d.cascades[cascadeIndex];
    const int3 lattice = pgiExpectedLattice(d, cas, stable);
    const PgiProbeState st = bmLoadProbeState(d.probes, slot);
    if (!pgiProbeScheduled(d, slot, st, lattice, g.frame_index)) {
        return;
    }
    const float3 origin = (float3(lattice) + PGI_LATTICE_OFFSET) * cas.spacing + (any(st.lattice != lattice) ? float3(0.0, 0.0, 0.0) : st.offset);  // a reset slot starts at its lattice position
    const float2 jitter = pgiJitter(slot, g.frame_index);
    const float traceRes = float(d.trace_res);

    for (uint r = tid; r < d.rays; r += PGI_GROUP_SIZE) {
        const float2 cell = float2(float(r % d.trace_res), float(r / d.trace_res));
        const float3 dir = pgiOctDecode((cell + jitter) / traceRes);

        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = dir;
        ray.TMin = 0.0;
        ray.TMax = 1.0e4;
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(sceneTlas[g.frame_index & 1u], RAY_FLAG_NONE, 0xFF, ray);
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                if (rtCandidateBlocks(g, q.CandidateInstanceID(), q.CandidateInstanceIndex(), q.CandidatePrimitiveIndex(),
                                      q.CandidateTriangleBarycentrics(), q.CandidateObjectToWorld4x3())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            }
        }

        float3 radiance;
        float signedDist;
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            radiance = analyticSkyNoSun(dir, g);
            signedDist = 1.0e4;  // a miss: no surface in range (the update pass clamps distances to the cascade's max_dist)
        } else {
            const float t = q.CommittedRayT();
            const uint meshIndex = q.CommittedInstanceID();
            const uint prim = q.CommittedPrimitiveIndex();
            const float2 bary = q.CommittedTriangleBarycentrics();
            const GPUMesh mesh = bmLoadMesh(g.scene.meshes, meshIndex);
            const GPUMaterial m = bmLoadMaterial(g.scene.materials, bmMaterialRow(g.scene, mesh.material_index));
            const uint i0 = bmLoadUint(mesh.primitive_indices, 3 * prim + 0);
            const uint i1 = bmLoadUint(mesh.primitive_indices, 3 * prim + 1);
            const uint i2 = bmLoadUint(mesh.primitive_indices, 3 * prim + 2);
            const float3 w = float3(1.0 - bary.x - bary.y, bary.x, bary.y);
            const float3x4 o2w = q.CommittedObjectToWorld3x4();
            const RtInstance rtInst = !bmIsNull(g.rt_instances) && q.CommittedInstanceIndex() < g.rt_instance_count
                                          ? bmLoadRtInstance(g.rt_instances, q.CommittedInstanceIndex())
                                          : RtInstance(0u, 0u, 0u, 0u);
            BMRef dynVerts = dynSkinVerts(g, rtInst.entity_index);
            const float3 p0 = mul(o2w, float4(!bmIsNull(dynVerts) ? bmLoadFloat3(dynVerts, i0 * 2u) : bmLoadFloat3(mesh.positions, i0), 1.0));
            const float3 p1 = mul(o2w, float4(!bmIsNull(dynVerts) ? bmLoadFloat3(dynVerts, i1 * 2u) : bmLoadFloat3(mesh.positions, i1), 1.0));
            const float3 p2 = mul(o2w, float4(!bmIsNull(dynVerts) ? bmLoadFloat3(dynVerts, i2 * 2u) : bmLoadFloat3(mesh.positions, i2), 1.0));
            float3 Ng = normalize(cross(p1 - p0, p2 - p0));
            const bool doubleSided = (m.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;
            const bool backface = dot(Ng, dir) > 0.0;
            if (backface) {
                Ng = -Ng;
            }
            if (backface && !doubleSided) {
                radiance = float3(0.0, 0.0, 0.0);
                signedDist = -t;
            } else {
                const float3 hitPos = origin + dir * t;
                float3 Ns = Ng;
                if (!bmIsNull(dynVerts)) {
                    const float3 nObj = bmLoadFloat3(dynVerts, i0 * 2u + 1u) * w.x + bmLoadFloat3(dynVerts, i1 * 2u + 1u) * w.y +
                                        bmLoadFloat3(dynVerts, i2 * 2u + 1u) * w.z;
                    float3 n = mul(o2w, float4(nObj, 0.0));
                    if (dot(n, n) > 1e-12) {
                        n = normalize(n);
                        n = dot(n, dir) > 0.0 ? -n : n;
                        Ns = dot(n, Ng) > 0.0 ? n : Ng;
                    }
                } else if (!bmIsNull(mesh.normals)) {
                    const float3 nObj = bmLoadFloat3(mesh.normals, i0) * w.x + bmLoadFloat3(mesh.normals, i1) * w.y + bmLoadFloat3(mesh.normals, i2) * w.z;
                    float3 n = mul(o2w, float4(nObj, 0.0));
                    if (dot(n, n) > 1e-12) {
                        n = normalize(n);
                        n = dot(n, dir) > 0.0 ? -n : n;
                        Ns = dot(n, Ng) > 0.0 ? n : Ng;
                    }
                }
                float2 uv = float2(0.0, 0.0);
                if (!bmIsNull(mesh.uvs)) {
                    uv = bmLoadFloat2(mesh.uvs, i0) * w.x + bmLoadFloat2(mesh.uvs, i1) * w.y + bmLoadFloat2(mesh.uvs, i2) * w.z;
                }
                float3 albedo;
                float3 emissive;
#ifdef BM_CUSTOM_SURFACE_HOOK
                TriangleGeometry geo;
                geo.worldPos = hitPos;
                geo.prevWorldPos = hitPos;
                geo.worldNormal = Ns;
                geo.geometricNormal = Ng;
                geo.uv = uv;
                geo.uvDdx = float2(0.0, 0.0);
                geo.uvDdy = float2(0.0, 0.0);
                geo.worldPosDdx = float3(0.0, 0.0, 0.0);
                geo.worldPosDdy = float3(0.0, 0.0, 0.0);
                const float3 helper = abs(Ns.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
                geo.tangent = normalize(cross(helper, Ns));
                geo.bitangent = cross(Ns, geo.tangent);
                geo.materialIndex = bmMaterialRow(g.scene, mesh.material_index);
                geo.entityIndex = rtInst.entity_index;
                geo.backFacing = backface;
                const SurfaceSample surf = evalSurfaceRT(g, geo);
                Ns = dot(surf.normal, Ng) > 0.0 ? surf.normal : Ng;
                albedo = surf.albedo * (1.0 - saturate(surf.metalness));
                emissive = surf.emissive;
#else
                const float mip = clamp(2.0 + log2(1.0 + t), 0.0, 10.0);
                const SamplerState s = smp[NonUniformResourceIndex(m.sampler_index)];
                const float4 base = m.base_color * tex[NonUniformResourceIndex(m.diffuse_tex)].SampleLevel(s, uv, mip);
                // glTF packing: B = metalness (times the factor). Metals reflect no diffuse light.
                float metalness = m.metalness;
                if (m.roughness_metalness_tex != 0u) {
                    metalness *= tex[NonUniformResourceIndex(m.roughness_metalness_tex)].SampleLevel(s, uv, mip).b;
                }
                albedo = base.rgb * (1.0 - saturate(metalness));
                emissive = m.emissive;
                if (m.emissive_tex != 0u && any(m.emissive > 0.0)) {
                    emissive *= tex[NonUniformResourceIndex(m.emissive_tex)].SampleLevel(s, uv, mip).rgb;
                }
#endif

                // Sun: irradiance on the surface x shadow.
                const float3 L = g.sun_direction;
                float3 irradianceSun = float3(0.0, 0.0, 0.0);
                const float NoL = max(dot(Ns, L), 0.0);
                const float guard = smoothstep(0.0, 0.1, dot(Ng, L));
                if (NoL * guard > 0.0) {
                    const bool shadowed = g.enable_shadows != 0u && rayShadow(g, hitPos, L, SHADOW_RAY_MAX_T, Ng);
                    if (!shadowed) {
                        irradianceSun = g.sun_color * (NoL * guard);
                    }
                }
                float3 indirect = float3(0.0, 0.0, 0.0);
                if ((d.flags & PGI_FLAG_MULTIBOUNCE) != 0u) {
                    float3 spec;
                    float conf;
                    indirect = pgiSampleRadiance(g, hitPos, Ng, Ns, -dir, Ns, false, false, spec, conf);
                }
                radiance = albedo * (irradianceSun / PGI_PI + indirect) + emissive;
                if ((g.shading_flags & SHADE_FLAG_TRANSPARENT_SHADOWS) != 0u && rtMaterialIsTransmissive(m)) {
                    float3 tint = rtGlassTint(m);
                    const float segment = max(m.volume_thickness, 0.0);
                    if (m.attenuation_distance > 0.0 && segment > 0.0) {
                        tint *= pow(max(m.attenuation_color, float3(1.0e-4)),
                                    segment / max(m.attenuation_distance, 1.0e-4));
                    }
                    radiance *= tint;
                }
                signedDist = t;
            }
        }
        radiance = select(isnan(radiance) || isinf(radiance), float3(0.0, 0.0, 0.0), radiance);
        radiance = min(radiance, float3(d.max_radiance, d.max_radiance, d.max_radiance));
        bmStoreFloat4(d.trace, slot * d.rays + r, float4(radiance, signedDist));
    }
}
