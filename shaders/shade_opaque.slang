#include "common/buffer_heap.slang"
#include "common/visbuffer_decode.slang"
#include "common/trace.slang"
#include "common/brdf.slang"
#include "common/raytracing.slang"
#include "common/sky_analytic.slang"
#include "common/pgi.slang"
#include "common/exposure_math.slang"
#include "common/gbuffer_math.slang"
#include "common/shadow_math.slang"
#include "common/csm_shade.slang"
#include "common/contact_shadows.slang"
#include "common/shadow_geometry.slang"
#include "common/gtao.slang"
#include "common/lights.slang"
#include "../src/shared/shading.inl"

[[vk::push_constant]] ShadePush pc;

[[vk::binding(0, 0)]] Texture2D<uint> visTex[16384];
[[vk::binding(2, 0)]] [[vk::image_format("r11f_g11f_b10f")]] RWTexture2D<float4> hdrImg[4096];
[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdrImgF16[4096];  // fallback HDR format

float3 sanitizeHdr(float3 c)
{
    c = select(isnan(c) || isinf(c), float3(0.0, 0.0, 0.0), c);
    return clamp(c, 0.0, 60000.0);
}

static const float LEAK_GUARD_RANGE = 0.1;

float sunLeakGuard(float3 geometricNormal, float3 L)
{
    return smoothstep(0.0, LEAK_GUARD_RANGE, dot(geometricNormal, L));
}

float3 evalOneLight(GlobalData g, uint index, GpuLight l, float3 P, float3 geometricNormal, float3 N,
                    float3 V, float3 albedo, float roughness, float metalness, float3 coatN, float coatRough,
                    float coatW, bool useTransmittance)
{
    const float3 delta = l.position - P;
    const float dist2 = dot(delta, delta);
    if ((l.flags & LIGHT_FLAG_WINDOWED) != 0u && dist2 > l.radius * l.radius) {
        return float3(0.0, 0.0, 0.0);
    }
    const float3 Ldir = sqrt(dist2) > 0.0 ? delta / sqrt(dist2) : float3(0.0, 1.0, 0.0);
    const float cone = lightSpotFactor(l, Ldir);
    if (cone <= 0.0 || dot(N, Ldir) <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    const float leakGuard = sunLeakGuard(geometricNormal, Ldir);
    if (leakGuard <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float visibility = 1.0;
    float3 transmittance = float3(1.0);
    if ((l.flags & LIGHT_FLAG_NO_SHADOW) == 0u) {
        if (useTransmittance) {
            transmittance =
                rayShadowTransmittance(g, P, Ldir, sqrt(dist2), geometricNormal, pc.transmittance_layers);
        } else {
            visibility = rayShadow(g, P, Ldir, sqrt(dist2), geometricNormal) ? 0.0 : 1.0;
        }
    }
    if (visibility <= 0.0 || (useTransmittance && all(transmittance <= float3(0.0)))) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 result = l.color * (l.intensity * lightFalloff(dist2, l)) * cone * leakGuard * visibility *
           brdfTimesCosine(N, V, Ldir, albedo, roughness, metalness);
    if (coatW > 0.0) {
        const float3 coat = l.color * (l.intensity * lightFalloff(dist2, l)) * cone * leakGuard * visibility *
                            clearcoatDirect(coatN, V, Ldir, coatRough);
        result = lerp(result, coat, coatW);
    }
    return result;
}

float3 evalPunctual(GlobalData g, float3 P, float3 geometricNormal, float3 N, float3 V, float3 albedo,
                    float roughness, float metalness, float3 coatN, float coatRough, float coatW,
                    bool useTransmittance)
{
    if (bmIsNull(g.lights) || g.light_count == 0u) {
        return float3(0.0, 0.0, 0.0);
    }
    const uint count = min(g.light_count, MAX_LIGHTS);
    const uint3 cell = lightsCellIndexForPoint(mul(g.camera.view, float4(P, 1.0)).xyz, lightCullParams(g));
    uint4 mask;
    [unroll]
    for (uint w = 0u; w < 4u; ++w) {
        mask[w] = bmLoadUint(g.lights_mask, lightsMaskWordIndex(cell, w));
    }
    if ((mask.x | mask.y | mask.z | mask.w) == 0u) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 total = float3(0.0, 0.0, 0.0);
    [unroll]
    for (uint w = 0u; w < 4u; ++w) {
        uint word = mask[w];
        while (word != 0u) {
            const uint i = w * 32u + firstbitlow(word);
            word &= word - 1u;  // clear the bit just consumed
            if (i < count) {
                total += evalOneLight(g, i, bmLoadLight(g.lights, i), P, geometricNormal, N, V, albedo, roughness, metalness,
                                      coatN, coatRough, coatW, useTransmittance);
            }
        }
    }
    return total;
}

float shadowVisibility(GlobalData g, uint2 px, float3 Ng, float viewZ)
{
    if (pc.shadow_scale <= 1u) {
        return saturate(tex[pc.shadow_slot].Load(int3(int2(px), 0)).x);
    }
    const float s = float(pc.shadow_scale);
    const int2 hiTex = int2((g.render_size + (pc.shadow_scale - 1u)) / pc.shadow_scale) - 1;
    const float2 f = float2(px) / s;
    const int2 base = int2(floor(f));
    const float2 t = f - float2(base);
    const float4 tanT = viewRayTanTransform(g);
    const float3 Nv = mul((float3x3)g.camera.view, Ng);
    const float3 centreView = viewPositionFromDepth(tanT, pixelCenterToNdc(g, float2(px) + 0.5), viewZ);
    const float planeTol = SHADOW_PLANE_TOLERANCE * viewZ;
    float sum = 0.0;
    float wsum = 0.0;
    float bestDz = 1.0e9;
    float bestVis = 1.0;
    [unroll]
    for (int oy = 0; oy <= 1; ++oy) {
        [unroll]
        for (int ox = 0; ox <= 1; ++ox) {
            const int2 q = clamp(base + int2(ox, oy), int2(0, 0), hiTex);
            const float4 h = tex[pc.shadow_slot].Load(int3(q, 0));
            if (!(h.z > 0.0)) {
                continue;
            }
            const uint2 fp = min(uint2(q) * pc.shadow_scale, g.render_size - 1u);
            const float3 tapView = viewPositionFromDepth(tanT, pixelCenterToNdc(g, float2(fp) + 0.5), h.z);
            const float planeDistance = dot(Nv, tapView - centreView);
            const float wBilinear = (ox == 1 ? t.x : 1.0 - t.x) * (oy == 1 ? t.y : 1.0 - t.y);
            const float w = wBilinear * atrousPlaneWeight(planeDistance, planeTol);
            sum += h.x * w;
            wsum += w;
            const float dz = abs(h.z - viewZ);
            if (dz < bestDz) {
                bestDz = dz;
                bestVis = h.x;
            }
        }
    }
    return saturate(wsum > 1.0e-4 ? sum / wsum : bestVis);
}

float3 sunTransmittance(GlobalData g, uint2 px)
{
    if (pc.transmittance_slot == 0u) {
        return float3(1.0, 1.0, 1.0);
    }
    const uint scale = max(pc.transmittance_scale, 1u);
    const int2 hi = int2((g.render_size + (scale - 1u)) / scale) - 1;
    const float2 f = (float2(px) + 0.5) / float(scale) - 0.5;
    const int2 base = int2(floor(f));
    const float2 t = f - float2(base);
    float3 sum = float3(0.0);
    [unroll]
    for (int oy = 0; oy <= 1; ++oy) {
        [unroll]
        for (int ox = 0; ox <= 1; ++ox) {
            const int2 q = clamp(base + int2(ox, oy), int2(0, 0), hi);
            const float w = (ox == 1 ? t.x : 1.0 - t.x) * (oy == 1 ? t.y : 1.0 - t.y);
            sum += tex[pc.transmittance_slot].Load(int3(q, 0)).rgb * w;
        }
    }
    return saturate(sum);
}

float aoVisibility(GlobalData g, uint2 px, float viewZ, float3 N)
{
    if (pc.ao_scale <= 1u) {
        return tex[pc.ao_slot].Load(int3(int2(px), 0)).x;
    }
    const float s = float(pc.ao_scale);
    const int2 hiTex = int2((g.render_size + (pc.ao_scale - 1u)) / pc.ao_scale) - 1;
    const float2 t = float2(px) / s;
    const int2 i0 = int2(floor(t));
    const float2 f = t - float2(i0);
    float sum = 0.0;
    float wsum = 0.0;
    float nearest = 1.0;
    float nearestZ = 1.0e30;
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        const int2 o = int2(int(k & 1u), int(k >> 1u));
        const int2 ip = min(i0 + o, hiTex);
        const float z = tex[NonUniformResourceIndex(pc.gbuf_depth_slot)].Load(int3(ip, 0)).x;
        if (!(z > 0.0)) {
            continue;  // sky texel
        }
        const float3 n = tex[NonUniformResourceIndex(pc.gbuf_normal_slot)].Load(int3(ip, 0)).xyz;
        const float ao = tex[pc.ao_slot].Load(int3(ip, 0)).x;
        const float2 b2 = lerp(float2(1.0, 1.0) - f, f, float2(o));
        const float dz = abs(z - viewZ) / (0.04 * viewZ + 0.03);
        const float w = b2.x * b2.y * exp(-dz * dz) * pow(saturate(dot(n, N)), 8.0);
        sum += ao * w;
        wsum += w;
        if (abs(z - viewZ) < nearestZ) {
            nearestZ = abs(z - viewZ);
            nearest = ao;
        }
    }
    return saturate(wsum > 1.0e-4 ? sum / wsum : nearest);
}

float3 shadowDebugColor(GlobalData g, uint2 px, uint mode, float3 Ng, float viewZ)
{
    const float4 h = tex[pc.shadow_slot].Load(int3(int2(px / pc.shadow_scale), 0));
    if (mode == 1u) {
        return float3(shadowVisibility(g, px, Ng, viewZ), shadowVisibility(g, px, Ng, viewZ), shadowVisibility(g, px, Ng, viewZ));
    }
    if (mode == 2u) {
        return float3(h.w / 9.0 + (h.y > 0.0 ? 0.5 : 0.0), h.w / 9.0, h.w / 9.0);
    }
    if (mode == 3u) {
        const float ppu = 0.5 * float(g.render_size.y) * abs(g.camera.proj[1][1]) / float(pc.shadow_scale);
        const float r = penumbraRadiusPixels(h.y, g.sun_tan_radius, h.z, ppu);
        return float3(h.x * 0.3, r / 24.0, 0.0);
    }
    const bool stable = shadowStableHistory(h.x, h.y, h.w);
    return stable ? (h.x > 0.5 ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0)) : float3(1.0, 0.0, 0.0);
}

float skyScaleFromExposure(GlobalData g)
{
    if (bmIsNull(g.exposure_state)) {
        return 1.0;
    }
    const AutoExposureState state = bmLoadExposureState(g.exposure_state);
    return state.avg_luminance > 0.0 ? skyBackdropScale(state.exposure * g.exposure) : 1.0;
}

float3 shadePixel(uint2 px, bool useTransmittance)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const bool sunOnly = (g.shading_flags & SHADE_FLAG_SUN_ONLY) != 0u;
    if ((g.shading_flags & SHADE_FLAG_TRACE_PRIMARY) != 0u) {
        TraceParams tp;
        tp.max_bounces = 0u;
        tp.max_transmissive = 0u;
        tp.shadow_rays = g.enable_shadows != 0u ? 1u : 0u;
        tp.flags = TRACE_SKY | TRACE_ALPHA;
        tp.flags |= (g.shading_flags & SHADE_FLAG_SUN_ONLY) != 0u ? TRACE_SUN_ONLY : 0u;
        tp.flags |= (g.shading_flags & SHADE_FLAG_GI_ONLY) != 0u ? TRACE_GI_ONLY : 0u;
        tp.flags |= (g.shading_flags & SHADE_FLAG_NO_AMBIENT) != 0u ? TRACE_NO_AMBIENT : 0u;
        tp.min_roughness = 0.0;
        tp.max_distance = 0.0;
        const uint seed = (px.x * 1973u) ^ (px.y * 9277u) ^ (g.frame_index * 26699u);
        return traceRadiance(g, g.camera.position, pixelRayDirection(g, float2(px) + 0.5), tp, seed).radiance;
    }
    const bool giOnly = (g.shading_flags & SHADE_FLAG_GI_ONLY) != 0u;
    const bool aoOnly = (g.shading_flags & SHADE_FLAG_AO_ONLY) != 0u;
    const bool usePgi = !bmIsNull(g.pgi) && (g.shading_flags & SHADE_FLAG_NO_GI) == 0u;
    const uint id = visTex[pc.visbuffer_slot].Load(int3(int2(px), 0));
    float3 color = (sunOnly || giOnly || aoOnly) ? float3(0.0, 0.0, 0.0) : analyticSky(pixelRayDirection(g, float2(px) + 0.5), g) * skyScaleFromExposure(g);
    if (id != INVALID_TRIANGLE_ID) {
        const TriangleGeometry geo = visgeo_triangle_data(id, g, pc.head, float2(px) + 0.5);
        SurfaceSample s = evalSurface(g, geo);
        if ((g.shading_flags & SHADE_FLAG_FLAT_ALBEDO) != 0u) {
            s.albedo = float3(0.5, 0.5, 0.5);  // lighting only: no texture detail to alias (the flicker tool)
            s.metalness = 0.0;
        }
        const float3 N = s.normal;
        const float3 V = normalize(g.camera.position - geo.worldPos);
        const float3 L = g.sun_direction;  // towards the sun
        // Clearcoat inputs: coat normal, coat Fresnel weight w, and the base scale (1 - w).
        const float3 Nc = s.clearcoat_normal;
        const float coatF0 = iorF0(s.ior);
        const float coatW = clearcoatWeight(s.clearcoat, coatF0, dot(Nc, V));
        float ao = 1.0;
        if (pc.ao_slot != 0u) {
            ao = aoVisibility(g, px, -mul(g.camera.view, float4(geo.worldPos, 1.0)).z, N);
        }
        ao *= saturate(s.ambient_occlusion);
        if (aoOnly) {
            return float3(ao, ao, ao);
        }
        const float leakGuard = sunLeakGuard(geo.geometricNormal, L);
        float3 radiance = g.sun_color * brdfTimesCosine(N, V, L, s.albedo, s.roughness, s.metalness) * leakGuard;
        float3 sunCoat = float3(0.0, 0.0, 0.0);
        if (coatW > 0.0) {
            sunCoat = g.sun_color * clearcoatDirect(Nc, V, L, s.clearcoat_roughness) * leakGuard;
        }
        if (g.enable_shadows != 0u && leakGuard > 0.0 && any(radiance > 0.0 || sunCoat > 0.0)) {
            if (!bmIsNull(pc.csm)) {
                float vis = csmVisibility(pc.csm, g, px, geo.worldPos, geo.geometricNormal);
                const uint shadowDebug = (g.shadow_flags >> SHADOW_FLAG_DEBUG_SHIFT) & 0xFu;
                if (shadowDebug != 0u) {
                    return float3(vis, vis, vis);
                }
                if (vis > 0.01 && pc.depth_slot != 0u) {
                    vis *= screenSpaceContactShadow(g, pc.depth_slot, px, geo.worldPos, geo.geometricNormal, L);
                }
                radiance *= vis;
                sunCoat *= vis;
            } else if (pc.shadow_slot != 0u) {
                const float viewZ = -mul(g.camera.view, float4(geo.worldPos, 1.0)).z;
                const uint shadowDebug = (g.shadow_flags >> SHADOW_FLAG_DEBUG_SHIFT) & 0xFu;
                if (shadowDebug != 0u) {
                    return shadowDebugColor(g, px, shadowDebug, geo.geometricNormal, viewZ);
                }
                float vis = shadowVisibility(g, px, geo.geometricNormal, viewZ);
                if (vis > 0.01 && pc.depth_slot != 0u) {
                    vis *= screenSpaceContactShadow(g, pc.depth_slot, px, geo.worldPos, geo.geometricNormal, L);
                }
                if (useTransmittance && pc.transmittance_slot != 0u) {
                    // Glass tints the sun instead of blocking it.
                    const float3 transmittance = sunTransmittance(g, px);
                    radiance *= vis * transmittance;
                    sunCoat *= vis * transmittance;
                } else {
                    radiance *= vis;
                    sunCoat *= vis;
                }
            } else if (sunShadowed(g, geo.worldPos, geo.geometricNormal, L)) {
                radiance = float3(0.0, 0.0, 0.0);
                sunCoat = float3(0.0, 0.0, 0.0);
            }
        }
        if (coatW > 0.0) {
            radiance = lerp(radiance, sunCoat, coatW);
        }
        if (sunOnly) {
            return sanitizeHdr(radiance);
        }
        const uint giDebug = (g.shading_flags >> SHADE_FLAG_GI_DEBUG_SHIFT) & 0xFu;
        if (giDebug != 0u && usePgi) {
            return pgiDebugColor(g, geo.worldPos, geo.geometricNormal, N, V, giDebug);
        }
        if ((g.shading_flags & SHADE_FLAG_NO_AMBIENT) == 0u) {
            const float NoV = saturate(dot(N, V));
            const float NoVc = saturate(dot(Nc, V));
            const float3 f0 = specularF0Material(s.albedo, s.metalness, s.ior, s.specular_factor, s.specular_color);
            const float3 envSpec = envBrdfApprox(f0, s.roughness, NoV);
            const float3 coatEnvSpec = envBrdfApprox(float3(coatF0), s.clearcoat_roughness, NoVc);
            const float3 diffuseColor = s.albedo * (1.0 - s.metalness);
            const float3 R = reflect(-V, N);
            float4 reflection = float4(0.0, 0.0, 0.0, -1.0);
            bool hasReflection = false;
            if (pc.reflection_slot != 0u) {
                reflection = tex[pc.reflection_slot].Load(int3(int2(px), 0));
                hasReflection = reflection.a >= 0.0;
            }
            if (usePgi) {
                const float viewZ = -mul(g.camera.view, float4(geo.worldPos, 1.0)).z;
                const float3 giDiffuse = pgiUpsampleHalf(g, px, viewZ, N, pc.gbuf_depth_slot, pc.gbuf_normal_slot);
                const float3 giSpec = giDiffuse;
                if (giOnly) {
                    float3 giOnlyTerm = giDiffuse * diffuseColor;
                    if (coatW > 0.0) {
                        giOnlyTerm *= clearcoatBaseScale(coatW);
                    }
                    return sanitizeHdr(giOnlyTerm);
                }
                float3 diffuseTerm = giDiffuse * diffuseColor * (1.0 - envSpec) * gtaoMultiBounce(ao, diffuseColor);
                if (coatW > 0.0) {
                    diffuseTerm *= clearcoatBaseScale(coatW);
                }
                radiance += diffuseTerm;
                if (hasReflection) {
                    radiance += reflection.rgb;
                } else {
                    float3 specTerm = giSpec * envSpec * gtaoMultiBounce(ao, f0);
                    if (coatW > 0.0) {
                        const float3 coatTerm = giSpec * coatEnvSpec * gtaoMultiBounce(ao, float3(coatF0));
                        specTerm = lerp(specTerm * clearcoatBaseScale(coatW), coatTerm, coatW);
                    }
                    radiance += specTerm;
                }
            } else {
                if (giOnly) {
                    float3 giOnlyTerm = ambientRadiance(N, g.ambient, g) * diffuseColor;
                    if (coatW > 0.0) {
                        giOnlyTerm *= clearcoatBaseScale(coatW);
                    }
                    return sanitizeHdr(giOnlyTerm);
                }
                float3 diffuseTerm = ambientRadiance(N, g.ambient, g) * diffuseColor * (1.0 - envSpec) * gtaoMultiBounce(ao, diffuseColor);
                if (coatW > 0.0) {
                    diffuseTerm *= clearcoatBaseScale(coatW);
                }
                radiance += diffuseTerm;
                if (hasReflection) {
                    radiance += reflection.rgb;
                } else {
                    float3 specTerm = ambientRadiance(R, g.ambient, g) * envSpec * gtaoMultiBounce(ao, f0);
                    if (coatW > 0.0) {
                        const float3 coatTerm = ambientRadiance(reflect(-V, Nc), g.ambient, g) * coatEnvSpec * gtaoMultiBounce(ao, float3(coatF0));
                        specTerm = lerp(specTerm * clearcoatBaseScale(coatW), coatTerm, coatW);
                    }
                    radiance += specTerm;
                }
            }
        }
        radiance += evalPunctual(g, geo.worldPos, geo.geometricNormal, N, V, s.albedo, s.roughness, s.metalness, Nc,
                                 s.clearcoat_roughness, coatW, useTransmittance);
        color = radiance + (coatW > 0.0 ? s.emissive * clearcoatBaseScale(coatW) : s.emissive);
    }
    return sanitizeHdr(color);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadeOpaque(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= bmLoadGlobals(pc.globals).render_size)) {
        return;
    }
    hdrImg[pc.hdr_slot][tid.xy] = float4(shadePixel(tid.xy, false), 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadeOpaqueRgba16f(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= bmLoadGlobals(pc.globals).render_size)) {
        return;
    }
    hdrImgF16[pc.hdr_slot][tid.xy] = float4(shadePixel(tid.xy, false), 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadeOpaqueTransmittance(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= bmLoadGlobals(pc.globals).render_size)) {
        return;
    }
    hdrImg[pc.hdr_slot][tid.xy] = float4(shadePixel(tid.xy, true), 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadeOpaqueRgba16fTransmittance(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= bmLoadGlobals(pc.globals).render_size)) {
        return;
    }
    hdrImgF16[pc.hdr_slot][tid.xy] = float4(shadePixel(tid.xy, true), 1.0);
}
