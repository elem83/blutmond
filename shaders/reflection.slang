#include "common/buffer_heap.slang"
#include "common/globals.slang"
#include "common/bindless.slang"
#include "common/brdf.slang"
#include "common/gtao.slang"
#include "common/visbuffer_decode.slang"
#include "common/trace.slang"
#include "common/shadow_geometry.slang"
#include "../src/shared/reflection.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<ReflectionPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] ReflectionPush pc;
#endif

[[vk::binding(0, 0)]] Texture2D<uint> visTex[];
[[vk::binding(0, 0)]] Texture2D<float> depthTex[];
[[vk::binding(0, 0)]] Texture2D<float> aoTex[];
[[vk::binding(0, 0)]] Texture2D<float2> velocityTex[];
[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outTex[];

static const float REFLECTION_MAX_DISTANCE = 60.0;

uint reflectionHash(uint x, uint y, uint z)
{
    uint h = x * 1973u + y * 9277u + z * 26699u;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

float2 reflectionUintToFloat2(uint h)
{
    return float2(float(h & 0xFFFFu), float(h >> 16u)) / 65535.0;
}

void reflectionBasis(float3 n, out float3 t, out float3 b)
{
    const float3 up = abs(n.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

float3 reflectionSampleGGX(float3 n, float3 v, float roughness, float2 u)
{
    const float a = max(roughness * roughness, 1.0e-4);
    const float phi = 2.0 * PI * u.x;
    const float cosTheta = sqrt((1.0 - u.y) / max(1.0 + (a * a - 1.0) * u.y, 1.0e-6));
    const float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    float3 t;
    float3 b;
    reflectionBasis(n, t, b);
    const float3 h = normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + n * cosTheta);
    return reflect(-v, h);
}

float3 reflectionFallback(GlobalData g, float3 r)
{
    return ambientRadiance(r, g.ambient, g);
}

float3 reflectionSsr(GlobalData g, uint2 px, float3 p, float3 r)
{
    if (pc.color_slot == 0u || (pc.flags & REFLECTION_FLAG_HISTORY_VALID) == 0u) {
        return reflectionFallback(g, r);
    }
    const float nearPlane = g.camera.near_plane;
    float t = 0.15;
    float step = 0.35;
    [loop]
    for (uint i = 0u; i < pc.max_steps; ++i) {
        const float3 q = p + r * t;
        const float4 vq = mul(g.camera.view, float4(q, 1.0));
        if (vq.z > -nearPlane) {
            break;
        }
        const float4 clip = mul(g.camera.proj, float4(vq.xyz, 1.0));
        if (clip.w <= 0.0) {
            break;
        }
        const float2 ndc = clip.xy / clip.w;
        if (any(abs(ndc) > 1.0)) {
            break;
        }
        const uint2 sp = min(uint2((ndc * 0.5 + 0.5) * float2(g.render_size)), g.render_size - 1u);
        const float depth = depthTex[pc.depth_slot].Load(int3(int2(sp), 0));
        if (depth > 0.0) {
            const float sceneZ = nearPlane / depth;
            const float rayZ = -vq.z;
            if (rayZ >= sceneZ && rayZ - sceneZ < max(0.15, sceneZ * 0.06)) {
                const float4 prevClip = mul(g.prev_view_proj_unjittered, float4(q, 1.0));
                if (prevClip.w > 0.0) {
                    const float2 uv = prevClip.xy / prevClip.w * 0.5 + 0.5;
                    if (all(uv >= 0.0) && all(uv <= 1.0)) {
                        return tex[pc.color_slot].SampleLevel(smp[pc.sampler_slot], uv, 0.0).rgb;
                    }
                }
                return reflectionFallback(g, r);
            }
        }
        t += step;
        step *= 1.08;
        if (t > pc.max_distance) {
            break;
        }
    }
    return reflectionFallback(g, r);
}

float reflectionAo(GlobalData g, uint2 full)
{
    if (pc.ao_slot == 0u) {
        return 1.0;
    }
    const uint s = max(pc.ao_scale, 1u);
    const uint2 aoSize = max((uint2(g.render_size) + s - 1u) / s, uint2(1, 1));
    const uint2 q = min(full / s, aoSize - 1u);
    return aoTex[pc.ao_slot].Load(int3(int2(q), 0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void reflectionTrace(uint3 tid : SV_DispatchThreadID)
{
    const uint2 px = tid.xy;
    if (any(px >= uint2(pc.size_x, pc.size_y))) {
        return;
    }
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 full = min(uint2((float2(px) + 0.5) * float(pc.scale)), g.render_size - 1u);
    const uint id = visTex[pc.visbuffer_slot].Load(int3(int2(full), 0));
    if (id == INVALID_TRIANGLE_ID) {
        outTex[pc.out_slot][px] = float4(0.0, 0.0, 0.0, -1.0);
        return;
    }
    const TriangleGeometry geo = visgeo_triangle_data(id, g, pc.head, float2(full) + 0.5);
    const SurfaceSample s = evalSurfaceRT(g, geo);
    const float3 n = s.normal;
    const float3 v = normalize(g.camera.position - geo.worldPos);
    const float rough = clamp(s.roughness, MIN_ROUGHNESS, 1.0);
    // Clearcoat inputs for the reflection lobe split.
    const float3 nc = s.clearcoat_normal;
    const float coatF0 = iorF0(s.ior);
    const float coatW = clearcoatWeight(s.clearcoat, coatF0, dot(nc, v));
    const float coatRough = clamp(s.clearcoat_roughness, MIN_ROUGHNESS, 1.0);
    const uint seed = reflectionHash(px.x, px.y, g.frame_index);
    float3 r = n;
    if (rough <= pc.roughness_cut) {
        const float2 u = reflectionUintToFloat2(seed);
        r = reflectionSampleGGX(n, v, rough, u);
        if (dot(n, r) <= 0.0) {
            r = n;
        }
    }
    float3 radiance;
    float alpha = 1.0;
    bool traced = false;
    if ((pc.flags & REFLECTION_FLAG_TRACE) != 0u && rough <= pc.roughness_cut) {
        TraceParams tp;
        tp.max_bounces = 1u;
        tp.max_transmissive = 1u;
        tp.shadow_rays = g.enable_shadows != 0u ? 1u : 0u;
        tp.flags = TRACE_SKY | TRACE_PGI | TRACE_ALPHA;
        tp.min_roughness = MIN_ROUGHNESS;
        tp.max_distance = pc.max_distance;
        const float3 origin = geo.worldPos + geo.geometricNormal * (g.shadow_bias + 1.0e-4);
        const uint rayCount = max(pc.rays, 1u);
        float3 sumRadiance = float3(0.0);
        float sumHit = 0.0;
        uint hitCount = 0u;
        for (uint i = 0u; i < rayCount; ++i) {
            float3 dir = r;
            uint raySeed = seed;
            if (i > 0u) {
                raySeed = seed ^ (i * 0x9e3779b9u);
                const float2 u = reflectionUintToFloat2(raySeed);
                dir = reflectionSampleGGX(n, v, rough, u);
                if (dot(n, dir) <= 0.0) {
                    dir = n;
                }
            }
            const TraceResult hit = traceRadiance(g, origin, dir, tp, raySeed);
            sumRadiance += hit.radiance;
            if (hit.hit_distance > 0.0) {
                sumHit += hit.hit_distance;
                ++hitCount;
            }
        }
        radiance = sumRadiance * (1.0 / float(rayCount));
        alpha = hitCount > 0u ? saturate((sumHit / float(hitCount)) / max(pc.max_distance, 1.0e-3)) : 1.0;
        traced = true;
    } else if (rough <= pc.roughness_cut) {
        radiance = reflectionSsr(g, full, geo.worldPos + geo.geometricNormal * 1.0e-3, r);
    } else {
        radiance = reflectionFallback(g, r);
    }
    float3 coatRad = radiance;
    if (coatW > 0.0) {
        if (traced) {
            if ((pc.flags & REFLECTION_FLAG_DUAL_LOBE) != 0u && coatRough <= pc.roughness_cut) {
                float3 cr = nc;
                const float2 cu = reflectionUintToFloat2(seed ^ 0x9e3779b9u);
                cr = reflectionSampleGGX(nc, v, coatRough, cu);
                if (dot(nc, cr) <= 0.0) {
                    cr = nc;
                }
                TraceParams ctp;
                ctp.max_bounces = 1u;
                ctp.max_transmissive = 1u;
                ctp.shadow_rays = g.enable_shadows != 0u ? 1u : 0u;
                ctp.flags = TRACE_SKY | TRACE_PGI | TRACE_ALPHA;
                ctp.min_roughness = MIN_ROUGHNESS;
                ctp.max_distance = pc.max_distance;
                const float3 corigin = geo.worldPos + geo.geometricNormal * (g.shadow_bias + 1.0e-4);
                const TraceResult chit = traceRadiance(g, corigin, cr, ctp, seed ^ 0x517cc1b7u);
                coatRad = chit.radiance;
            } else {
                coatRad = radiance;
            }
        } else {
            float3 cr = nc;
            if (coatRough <= pc.roughness_cut) {
                const float2 cu = reflectionUintToFloat2(seed ^ 0x9e3779b9u);
                cr = reflectionSampleGGX(nc, v, coatRough, cu);
                if (dot(nc, cr) <= 0.0) {
                    cr = nc;
                }
                coatRad = reflectionSsr(g, full, geo.worldPos + geo.geometricNormal * 1.0e-3, cr);
            } else {
                coatRad = reflectionFallback(g, reflect(-v, nc));
            }
        }
    }

    const float NoV = saturate(dot(n, v));
    const float NoVc = saturate(dot(nc, v));
    const float3 f0 = specularF0Material(s.albedo, s.metalness, s.ior, s.specular_factor, s.specular_color);
    const float3 e = envBrdfApprox(f0, rough, NoV);
    const float3 eCoat = envBrdfApprox(float3(coatF0), coatRough, NoVc);
    const float ao = reflectionAo(g, full);
    const float3 baseWeighted = radiance * e * gtaoMultiBounce(ao, f0);
    float3 weighted = baseWeighted;
    if (coatW > 0.0) {
        const float3 coatWeighted = coatRad * eCoat * gtaoMultiBounce(ao, float3(coatF0));
        weighted = lerp(baseWeighted * clearcoatBaseScale(coatW), coatWeighted, coatW);
    }
    outTex[pc.out_slot][px] = float4(weighted, alpha);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void reflectionTemporal(uint3 tid : SV_DispatchThreadID)
{
    const uint2 px = tid.xy;
    if (any(px >= uint2(pc.size_x, pc.size_y))) {
        return;
    }
    const float4 current = tex[pc.src_slot].Load(int3(int2(px), 0));
    if (current.a < 0.0) {
        outTex[pc.out_slot][px] = float4(0.0, 0.0, 0.0, -1.0);
        return;
    }
    if ((pc.flags & REFLECTION_FLAG_HISTORY_VALID) == 0u) {
        outTex[pc.out_slot][px] = current;
        return;
    }
    const float2 full = (float2(px) + 0.5) * float(pc.scale);
    const float2 velocity = velocityTex[pc.velocity_slot].Load(int3(int2(min(uint2(full), uint2(bmLoadGlobals(pc.globals).render_size) - 1u)), 0));
    const float2 prev = (float2(px) + 0.5 - velocity / float(pc.scale)) / float2(pc.size_x, pc.size_y);
    if (any(prev < 0.0) || any(prev > 1.0)) {
        outTex[pc.out_slot][px] = current;
        return;
    }

    float3 lo = float3(1.0e9, 1.0e9, 1.0e9);
    float3 hi = float3(-1.0e9, -1.0e9, -1.0e9);
    float3 sum = float3(0.0, 0.0, 0.0);
    float3 sum2 = float3(0.0, 0.0, 0.0);
    uint count = 0u;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            const int2 q = clamp(int2(px) + int2(dx, dy), int2(0, 0), int2(pc.size_x, pc.size_y) - 1);
            const float4 tap = tex[pc.src_slot].Load(int3(q, 0));
            if (tap.a < 0.0) {
                continue;
            }
            lo = min(lo, tap.rgb);
            hi = max(hi, tap.rgb);
            sum += tap.rgb;
            sum2 += tap.rgb * tap.rgb;
            ++count;
        }
    }
    if (count == 0u) {
        outTex[pc.out_slot][px] = current;
        return;
    }
    const float3 mean = sum / float(count);
    const float3 sigma = sqrt(max(sum2 / float(count) - mean * mean, 0.0));
    const float3 boxLo = max(lo, mean - 1.25 * sigma);
    const float3 boxHi = min(hi, mean + 1.25 * sigma);
    float3 history = tex[pc.history_slot].SampleLevel(smp[pc.sampler_slot], prev, 0.0).rgb;
    history = clamp(history, boxLo, boxHi);
    const float blend = saturate(pc.blend);
    outTex[pc.out_slot][px] = float4(lerp(current.rgb, history, blend), current.a);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void reflectionSpatial(uint3 tid : SV_DispatchThreadID)
{
    const uint2 px = tid.xy;
    if (any(px >= uint2(pc.size_x, pc.size_y))) {
        return;
    }
    const float4 centre = tex[pc.src_slot].Load(int3(int2(px), 0));
    if (centre.a < 0.0) {
        outTex[pc.out_slot][px] = float4(0.0, 0.0, 0.0, -1.0);
        return;
    }
    const uint2 fullC = min(uint2((float2(px) + 0.5) * float(pc.scale)), uint2(bmLoadGlobals(pc.globals).render_size) - 1u);
    const uint2 halfC = min(fullC / 2u, max(uint2(bmLoadGlobals(pc.globals).render_size) / 2u, uint2(1, 1)) - 1u);
    const float depthC = tex[pc.depth_half_slot].Load(int3(int2(halfC), 0)).x;
    const float3 normalC = tex[pc.normal_half_slot].Load(int3(int2(halfC), 0)).xyz;
    float3 sum = centre.rgb * 0.25;
    float alphaSum = centre.a * 0.25;
    float weightSum = 0.25;
    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            const int2 q = int2(px) + int2(dx, dy) * int(max(pc.step, 1u));
            if (q.x < 0 || q.y < 0 || q.x >= int(pc.size_x) || q.y >= int(pc.size_y)) {
                continue;
            }
            const float4 tap = tex[pc.src_slot].Load(int3(q, 0));
            if (tap.a < 0.0) {
                continue;
            }
            const uint2 fullT = min(uint2((float2(q) + 0.5) * float(pc.scale)), uint2(bmLoadGlobals(pc.globals).render_size) - 1u);
            const uint2 halfT = min(fullT / 2u, max(uint2(bmLoadGlobals(pc.globals).render_size) / 2u, uint2(1, 1)) - 1u);
            const float depthT = tex[pc.depth_half_slot].Load(int3(int2(halfT), 0)).x;
            const float3 normalT = tex[pc.normal_half_slot].Load(int3(int2(halfT), 0)).xyz;
            const float dz = abs(depthT - depthC);
            const float wDepth = exp(-dz / max(0.05 * depthC, 0.02));
            const float wNormal = pow(saturate(dot(normalC, normalT)), 16.0);
            const float wHit = exp(-abs(tap.a - centre.a) / max(0.1 * centre.a, 0.01));
            const float w = wDepth * wNormal * wHit;
            sum += tap.rgb * w;
            alphaSum += tap.a * w;
            weightSum += w;
        }
    }
    outTex[pc.out_slot][px] = float4(sum / max(weightSum, 1.0e-5), alphaSum / max(weightSum, 1.0e-5));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void reflectionUpsample(uint3 tid : SV_DispatchThreadID)
{
    const uint2 px = tid.xy;
    if (any(px >= uint2(pc.size_x, pc.size_y))) {
        return;
    }
    GlobalData g = bmLoadGlobals(pc.globals);
    const float depthC = depthTex[pc.depth_slot].Load(int3(int2(px), 0));
    if (depthC <= 0.0) {
        outTex[pc.out_slot][px] = float4(0.0, 0.0, 0.0, -1.0);
        return;
    }
    const float viewC = g.camera.near_plane / depthC;
    const uint2 halfC = min(px / 2u, max(uint2(g.render_size) / 2u, uint2(1, 1)) - 1u);
    const float3 normalC = tex[pc.normal_half_slot].Load(int3(int2(halfC), 0)).xyz;
    const float2 base = (float2(px) + 0.5) / float(pc.scale) - 0.5;
    const int2 b = int2(floor(base));
    const float2 f = frac(base);
    float3 sum = float3(0.0, 0.0, 0.0);
    float alphaSum = 0.0;
    float weightSum = 0.0;
    [unroll]
    for (int oy = 0; oy <= 1; ++oy) {
        [unroll]
        for (int ox = 0; ox <= 1; ++ox) {
            const int2 q = clamp(b + int2(ox, oy), int2(0, 0), int2(pc.size_x, pc.size_y) - 1);
            const float4 tap = tex[pc.src_slot].Load(int3(q, 0));
            if (tap.a < 0.0) {
                continue;
            }
            const uint2 tapFull = min(uint2((float2(q) + 0.5) * float(pc.scale)), uint2(g.render_size) - 1u);
            const float tapDepth = depthTex[pc.depth_slot].Load(int3(int2(tapFull), 0));
            if (tapDepth <= 0.0) {
                continue;
            }
            const float viewT = g.camera.near_plane / tapDepth;
            const uint2 halfT = min(tapFull / 2u, max(uint2(g.render_size) / 2u, uint2(1, 1)) - 1u);
            const float3 normalT = tex[pc.normal_half_slot].Load(int3(int2(halfT), 0)).xyz;
            const float wDepth = exp(-abs(viewT - viewC) / max(0.05 * viewC, 0.02));
            const float wNormal = pow(saturate(dot(normalC, normalT)), 16.0);
            const float wBilinear = (ox == 1 ? f.x : 1.0 - f.x) * (oy == 1 ? f.y : 1.0 - f.y);
            const float w = wBilinear * wDepth * wNormal;
            sum += tap.rgb * w;
            alphaSum += tap.a * w;
            weightSum += w;
        }
    }
    if (weightSum <= 1.0e-5) {
        outTex[pc.out_slot][px] = float4(0.0, 0.0, 0.0, -1.0);
        return;
    }
    outTex[pc.out_slot][px] = float4(sum / weightSum, alphaSum / weightSum);
}
