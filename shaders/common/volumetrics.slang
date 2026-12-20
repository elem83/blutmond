#pragma once
#include "buffer_heap.slang"
#include "../../src/shared/volumetrics.inl"

static const float VOL_PI = 3.14159265359;
static const float VOL_MIN_EPS = 1.0e-5;

float volSliceToDepth(float slice01, float nearZ, float farZ)
{
    const float n = max(nearZ, 1.0e-4);
    const float f = max(farZ, n + 1.0e-3);
    return n * pow(f / n, saturate(slice01));
}

float volDepthToSlice(float depth, float nearZ, float farZ)
{
    const float n = max(nearZ, 1.0e-4);
    const float f = max(farZ, n + 1.0e-3);
    const float d = clamp(depth, n, f);
    return log(d / n) / log(f / n);
}

float volLinearizeDepth(float z, float nearZ)
{
    return nearZ / max(z, 1.0e-6);
}

float volPhaseHG(float cosTheta, float g)
{
    const float gg = clamp(g, -0.95, 0.95);
    const float g2 = gg * gg;
    const float denom = max(1.0 + g2 - 2.0 * gg * cosTheta, 1.0e-4);
    return (1.0 - g2) / (4.0 * VOL_PI * denom * sqrt(denom));
}

float3 volReconstructWorld(GlobalData g, float2 uv, float viewZ)
{
    const float2 ndc = uv * 2.0 - 1.0;
    const float c00 = g.camera.proj[0][0];
    const float c11 = g.camera.proj[1][1];
    const float3 viewPos = float3(ndc.x * viewZ / c00, ndc.y * viewZ / c11, -viewZ);
    const float3x3 invRot = transpose((float3x3)g.camera.view);
    const float3 t = float3(g.camera.view[0][3], g.camera.view[1][3], g.camera.view[2][3]);
    return mul(invRot, viewPos - t);
}

float3 volWorldToPrevUvw(GlobalData g, float3 worldPos, float nearZ, float farZ)
{
    const float4 prevView = mul(g.camera_prev.view, float4(worldPos, 1.0));
    const float prevDepth = -prevView.z;
    if (prevDepth <= nearZ) {
        return float3(-1.0, -1.0, -1.0);
    }
    const float4 prevClip = mul(g.camera_prev.proj, prevView);
    if (prevClip.w <= 1.0e-5) {
        return float3(-1.0, -1.0, -1.0);
    }
    const float2 prevUv = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
    const float prevW = volDepthToSlice(prevDepth, nearZ, farZ);
    return float3(prevUv, prevW);
}

float volHash31(float3 p)
{
    p = frac(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return frac((p.x + p.y) * p.z);
}

float volNoise3(float3 p)
{
    const float3 i = floor(p);
    const float3 f = frac(p);
    const float3 u = f * f * (3.0 - 2.0 * f);
    const float n000 = volHash31(i + float3(0.0, 0.0, 0.0));
    const float n100 = volHash31(i + float3(1.0, 0.0, 0.0));
    const float n010 = volHash31(i + float3(0.0, 1.0, 0.0));
    const float n110 = volHash31(i + float3(1.0, 1.0, 0.0));
    const float n001 = volHash31(i + float3(0.0, 0.0, 1.0));
    const float n101 = volHash31(i + float3(1.0, 0.0, 1.0));
    const float n011 = volHash31(i + float3(0.0, 1.0, 1.0));
    const float n111 = volHash31(i + float3(1.0, 1.0, 1.0));
    const float nx00 = lerp(n000, n100, u.x);
    const float nx10 = lerp(n010, n110, u.x);
    const float nx01 = lerp(n001, n101, u.x);
    const float nx11 = lerp(n011, n111, u.x);
    const float nxy0 = lerp(nx00, nx10, u.y);
    const float nxy1 = lerp(nx01, nx11, u.y);
    return lerp(nxy0, nxy1, u.z);
}

float volFbm3(float3 p)
{
    float sum = 0.0;
    float amp = 0.5;
    float freq = 1.0;
    [unroll]
    for (int i = 0; i < 3; ++i) {
        sum += amp * volNoise3(p * freq);
        freq *= 2.03;
        amp *= 0.5;
    }
    return sum;
}

float volShapeMask(FogVolume v, float3 localPos)
{
    const float falloff = max(v.edge_falloff, 1.0e-4);
    if (v.shape == FOG_VOLUME_SPHERE) {
        const float d = length(localPos);
        if (d >= 1.0) {
            return 0.0;
        }
        return smoothstep(1.0, 1.0 - falloff, d);
    }
    if (v.shape == FOG_VOLUME_CYLINDER) {
        const float r = length(localPos.xz);
        const float ay = abs(localPos.y);
        if (r >= 1.0 || ay >= 1.0) {
            return 0.0;
        }
        return smoothstep(1.0, 1.0 - falloff, r) * smoothstep(1.0, 1.0 - falloff, ay);
    }
    const float3 a = abs(localPos);
    if (a.x >= 1.0 || a.y >= 1.0 || a.z >= 1.0) {
        return 0.0;
    }
    const float3 m = smoothstep(float3(1.0), float3(1.0 - falloff), a);
    return m.x * m.y * m.z;
}

struct VolMediumSample {
    float density;
    float3 albedo;
    float3 emission;
    float anisotropy;
};

VolMediumSample volSampleMedium(GlobalData g, VolumetricData vd, float3 worldPos)
{
    VolMediumSample m;
    const float heightTerm = exp(-max(worldPos.y - vd.base_height, 0.0) * max(vd.height_falloff, 0.0));
    m.density = max(vd.global_density, 0.0) * heightTerm;
    m.albedo = vd.global_color;
    m.emission = float3(0.0);
    m.anisotropy = vd.anisotropy;

    if (!bmIsNull(vd.volumes) && vd.volume_count > 0u) {
        const uint count = min(vd.volume_count, MAX_FOG_VOLUMES);
        for (uint i = 0u; i < count; ++i) {
            const FogVolume v = bmLoadFogVolume(vd.volumes, i);
            const float3 lp = transformPoint(v.world_to_local, worldPos);
            float mask = volShapeMask(v, lp);
            if (mask <= 0.0) {
                continue;
            }
            if ((v.flags & FOG_VOLUME_FLAG_HEIGHT_FALLOFF) != 0u) {
                mask *= exp(-max(worldPos.y - v.base_height, 0.0) * max(v.height_falloff, 0.0));
            }
            if ((v.flags & FOG_VOLUME_FLAG_NOISE) != 0u && v.noise_strength > 0.0) {
                const float3 np = worldPos * max(v.noise_scale, 0.01) + v.noise_speed * g.time;
                const float n = volFbm3(np);
                mask *= saturate(lerp(1.0, n * 1.8, v.noise_strength));
            }
            const float vdDensity = max(v.density, 0.0) * mask;
            const float blend = saturate(v.blend * mask);
            if ((v.flags & FOG_VOLUME_FLAG_ADDITIVE) != 0u) {
                const float total = m.density + vdDensity;
                if (total > VOL_MIN_EPS) {
                    const float w = vdDensity / total;
                    m.albedo = lerp(m.albedo, v.color, w);
                    m.anisotropy = lerp(m.anisotropy, v.anisotropy, w);
                }
                m.density = total;
                m.emission += v.emission * mask;
            } else {
                m.density = lerp(m.density, max(v.density, 0.0), blend);
                m.albedo = lerp(m.albedo, v.color, blend);
                m.anisotropy = lerp(m.anisotropy, v.anisotropy, blend);
                m.emission = lerp(m.emission, v.emission, blend);
            }
        }
    }

    m.density = clamp(m.density, 0.0, max(vd.max_extinction, 0.01));
    return m;
}
