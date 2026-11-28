#pragma once

static const float TAA_BLEND_STATIC = 0.1;
static const float TAA_BLEND_MOVING = 0.3;
static const float TAA_MOTION_REF_PIXELS = 8.0;
static const float TAA_INVALID_VELOCITY = 1.0e4;
static const float TAA_MIN_CLIP_W = 1.0e-3;
static const float TAA_MAX_COMPRESSED_LUMA = 0.999995;

float taaLuma(float3 rgb)
{
    return dot(rgb, float3(0.2126, 0.7152, 0.0722));
}

float3 rgbToYCoCg(float3 c)
{
    return float3(0.25 * c.x + 0.5 * c.y + 0.25 * c.z, 0.5 * c.x - 0.5 * c.z, -0.25 * c.x + 0.5 * c.y - 0.25 * c.z);
}

float3 yCoCgToRgb(float3 c)
{
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

float3 taaCompress(float3 rgb)
{
    return rgb / (1.0 + taaLuma(rgb));
}

float3 taaUncompress(float3 rgb)
{
    return rgb / (1.0 - min(taaLuma(rgb), TAA_MAX_COMPRESSED_LUMA));
}

float taaBlendWeight(float velocityPixels, bool historyValid)
{
    if (!historyValid) {
        return 1.0;
    }
    const float motion = isnan(velocityPixels) ? 1.0 : clamp(velocityPixels / TAA_MOTION_REF_PIXELS, 0.0, 1.0);
    return TAA_BLEND_STATIC + (TAA_BLEND_MOVING - TAA_BLEND_STATIC) * motion;
}

float3 clipTowardsBoxCenter(float3 sample, float3 center, float3 extent)
{
    const float3 v = sample - center;
    const float3 ratio = abs(v) / max(extent, float3(1.0e-6, 1.0e-6, 1.0e-6));
    const float m = max(ratio.x, max(ratio.y, ratio.z));
    return m > 1.0 ? center + v / m : sample;
}

float4 catmullRomBilinearTaps(float t)
{
    const float t2 = t * t;
    const float t3 = t2 * t;
    const float w0 = -0.5 * t3 + t2 - 0.5 * t;
    const float w1 = 1.5 * t3 - 2.5 * t2 + 1.0;
    const float w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t;
    const float w3 = 0.5 * t3 - 0.5 * t2;
    const float w12 = w1 + w2;
    return float4(w0, w12, w3, w2 / w12);
}

float2 reprojectionVelocityH(float4 world, float4x4 viewProj, float4x4 prevViewProj, float2 size)
{
    const float4 cur = mul(viewProj, world);
    const float4 prev = mul(prevViewProj, world);
    if (!(prev.w > TAA_MIN_CLIP_W) || !(cur.w > TAA_MIN_CLIP_W)) {
        return float2(TAA_INVALID_VELOCITY, TAA_INVALID_VELOCITY);
    }
    return (cur.xy / cur.w - prev.xy / prev.w) * 0.5 * size;
}

float2 reprojectionVelocityPrevH(float4 world, float4 prevWorld, float4x4 viewProj, float4x4 prevViewProj, float2 size)
{
    const float4 cur = mul(viewProj, world);
    const float4 prev = mul(prevViewProj, prevWorld);
    if (!(prev.w > TAA_MIN_CLIP_W) || !(cur.w > TAA_MIN_CLIP_W)) {
        return float2(TAA_INVALID_VELOCITY, TAA_INVALID_VELOCITY);
    }
    return (cur.xy / cur.w - prev.xy / prev.w) * 0.5 * size;
}
