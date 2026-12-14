#include "common/buffer_heap.slang"
#include "common/globals.slang"
#include "common/bindless.slang"
#include "common/taa_math.slang"
#include "../src/shared/taa.inl"
#include "../src/shared/taa_transparent.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<TaaPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] TaaPush pc;
#endif

[[vk::binding(0, 0)]] Texture2D<float> depthTex[];
[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outImg[];

static const float TAA_VARIANCE_GAMMA = 1.25;
// Accumulated sample count per pixel, stored in the history alpha. The blend weight is derived from it (1/(n+1)), so a converged
// pixel keeps ~94 % of its history while a disoccluded one restarts near 50 % - that is what separates "stable" from "smeared".
// This is the UE4 PostProcessTemporalCommon scheme; 32 is its ceiling and costs nothing here.
static const float TAA_MAX_HISTORY_LENGTH = 32.0;
static const float TAA_ANTI_FLICKER_WEIGHT = 0.04;
static const float TAA_MOTION_CURRENT_WEIGHT = 0.16;
static const float TAA_MOTION_FULL_WEIGHT_PIXELS = 2.0;
static const float TAA_MAX_CURRENT_WEIGHT = 0.25;
static const float TAA_CURRENT_TENT_WEIGHT = 0.5;

float3 clipSegmentToBox(float3 currentColor, float3 historyColor, float3 lo, float3 hi)
{
    const float3 d = historyColor - currentColor;
    float tEnter = 0.0;
    float tExit = 1.0;
    [unroll]
    for (int c = 0; c < 3; ++c) {
        if (abs(d[c]) < 1.0e-6) {
            continue;  // parallel to this slab: either always inside (current is inside by construction) or degenerate
        }
        const float t0 = (lo[c] - currentColor[c]) / d[c];
        const float t1 = (hi[c] - currentColor[c]) / d[c];
        tEnter = max(tEnter, min(t0, t1));
        tExit = min(tExit, max(t0, t1));
    }
    return currentColor + d * clamp(tExit, tEnter, 1.0);
}

float3 sanitize(float3 c)
{
    c = select(isnan(c) || isinf(c), float3(0.0, 0.0, 0.0), c);
    return clamp(c, 0.0, 60000.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void taaResolve(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 px = tid.xy;
    if (any(px >= g.render_size)) {
        return;
    }
    const int2 ip = int2(px);
    const int2 hi = int2(g.render_size) - 1;
    const float2 size = float2(g.render_size);

    float3 moment1 = float3(0.0, 0.0, 0.0);
    float3 moment2 = float3(0.0, 0.0, 0.0);
    float3 boxMin = float3(1.0e9, 1.0e9, 1.0e9);
    float3 boxMax = float3(-1.0e9, -1.0e9, -1.0e9);
    float closest = 0.0;
    int2 closestOffset = int2(0, 0);
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            const int2 q = clamp(ip + int2(dx, dy), int2(0, 0), hi);
            const float3 k = taaCompress(sanitize(tex[pc.hdr_slot].Load(int3(q, 0)).rgb));
            const float3 y = rgbToYCoCg(k);
            moment1 += y;
            moment2 += y * y;
            boxMin = min(boxMin, y);
            boxMax = max(boxMax, y);
            const float depth = depthTex[pc.depth_slot].Load(int3(q, 0));
            if (depth > closest) {
                closest = depth;
                closestOffset = int2(dx, dy);
            }
        }
    }
    const float3 currentTent = (taaCompress(sanitize(tex[pc.hdr_slot].Load(int3(ip, 0)).rgb)) * 4.0 +
                            taaCompress(sanitize(tex[pc.hdr_slot].Load(int3(clamp(ip + int2(-1, 0), int2(0, 0), hi), 0)).rgb)) +
                            taaCompress(sanitize(tex[pc.hdr_slot].Load(int3(clamp(ip + int2(1, 0), int2(0, 0), hi), 0)).rgb)) +
                            taaCompress(sanitize(tex[pc.hdr_slot].Load(int3(clamp(ip + int2(0, -1), int2(0, 0), hi), 0)).rgb)) +
                            taaCompress(sanitize(tex[pc.hdr_slot].Load(int3(clamp(ip + int2(0, 1), int2(0, 0), hi), 0)).rgb))) / 8.0;
    const float3 currentCentre = taaCompress(sanitize(tex[pc.hdr_slot].Load(int3(ip, 0)).rgb));
    const float3 current = lerp(currentCentre, currentTent, TAA_CURRENT_TENT_WEIGHT);

    float2 velocity = tex[pc.velocity_slot].Load(int3(clamp(ip + closestOffset, int2(0, 0), hi), 0)).xy;
    float reactive = 0.0;
    if ((pc.flags & TAA_FLAG_TRANSPARENT) != 0u) {
        reactive = tex[pc.reactive_slot].Load(int3(ip, 0)).x;
        if (glassUsesVelocity(reactive)) {
            velocity = tex[pc.velocity_transparent_slot].Load(int3(ip, 0)).xy;
        }
    }
    const float2 historyPx = float2(ip) + 0.5 - velocity;
    bool valid = (pc.flags & TAA_FLAG_HISTORY_VALID) != 0u && all(abs(velocity) < TAA_INVALID_VELOCITY * 0.5) &&
                 all(historyPx > 0.0) && all(historyPx < size);

    float3 result = current;
    float diagnostic = -1.0;
    float nextLength = 1.0;  // this frame is the pixel's first sample
    if (valid) {
        // Catmull-Rom history, 5 bilinear taps (corner taps dropped, weights renormalised).
        const float2 pos = historyPx - 0.5;  // texel coordinates (texel centres at integers)
        const float2 base = floor(pos);
        const float2 t = pos - base;
        const float4 tx = catmullRomBilinearTaps(t.x);
        const float4 ty = catmullRomBilinearTaps(t.y);
        const float2 inv = 1.0 / size;
        const float2 p0 = (base - 1.0 + 0.5) * inv;
        const float2 p3 = (base + 2.0 + 0.5) * inv;
        const float2 p12 = (base + float2(tx.w, ty.w) + 0.5) * inv;
        const SamplerState s = smp[pc.sampler_slot];
        const Texture2D<float4> history = tex[pc.history_slot];
        float3 sum = float3(0.0, 0.0, 0.0);
        float wsum = 0.0;
        {
            const float w = tx.y * ty.x;
            sum += taaCompress(sanitize(history.SampleLevel(s, float2(p12.x, p0.y), 0.0).rgb)) * w;
            wsum += w;
        }
        {
            const float w = tx.x * ty.y;
            sum += taaCompress(sanitize(history.SampleLevel(s, float2(p0.x, p12.y), 0.0).rgb)) * w;
            wsum += w;
        }
        {
            const float w = tx.y * ty.y;
            sum += taaCompress(sanitize(history.SampleLevel(s, p12, 0.0).rgb)) * w;
            wsum += w;
        }
        {
            const float w = tx.z * ty.y;
            sum += taaCompress(sanitize(history.SampleLevel(s, float2(p3.x, p12.y), 0.0).rgb)) * w;
            wsum += w;
        }
        {
            const float w = tx.y * ty.z;
            sum += taaCompress(sanitize(history.SampleLevel(s, float2(p12.x, p3.y), 0.0).rgb)) * w;
            wsum += w;
        }
        const float3 historyColor = max(sum / wsum, 0.0);  // Catmull-Rom has negative lobes
        const float historyAlpha = history.SampleLevel(s, historyPx / size, 0.0).a;

        // Variance clipping in YCoCg (box intersected with the neighbourhood min / max).
        const float3 mean = moment1 / 9.0;
        const float3 sigma = sqrt(max(moment2 / 9.0 - mean * mean, 0.0));
        const float3 lo = max(mean - TAA_VARIANCE_GAMMA * sigma, boxMin);
        const float3 hiBox = min(mean + TAA_VARIANCE_GAMMA * sigma, boxMax);
        const float3 historyY = rgbToYCoCg(historyColor);
        const float3 currentY = rgbToYCoCg(current);
        const float3 rectifiedY = clipSegmentToBox(currentY, historyY, lo, hiBox);

        diagnostic = saturate(length(historyY - rectifiedY) * 4.0);

        const float historyLength = clamp(historyAlpha * TAA_MAX_HISTORY_LENGTH, 0.0, TAA_MAX_HISTORY_LENGTH);
        const float motion = saturate(length(velocity) / TAA_MOTION_FULL_WEIGHT_PIXELS);
        float alpha = max(1.0 / (historyLength + 1.0), TAA_ANTI_FLICKER_WEIGHT + TAA_MOTION_CURRENT_WEIGHT * motion);
        alpha = min(alpha, TAA_MAX_CURRENT_WEIGHT);  // a fully current frame is an aliased frame
        alpha = glassBlendAlpha(alpha, reactive);
        result = lerp(yCoCgToRgb(rectifiedY), current, alpha);
        nextLength = min(historyLength + 1.0, TAA_MAX_HISTORY_LENGTH);
    }
    // Alpha carries this pixel's accumulated sample count (UE4 layout); the rejection view is derived from it.
    outImg[pc.out_slot][px] = float4(taaUncompress(max(result, 0.0)), nextLength / TAA_MAX_HISTORY_LENGTH);
}
