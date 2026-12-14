#include "common/buffer_heap.slang"
#include "common/globals.slang"
#include "common/bindless.slang"
#include "common/frame_exposure.slang"
#include "../src/shared/bloom.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<BloomPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] BloomPush pc;
#endif

[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> bloomImg[];

float3 fetch(float2 uv)
{
    return tex[pc.src_slot].SampleLevel(smp[pc.sampler_slot], uv, float(pc.src_mip)).rgb;
}

float lumaOf(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 sanitize(float3 c)
{
    const bool3 ok = isfinite(c);
    return select(ok, clamp(c, 0.0, 60000.0), float3(0.0, 0.0, 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void bloomDown(uint3 tid : SV_DispatchThreadID)
{
    const uint2 px = tid.xy;
    if (any(px >= pc.dst_size)) {
        return;
    }
    const float2 t = 1.0 / float2(pc.src_size);
    const float2 uv = (float2(px) * 2.0 + 1.0) * t;  // the edge between source texels 2x and 2x + 1 (see the header)
    // Same order as kBloomDownTapOffsets: a b c / d e f / g h i, then j k l m.
    const float3 a = fetch(uv + t * float2(-2.0, 2.0));
    const float3 b = fetch(uv + t * float2(0.0, 2.0));
    const float3 c = fetch(uv + t * float2(2.0, 2.0));
    const float3 d = fetch(uv + t * float2(-2.0, 0.0));
    const float3 e = fetch(uv);
    const float3 f = fetch(uv + t * float2(2.0, 0.0));
    const float3 g = fetch(uv + t * float2(-2.0, -2.0));
    const float3 h = fetch(uv + t * float2(0.0, -2.0));
    const float3 i = fetch(uv + t * float2(2.0, -2.0));
    const float3 j = fetch(uv + t * float2(-1.0, 1.0));
    const float3 k = fetch(uv + t * float2(1.0, 1.0));
    const float3 l = fetch(uv + t * float2(-1.0, -1.0));
    const float3 m = fetch(uv + t * float2(1.0, -1.0));
    float3 result;
    if ((pc.flags & BLOOM_FLAG_KARIS) != 0u) {
        const float exposure = !bmIsNull(pc.globals) ? frameExposure(bmLoadGlobals(pc.globals)) : 1.0;  // no globals (the bloom selftest): exposure 1
        const float3 g0 = sanitize((a + b + d + e) * 0.25);
        const float3 g1 = sanitize((b + c + e + f) * 0.25);
        const float3 g2 = sanitize((d + e + g + h) * 0.25);
        const float3 g3 = sanitize((e + f + h + i) * 0.25);
        const float3 g4 = sanitize((j + k + l + m) * 0.25);
        const float w0 = 0.125 / (1.0 + lumaOf(g0) * exposure);
        const float w1 = 0.125 / (1.0 + lumaOf(g1) * exposure);
        const float w2 = 0.125 / (1.0 + lumaOf(g2) * exposure);
        const float w3 = 0.125 / (1.0 + lumaOf(g3) * exposure);
        const float w4 = 0.5 / (1.0 + lumaOf(g4) * exposure);
        result = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
    } else {
        result = (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + e * 0.125 + (j + k + l + m) * 0.125;
    }
    bloomImg[pc.dst_slot][px] = float4(result, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void bloomUp(uint3 tid : SV_DispatchThreadID)
{
    const uint2 px = tid.xy;
    if (any(px >= pc.dst_size)) {
        return;
    }
    const float2 t = 1.0 / float2(pc.src_size);
    const float2 uv = (float2(px) + 0.5) * 0.5 * t;  // the centre of destination texel x lies at (x + 0.5) / 2 in source texels
    const float3 tent = (fetch(uv + t * float2(-1.0, 1.0)) + fetch(uv + t * float2(1.0, 1.0)) + fetch(uv + t * float2(-1.0, -1.0)) +
                         fetch(uv + t * float2(1.0, -1.0))) * (1.0 / 16.0) +
                        (fetch(uv + t * float2(0.0, 1.0)) + fetch(uv + t * float2(-1.0, 0.0)) + fetch(uv + t * float2(1.0, 0.0)) +
                         fetch(uv + t * float2(0.0, -1.0))) * (2.0 / 16.0) +
                        fetch(uv) * (4.0 / 16.0);
    const float3 own = bloomImg[pc.dst_slot][px].rgb;
    bloomImg[pc.dst_slot][px] = float4(lerp(own, tent, pc.blend), 1.0);
}
