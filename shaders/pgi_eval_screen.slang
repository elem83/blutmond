// Probe GI, pass 3: evaluate the probe GI for the half resolution GBuffer pixels (one thread per half resolution texel, which
// represents full-resolution pixel (2x, 2y), see gen_gbuffer.slang) into PgiData::gi_half (RGBA16F: rgb = cosine weighted average
// incoming radiance around the normal, a = probe confidence). shade_opaque.slang upsamples it bilaterally (depth + normal weights),
// so the eight probe lookups per pixel cost a quarter of the pixels and live in their own low register shader.
// The GBuffer has no geometric normal: the shading normal serves as both (the sample offset only has to leave the surface).
// Structure after Timberdoodle's pgi_eval_screen_irradiance.hlsl (half resolution screen irradiance; Copyright 2023 Patrick Ahrens,
// Matej Sakmary, Apache License 2.0).
#include "common/buffer_heap.slang"
#include "common/pgi.slang"
#include "../src/shared/shading.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<PgiPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] PgiPush pc;
#endif

[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> giImg[];

[shader("compute")]
[numthreads(8, 8, 1)]
void pgiEvalScreen(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    PgiData* d = g.pgi;
    const uint2 halfSize = (g.render_size + 1u) / 2u;
    if (any(tid.xy >= halfSize)) {
        return;
    }
    const float viewZ = tex[NonUniformResourceIndex(pc.gbuf_depth_slot)].Load(int3(int2(tid.xy), 0)).x;
    if (!(viewZ > 0.0)) {
        giImg[NonUniformResourceIndex(d->gi_half_storage)][tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    const float3 N = normalize(tex[NonUniformResourceIndex(pc.gbuf_normal_slot)].Load(int3(int2(tid.xy), 0)).xyz);
    const float2 pixelCenter = float2(tid.xy * 2u) + 0.5;
    const float2 ndc = pixelCenter / float2(g.render_size) * 2.0 - 1.0;
    const float4 v = mul(g.camera.inv_proj, float4(ndc, g.camera.near_plane / viewZ, 1.0));
    const float3 viewPos = v.xyz / v.w;
    const float3 worldPos = g.camera.position + mul(viewPos, (float3x3)g.camera.view);  // the view matrix is rigid: v * R = R^T v
    const float3 V = normalize(g.camera.position - worldPos);
    float3 spec;
    float conf;
    float3 gi = pgiSampleRadiance(g, worldPos, N, N, V, N, false, true, spec, conf);
    const float3 fillSky = ambientRadiance(N, g.ambient, g);
    const float3 fillWarm = dot(fillSky, float3(0.2126, 0.7152, 0.0722)) * float3(1.0, 0.92, 0.82);
    gi += lerp(fillSky, fillWarm, 0.5) * d->ambient_fill;
    giImg[NonUniformResourceIndex(d->gi_half_storage)][tid.xy] = float4(gi, conf);
}
