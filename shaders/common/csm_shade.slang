#pragma once
#include "bindless.slang"
#include "blue_noise.slang"
#include "shadow_math.slang"
#include "../../src/shared/csm.inl"

float csmSampleDepth(BMRef c, uint cascade, float2 uv)
{
    uv = clamp(uv, float2(0.0, 0.0), float2(1.0, 1.0));
    const CsmData cd = bmLoadCsmData(c);
    const uint slot = cd.depth_slots[cascade];
    const uint samp = cd.sampler_slot != 0u ? cd.sampler_slot : 0u;
    return tex[NonUniformResourceIndex(slot)].SampleLevel(smp[NonUniformResourceIndex(samp)], uv, 0.0).x;
}

float csmCompare(BMRef c, uint cascade, float2 uv, float receiverDepth)
{
    const float stored = csmSampleDepth(c, cascade, uv);
    return receiverDepth >= stored ? 1.0 : 0.0;
}

float csmVisibility(BMRef c, GlobalData g, uint2 px, float3 P, float3 Ng)
{
    if (bmIsNull(c)) {
        return 1.0;
    }
    const CsmData cd = bmLoadCsmData(c);
    const float viewZ = -mul(g.camera.view, float4(P, 1.0)).z;
    uint cascade = cd.cascade_count;
    [loop]
    for (uint i = 0u; i < cd.cascade_count; ++i) {
        if (viewZ <= cd.splits[i]) {
            cascade = i;
            break;
        }
    }
    if (cascade >= cd.cascade_count) {
        return 1.0;
    }
    const float4 lp = mul(cd.cascades[cascade].view_proj, float4(P, 1.0));
    if (!(lp.w > 0.0)) {
        return 1.0;
    }
    const float3 ndc = lp.xyz / lp.w;
    const float2 uv = float2(ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5);
    const float receiverDepth = ndc.z;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || receiverDepth < 0.0 || receiverDepth > 1.0) {
        return 1.0;
    }
    const float bias = cd.cascades[cascade].texel_world * 1.5 + g.shadow_bias;
    const float3 Pb = P + Ng * bias;
    const float4 lpb = mul(cd.cascades[cascade].view_proj, float4(Pb, 1.0));
    const float3 ndcB = lpb.xyz / lpb.w;
    const float2 uvB = float2(ndcB.x * 0.5 + 0.5, ndcB.y * 0.5 + 0.5);
    const float depthB = ndcB.z;
    if ((cd.flags & CSM_FLAG_HARD) != 0u) {
        return csmCompare(c, cascade, uvB, depthB);
    }
    const float texelWorld = max(cd.cascades[cascade].texel_world, 1.0e-6);
    const float sizeTexels = cd.size != 0u ? float(cd.size) : 2048.0;
    const float blockSearchTexels = 8.0;
    const float rotation = stbnSample(g.stbn_slot, px, g.taa_enabled != 0u ? g.frame_index : 0u) * 6.2831853;
    float blockerSum = 0.0;
    float blockerCount = 0.0;
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        const float2 offset = vogelDiskSample(i, 16u, rotation) * blockSearchTexels / sizeTexels;
        const float stored = csmSampleDepth(c, cascade, uvB + offset);
        if (stored > depthB) {
            const float2 buv = uvB + offset;
            const float4 bclip = float4(buv.x * 2.0 - 1.0, buv.y * 2.0 - 1.0, stored, 1.0);
            const float4 bw = mul(cd.cascades[cascade].inv_view_proj, bclip);
            const float3 blockWorld = bw.xyz / max(bw.w, 1.0e-6);
            blockerSum += length(blockWorld - Pb);
            blockerCount += 1.0;
        }
    }
    if (blockerCount <= 0.0) {
        return 1.0;
    }
    const float avgBlocker = blockerSum / blockerCount;
    const float sunTan = g.sun_tan_radius > 0.0 ? g.sun_tan_radius : 0.0174551;
    const float penumbraWorld = clamp(avgBlocker * sunTan, texelWorld * 0.5, texelWorld * 6.0);
    const float penumbraTexels = penumbraWorld / texelWorld;
    float lit = 0.0;
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        const float2 offset = vogelDiskSample(i, 16u, rotation) * penumbraTexels / sizeTexels;
        lit += csmCompare(c, cascade, uvB + offset, depthB);
    }
    return saturate(lit / 16.0);
}
