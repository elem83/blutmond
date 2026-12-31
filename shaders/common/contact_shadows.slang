#pragma once
#include "bindless.slang"
#include "blue_noise.slang"
#include "globals.slang"

float screenSpaceContactShadow(GlobalData g, uint depthSlot, uint2 px, float3 P, float3 Ng, float3 L)
{
    if (depthSlot == 0u || dot(Ng, L) <= 0.0) {
        return 1.0;
    }
    const uint steps = 16u;
    const float maxDist = 0.25;
    const float thickness = 0.08;
    const float stepSize = maxDist / float(steps);
    const uint ditherFrame = g.taa_enabled != 0u ? g.frame_index : 0u;
    const float jitter = stbnSample(g.stbn_slot, px, ditherFrame);
    const float3 startPos = P + Ng * 0.015;
    const uint2 maxPx = g.render_size - 1u;

    [loop]
    for (uint i = 0u; i < steps; ++i) {
        const float dist = (float(i) + jitter) * stepSize;
        const float3 rayPos = startPos + L * dist;
        const float4 clip = mul(g.camera.view_proj, float4(rayPos, 1.0));
        if (!(clip.w > 0.0)) {
            continue;
        }
        const float2 ndc = clip.xy / clip.w;
        const float2 uv = ndc * 0.5 + 0.5;
        if (any(uv < float2(0.0)) || any(uv > float2(1.0))) {
            break;
        }
        const uint2 samplePx = min(uint2(uv * float2(g.render_size)), maxPx);
        const float rawDepth = tex[NonUniformResourceIndex(depthSlot)].Load(int3(int2(samplePx), 0)).x;
        if (rawDepth <= 0.0) {
            continue;
        }
        const float sceneViewZ = g.camera.near_plane / max(rawDepth, 1.0e-7);
        const float rayViewZ = -mul(g.camera.view, float4(rayPos, 1.0)).z;
        const float bias = max(0.008, 0.004 * rayViewZ);
        const float diff = rayViewZ - sceneViewZ;
        if (diff > bias && diff < thickness) {
            const float2 edge = smoothstep(float2(0.0), float2(0.04), min(uv, float2(1.0) - uv));
            const float edgeFade = edge.x * edge.y;
            const float distFade = 1.0 - smoothstep(0.65, 1.0, dist / maxDist);
            return 1.0 - edgeFade * distFade;
        }
    }
    return 1.0;
}
