#include "common/buffer_heap.slang"
#include "common/bindless.slang"
#include "common/raytracing.slang"
#include "common/shadow_math.slang"
#include "common/taa_math.slang"
#include "common/visbuffer_decode.slang"
#include "../src/shared/transmittance.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<TransmittancePush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] TransmittancePush pc;
#endif

[[vk::binding(0, 0)]] Texture2D<uint> visTex[];
[[vk::binding(0, 0)]] Texture2D<float> depthTex[];
[[vk::binding(0, 0)]] Texture2D<float4> srcTex[];  // the raw trace (filter input)
[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outImg[];

static const float TRANSMITTANCE_FILTER_DEPTH_TOLERANCE = 0.02;
static const float TRANSMITTANCE_FILTER_MIN_DEPTH = 1.0e-4;

uint2 transmittanceImageSize(GlobalData g)
{
    return (g.render_size + (pc.scale - 1u)) / pc.scale;
}

uint2 fullPixelOfTransmittance(GlobalData g, uint2 texel)
{
    return min(texel * pc.scale, g.render_size - 1u);
}

float transmittanceViewDepth(GlobalData g, float depth)
{
    return depth > 0.0 ? g.camera.near_plane / depth : 0.0;
}

float3 filterTransmittance(GlobalData g, uint2 texel, uint2 size, float centreDepth)
{
    const float centreZ = transmittanceViewDepth(g, centreDepth);
    float3 sum = float3(0.0);
    float weightSum = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const int2 q = int2(texel) + int2(dx, dy);
            const uint2 tq = uint2(clamp(q, int2(0), int2(size) - 1));
            const float tapZ =
                transmittanceViewDepth(g, depthTex[pc.depth_slot].Load(int3(int2(fullPixelOfTransmittance(g, tq)), 0)).x);
            const float dz = abs(centreZ - tapZ) / max(centreZ, TRANSMITTANCE_FILTER_MIN_DEPTH);
            if (dz > TRANSMITTANCE_FILTER_DEPTH_TOLERANCE) {
                continue;
            }
            const float spatial = exp(-0.5 * float(dx * dx + dy * dy) / (1.5 * 1.5));
            const float w = spatial / (dz / TRANSMITTANCE_FILTER_DEPTH_TOLERANCE + 0.25);
            sum += srcTex[pc.in_slot].Load(int3(int2(tq), 0)).rgb * w;
            weightSum += w;
        }
    }
    return weightSum > 0.0 ? sum / weightSum : srcTex[pc.in_slot].Load(int3(int2(texel), 0)).rgb;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void transmittanceTrace(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 size = transmittanceImageSize(g);
    const uint2 texel = tid.xy;
    if (any(texel >= size)) {
        return;
    }
    const uint2 px = fullPixelOfTransmittance(g, texel);
    float3 transmittance = float3(1.0, 1.0, 1.0);
    const uint id = visTex[pc.visbuffer_slot].Load(int3(int2(px), 0));
    if (id != INVALID_TRIANGLE_ID) {
        const TriangleGeometry geo = visgeo_triangle_data(id, g, pc.head, float2(px) + 0.5, false);
        const float3 L = g.sun_direction;
        const uint rays = max(pc.rays, 1u);
        const float rotation = shadowSpatialRotation(px);
        float3 sum = float3(0.0);
        for (uint k = 0u; k < rays; ++k) {
            const float3 dir = sunDiskDirection(L, g.sun_tan_radius, vogelDiskSample(k, rays, rotation));
            if (dot(dir, geo.geometricNormal) <= 0.0) {
                sum += float3(1.0, 1.0, 1.0);
                continue;
            }
            sum += rayShadowTransmittance(g, geo.worldPos, dir, SHADOW_RAY_MAX_T, geo.geometricNormal,
                                          pc.max_glass_layers, RT_MASK_TRANSMISSIVE);
        }
        transmittance = sum / float(rays);
    }
    outImg[pc.out_slot][int2(texel)] = float4(transmittance, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void transmittanceFilter(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 size = transmittanceImageSize(g);
    const uint2 texel = tid.xy;
    if (any(texel >= size)) {
        return;
    }
    const uint2 px = fullPixelOfTransmittance(g, texel);
    const float centreDepth = depthTex[pc.depth_slot].Load(int3(int2(px), 0)).x;
    outImg[pc.out_slot][int2(texel)] = float4(filterTransmittance(g, texel, size, centreDepth), 1.0);
}
