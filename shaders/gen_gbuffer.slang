#include "common/buffer_heap.slang"
#include "common/visbuffer_decode.slang"
#include "common/gbuffer_math.slang"
#include "common/taa_math.slang"
#include "../src/shared/shading.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<GenGbufferPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] GenGbufferPush pc;
#endif

[[vk::binding(0, 0)]] Texture2D<uint> visTex[];
[[vk::binding(0, 0)]] Texture2D<float> depthTex[];
[[vk::binding(2, 0)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> normalsImg[];
[[vk::binding(2, 0)]] [[vk::image_format("r32f")]] RWTexture2D<float> depthHalfImg[];
[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> normalRoughImg[];
[[vk::binding(2, 0)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> albedoMetalImg[];
[[vk::binding(2, 0)]] [[vk::image_format("rg16f")]] RWTexture2D<float2> velocityImg[];
[[vk::binding(2, 0)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> geomNormalImg[];

[shader("compute")]
[numthreads(8, 8, 1)]
void genGbuffer(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 px = tid.xy;
    if (any(px >= g.render_size)) {
        return;
    }
    const uint id = visTex[pc.visbuffer_slot].Load(int3(int2(px), 0));
    const float2 size = float2(g.render_size);
    if (id == INVALID_TRIANGLE_ID) {
        velocityImg[pc.velocity_slot][px] = reprojectionVelocityH(float4(pixelRayDirection(g, float2(px) + 0.5), 0.0), g.view_proj_unjittered,
                                                                  g.prev_view_proj_unjittered, size);
        normalsImg[pc.normals_full_slot][px] = 0u;
        geomNormalImg[pc.geom_normal_full_slot][px] = 0u;
        return;
    }

    const TriangleGeometry geo = visgeo_triangle_data(id, g, pc.head, float2(px) + 0.5, false);
    normalsImg[pc.normals_full_slot][px] = packOct(geo.worldNormal);
    geomNormalImg[pc.geom_normal_full_slot][px] = packOct(geo.geometricNormal);
    if (geo.teleport) {
        velocityImg[pc.velocity_slot][px] = float2(TAA_INVALID_VELOCITY, TAA_INVALID_VELOCITY);
    } else if (geo.moved) {
        velocityImg[pc.velocity_slot][px] =
            reprojectionVelocityPrevH(float4(geo.worldPos, 1.0), float4(geo.prevWorldPos, 1.0),
                                      g.view_proj_unjittered, g.prev_view_proj_unjittered, size);
    } else {
        velocityImg[pc.velocity_slot][px] =
            reprojectionVelocityH(float4(geo.worldPos, 1.0), g.view_proj_unjittered, g.prev_view_proj_unjittered, size);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void genGbufferSurface(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 halfPx = tid.xy;
    if (any(halfPx >= (g.render_size + 1u) >> 1u)) {
        return;
    }
    const uint2 px = min(halfPx * 2u, g.render_size - 1u);
    const uint id = visTex[pc.visbuffer_slot].Load(int3(int2(px), 0));
    if (id == INVALID_TRIANGLE_ID) {
        depthHalfImg[pc.depth_half_slot][halfPx] = 0.0;
        normalRoughImg[pc.normal_rough_half_slot][halfPx] = float4(0.0, 0.0, 0.0, 1.0);
        albedoMetalImg[pc.albedo_metal_half_slot][halfPx] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    const TriangleGeometry geo = visgeo_triangle_data(id, g, pc.head, float2(px) + 0.5);
    const SurfaceSample surf = evalSurface(g, geo);
    normalRoughImg[pc.normal_rough_half_slot][halfPx] = float4(surf.normal, surf.roughness);
    albedoMetalImg[pc.albedo_metal_half_slot][halfPx] = float4(saturate(surf.albedo), surf.metalness);
    const float depth = depthTex[pc.depth_slot].Load(int3(int2(px), 0));
    depthHalfImg[pc.depth_half_slot][halfPx] = depth > 0.0 ? g.camera.near_plane / depth : 0.0;
}
