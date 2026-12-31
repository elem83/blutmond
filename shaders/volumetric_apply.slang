#include "common/bindless.slang"
#include "common/volumetrics.slang"
#include "../src/shared/volumetrics.inl"

[[vk::push_constant]] VolumetricApplyPush pc;

[[vk::binding(0, 0)]] Texture3D<float4> volTex3d[16384];
[[vk::binding(2, 0)]] [[vk::image_format("r11f_g11f_b10f")]] RWTexture2D<float4> hdrImg[4096];
[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdrImgF16[4096];

float volIgn(float2 p, uint frame)
{
    p += float(frame & 63u) * 5.588238;
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

float4 sampleIntegrated(GlobalData g, VolumetricData vd, uint2 px, uint2 outSize)
{
    const float2 uv = (float2(px) + 0.5) / float2(outSize);
    const uint2 depthPx = min(uint2(uv * float2(g.render_size)), g.render_size - 1u);
    const float rawDepth = tex[NonUniformResourceIndex(pc.depth_slot)].Load(int3(int2(depthPx), 0)).x;
    const float viewZ = rawDepth > 0.0 ? volLinearizeDepth(rawDepth, g.camera.near_plane) : vd.far_z;
    float w = volDepthToSlice(viewZ, vd.near_z, vd.far_z);
    if (vd.dither_strength > 0.0) {
        const float jitter = (volIgn(float2(px), g.frame_index) - 0.5) * vd.dither_strength / float(vd.grid_size.z);
        w = saturate(w + jitter);
    }
    return volTex3d[NonUniformResourceIndex(pc.integrated_read_slot)].SampleLevel(
        smp[NonUniformResourceIndex(pc.sampler_slot)], float3(uv, w), 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void volumetricApply(uint3 tid : SV_DispatchThreadID)
{
    uint outW = 0;
    uint outH = 0;
    hdrImg[NonUniformResourceIndex(pc.hdr_slot)].GetDimensions(outW, outH);
    const uint2 outSize = uint2(outW, outH);
    if (any(tid.xy >= outSize)) {
        return;
    }
    const GlobalData g = bmLoadGlobals(pc.globals);
    const VolumetricData vd = bmLoadVolumetricData(pc.data);
    const float4 vol = sampleIntegrated(g, vd, tid.xy, outSize);
    const float4 src = hdrImg[NonUniformResourceIndex(pc.hdr_slot)][tid.xy];
    float3 outRgb = src.rgb * vol.a + vol.rgb;
    outRgb = select(isnan(outRgb) || isinf(outRgb), src.rgb, outRgb);
    outRgb = clamp(outRgb, 0.0, 60000.0);
    hdrImg[NonUniformResourceIndex(pc.hdr_slot)][tid.xy] = float4(outRgb, src.a);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void volumetricApplyRgba16f(uint3 tid : SV_DispatchThreadID)
{
    uint outW = 0;
    uint outH = 0;
    hdrImgF16[NonUniformResourceIndex(pc.hdr_slot)].GetDimensions(outW, outH);
    const uint2 outSize = uint2(outW, outH);
    if (any(tid.xy >= outSize)) {
        return;
    }
    const GlobalData g = bmLoadGlobals(pc.globals);
    const VolumetricData vd = bmLoadVolumetricData(pc.data);
    const float4 vol = sampleIntegrated(g, vd, tid.xy, outSize);
    const float4 src = hdrImgF16[NonUniformResourceIndex(pc.hdr_slot)][tid.xy];
    float3 outRgb = src.rgb * vol.a + vol.rgb;
    outRgb = select(isnan(outRgb) || isinf(outRgb), src.rgb, outRgb);
    outRgb = clamp(outRgb, 0.0, 60000.0);
    hdrImgF16[NonUniformResourceIndex(pc.hdr_slot)][tid.xy] = float4(outRgb, src.a);
}
