// Tonemap: HDR image (scene referred) x exposure -> AgX ("punchy" look) -> sRGB OETF -> the LDR image (R8G8B8A8_UNORM, display
// referred; the format has no hardware sRGB encoding, so the OETF is applied here by hand, exactly once, by srgbEncode in
// common/color.slang. AgX itself outputs LINEAR sRGB).
//
// THE exposure is applied here and nowhere else: hdr x GlobalData::exposure (manual compensation) x the auto exposure of the
// previous frame (GlobalData::exposure_state, see render/exposure.hpp; exposure 1 until the first frame has been measured).
//
// The AgX code (matrices, sigmoid polynomial, "punchy" look slope / power / saturation, the 0.18 pre-scale) is ported from
// Timberdoodle (https://github.com/Timberdoodle-Engine/Timberdoodle, Apache-2.0), src/rendering/tasks/write_swapchain.hlsl, which
// follows Filament's / Three.js' AgX implementation of Troy Sobotka's AgX. The exposed colour 1.0 lands on middle grey (the
// 0.18 pre-scale), which is what the exposure policy targets (kExposureKey in render/exposure_math.hpp).
#include "common/buffer_heap.slang"
#include "common/globals.slang"
#include "common/bindless.slang"
#include "common/color.slang"
#include "common/frame_exposure.slang"
#include "../src/shared/shading.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<TonemapPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] TonemapPush pc;
#endif

[[vk::binding(2, 0)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> ldrImg[];

float luminanceFromColor(float3 color)
{
    return dot(color, float3(0.2126729, 0.7151522, 0.0721750));  // sRGB / Rec.709 luminance
}

float3 agxDefaultContrastApproximation(float3 x)
{
    const float3 x2 = x * x;
    const float3 x4 = x2 * x2;
    return +15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

float3 agxLook(float3 color)
{
    const float3 slope = float3(1.1, 1.1, 1.1);
    const float3 power = float3(1.2, 1.2, 1.2);
    const float saturation = 1.3;
    const float luma = luminanceFromColor(color);
    color = pow(color * slope, power);
    return max(luma + saturation * (color - luma), float3(0.0, 0.0, 0.0));
}

// Exposed linear sRGB (1.0 = middle grey after the 0.18 pre-scale) -> LINEAR sRGB in [0, 1].
float3 agxTonemap(float3 color)
{
    color *= 0.18;
    // AgX constants (the literals list the COLUMNS, the transpose makes them rows for mul(M, v)).
    const float3x3 AgXInsetMatrix = transpose(float3x3(
        float3(0.856627153315983, 0.137318972929847, 0.11189821299995),
        float3(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
        float3(0.0482516061458583, 0.101439036467562, 0.811302368396859)));
    // Explicit AgXOutsetMatrix generated from Filament's AgXOutsetMatrixInv.
    const float3x3 AgXOutsetMatrix = transpose(float3x3(
        float3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
        float3(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
        float3(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405)));
    const float3x3 LINEAR_REC2020_TO_LINEAR_SRGB = transpose(float3x3(
        float3(1.6605, -0.1246, -0.0182),
        float3(-0.5876, 1.1329, -0.1006),
        float3(-0.0728, -0.0083, 1.1187)));
    const float3x3 LINEAR_SRGB_TO_LINEAR_REC2020 = transpose(float3x3(
        float3(0.6274, 0.0691, 0.0164),
        float3(0.3293, 0.9195, 0.0880),
        float3(0.0433, 0.0113, 0.8956)));
    // LOG2_MIN = -10.0, LOG2_MAX = +6.5, MIDDLE_GRAY = 0.18
    const float AgxMinEv = -12.47393;  // log2(pow(2, LOG2_MIN) * MIDDLE_GRAY)
    const float AgxMaxEv = 4.026069;   // log2(pow(2, LOG2_MAX) * MIDDLE_GRAY)

    color = mul(LINEAR_SRGB_TO_LINEAR_REC2020, color);
    color = mul(AgXInsetMatrix, color);
    color = max(color, 1e-10);  // log2 of 0 / negative
    color = log2(color);
    color = (color - AgxMinEv) / (AgxMaxEv - AgxMinEv);
    color = clamp(color, 0.0, 1.0);
    color = agxDefaultContrastApproximation(color);
    color = agxLook(color);
    color = mul(AgXOutsetMatrix, color);
    // AgX's output is a display ENCODED signal (about gamma 2.2). Filament and Three.js linearize it here (pow 2.2) before the
    // renderer's own sRGB OETF. Timberdoodle omits this step, which encodes twice and lifts / washes out everything: not copied.
    color = pow(max(color, 0.0), 2.2);
    color = mul(LINEAR_REC2020_TO_LINEAR_SRGB, color);
    return clamp(color, 0.0, 1.0);  // gamut mapping: plain clamp
}

float ditherNoise(uint2 px)
{
    return frac(52.9829189 * frac(dot(float2(px), float2(0.06711056, 0.00583715)))) * 2.0 - 1.0;
} // Don't ask me about the magic numbers

float3 sharpenCompress(float3 c)
{
    return c / (1.0 + max(c.r, max(c.g, c.b)));
}

float3 sharpenUncompress(float3 c)
{
    return c / (1.0 - min(max(c.r, max(c.g, c.b)), 0.9999));
}

float3 loadComposited(int2 p, float3 bloomRgb, float bloomK, float exposure)
{
    return lerp(tex[pc.hdr_slot].Load(int3(p, 0)).rgb, bloomRgb, bloomK) * exposure;
}

float3 casSharpen(uint2 px, float3 exposedCenter, float amount, float exposure, uint2 size, float3 bloomRgb, float bloomK)
{
    const int2 ip = int2(px);
    const int2 hi = int2(size) - 1;
    const float3 b = sharpenCompress(loadComposited(clamp(ip + int2(0, -1), int2(0, 0), hi), bloomRgb, bloomK, exposure));
    const float3 d = sharpenCompress(loadComposited(clamp(ip + int2(-1, 0), int2(0, 0), hi), bloomRgb, bloomK, exposure));
    const float3 e = sharpenCompress(exposedCenter);
    const float3 f = sharpenCompress(loadComposited(clamp(ip + int2(1, 0), int2(0, 0), hi), bloomRgb, bloomK, exposure));
    const float3 h = sharpenCompress(loadComposited(clamp(ip + int2(0, 1), int2(0, 0), hi), bloomRgb, bloomK, exposure));
    const float3 mn = min(e, min(min(b, d), min(f, h)));
    const float3 mx = max(e, max(max(b, d), max(f, h)));
    const float3 amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1.0e-4)));
    const float peak = -1.0 / lerp(8.0, 5.0, saturate(amount));
    const float3 w = amp * peak;
    const float3 result = ((b + d + f + h) * w + e) / (1.0 + 4.0 * w);
    return sharpenUncompress(max(result, 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void tonemap(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 px = tid.xy;
    if (any(px >= g.render_size)) {
        return;
    }
    const float4 hdrSample = tex[pc.hdr_slot].Load(int3(int2(px), 0));
    const float exposure = frameExposure(g);
    if (g.taa_debug == TAA_DEBUG_VELOCITY) {
        const float2 v = tex[pc.velocity_slot].Load(int3(int2(px), 0)).xy;
        ldrImg[pc.ldr_slot][px] = float4(saturate(0.5 + v / 16.0), 0.5, 1.0);
        return;
    }
    if ((g.shading_flags & SHADE_FLAG_AO_ONLY) != 0u) {
        ldrImg[pc.ldr_slot][px] = float4(saturate(hdrSample.rgb), 1.0);
        return;
    }
    float3 bloomRgb = float3(0.0, 0.0, 0.0);
    float bloomK = 0.0;
    if (pc.bloom_slot != 0u && pc.bloom_strength > 0.0) {
        const float2 uv = (float2(px) + 0.5) * 0.5 / float2((g.render_size + 1u) / 2u);
        bloomRgb = tex[pc.bloom_slot].SampleLevel(smp[pc.bloom_sampler_slot], uv, 0.0).rgb;
        bloomK = saturate(pc.bloom_strength);
    }
    float3 exposed = lerp(hdrSample.rgb, bloomRgb, bloomK) * exposure;
    if (g.taa_sharpen > 0.0) {
        exposed = casSharpen(px, exposed, g.taa_sharpen, exposure, g.render_size, bloomRgb, bloomK);
    }
    const float3 display = srgbEncode(agxTonemap(exposed));
    if (g.taa_debug == TAA_DEBUG_REJECTION) {
        const float grey = dot(display, float3(0.3333, 0.3333, 0.3333)) * 0.5;
        const float3 shown = hdrSample.a < 0.0 ? float3(0.0, 0.0, 1.0) : lerp(float3(grey, grey, grey), float3(1.0, 0.0, 0.0), saturate(hdrSample.a * 4.0));
        ldrImg[pc.ldr_slot][px] = float4(shown, 1.0);
        return;
    }
    ldrImg[pc.ldr_slot][px] = float4(display + ditherNoise(px) * (0.5 / 255.0), 1.0);
}
