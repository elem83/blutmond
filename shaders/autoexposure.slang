// Auto exposure: a 256 bin luminance histogram of the HDR image (log2 luminance in [-8, +8] EV, centre weighted) and a single
// workgroup that reduces it to the log average luminance, adapts it over time and writes the AutoExposureState of the frame.
//
// Ported from Timberdoodle (https://github.com/Timberdoodle-Engine/Timberdoodle, Apache-2.0), src/rendering/tasks/autoexposure.glsl:
// the shared memory histogram with a per workgroup flush into the global one, the centre weight of the pixels, and the
// "one workgroup reduces the histogram, then writes the exposure state" structure. Changed: Slang, scalar-layout pointers
// instead of daxa task heads, the HDR image is NOT pre-exposed (the tonemap is the only place the exposure is applied, so there
// is no divide by the previous exposure), the average is a plain weighted mean of the bin EVs (no percentile clip, no
// compensation curve; the maths lives in common/exposure_math.slang with a tested CPU mirror in render/exposure_math.hpp),
// and the adaptation is a single exponential in EV space.
#include "common/buffer_heap.slang"
#include "common/globals.slang"
#include "common/bindless.slang"
#include "common/exposure_math.slang"
#include "../src/shared/exposure.inl"
#include "../src/shared/visbuffer.inl"

[[vk::push_constant]] ExposurePush pc;

[[vk::binding(0, 0)]] Texture2D<uint> visTex[16384];

groupshared uint sHist[EXPOSURE_BIN_COUNT];

static const float3 PERCEIVED_LUMINANCE = float3(0.2126, 0.7152, 0.0722);

[shader("compute")]
[numthreads(16, 16, 1)]
void genHistogram(uint3 tid : SV_DispatchThreadID, uint localIndex : SV_GroupIndex)
{
    sHist[localIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 px = tid.xy * 2u;
    if (all(px < g.render_size) && visTex[pc.visbuffer_slot].Load(int3(int2(px), 0)) != INVALID_TRIANGLE_ID) {
        uint hdrW = 0u;
        uint hdrH = 0u;
        tex[pc.hdr_slot].GetDimensions(hdrW, hdrH);
        const float2 uv = (float2(px) + 1.0) / float2(g.render_size);
        const uint2 hdrPx = (hdrW == g.render_size.x && hdrH == g.render_size.y)
                                ? px
                                : min(uint2(uv * float2(hdrW, hdrH)), uint2(hdrW - 1u, hdrH - 1u));
        const float3 hdr = tex[pc.hdr_slot].Load(int3(int2(hdrPx), 0)).rgb;
        const uint bin = luminanceToBin(dot(hdr, PERCEIVED_LUMINANCE), EXPOSURE_MIN_EV, EXPOSURE_MAX_EV);
        if (bin != 0u) {
            InterlockedAdd(sHist[bin], exposureCentreWeight(uv.x, uv.y));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const uint count = sHist[localIndex];
    if (count != 0u) {
        bmAtomicAddUint(pc.histogram, localIndex, count);
    }
}

groupshared float sSum[EXPOSURE_BIN_COUNT];
groupshared float sCount[EXPOSURE_BIN_COUNT];
groupshared float sBins[EXPOSURE_BIN_COUNT];  // the raw counts (sCount is reduced in place), for the highlight percentile

[shader("compute")]
[numthreads(256, 1, 1)]
void averageExposure(uint localIndex : SV_GroupIndex)
{
    const uint count = bmLoadUint(pc.histogram, localIndex);
    bmStoreUint(pc.histogram, localIndex, 0u);  // ready for the next frame (bin 0 is never filled, see genHistogram)
    const bool counted = localIndex != 0u;
    sCount[localIndex] = counted ? float(count) : 0.0;
    sBins[localIndex] = sCount[localIndex];
    sSum[localIndex] = counted ? float(count) * binToEv(localIndex, EXPOSURE_MIN_EV, EXPOSURE_MAX_EV) : 0.0;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = EXPOSURE_BIN_COUNT / 2u; stride > 0u; stride >>= 1u) {
        if (localIndex < stride) {
            sCount[localIndex] += sCount[localIndex + stride];
            sSum[localIndex] += sSum[localIndex + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (localIndex == 0u) {
        const AutoExposureState previous = bmLoadExposureState(pc.previous);
        float target = averageLuminanceFromSums(sSum[0], sCount[0], previous.avg_luminance);
        if (sCount[0] > 0.0) {
            const float wanted = sCount[0] * HIGHLIGHT_MASS;
            float remaining = wanted;
            float sum = 0.0;
            for (uint bin = EXPOSURE_BIN_COUNT - 1u; bin >= 1u && remaining > 0.0; --bin) {
                const float take = min(sBins[bin], remaining);
                sum += take * exp2(binToEv(bin, EXPOSURE_MIN_EV, EXPOSURE_MAX_EV));
                remaining -= take;
            }
            target = meteredLuminance(target, wanted > 0.0 ? sum / wanted : target);
        }
        AutoExposureState next;
        if (!(target > 0.0) || isinf(target)) {
            next.exposure = 1.0;
            next.avg_luminance = 0.0;
        } else {
            next.avg_luminance = adaptLuminance(previous.avg_luminance, target, pc.dt, pc.speed);
            next.exposure = exposureFromLuminance(next.avg_luminance, EXPOSURE_KEY, EXPOSURE_MIN, EXPOSURE_MAX);
        }
        bmStoreExposureState(pc.current, next);
    }
}
