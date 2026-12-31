#pragma once
#include "bindless.slang"

static const uint STBN_SLICE_SIZE = 64u;
static const uint STBN_SLICE_COUNT = 8u;

float stbnSample(uint stbnSlot, uint2 px, uint frame)
{
    if (stbnSlot == 0u) {
        const float2 p = float2(px) + float(frame & 63u) * 5.588238;
        return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
    }
    const uint slice = frame & (STBN_SLICE_COUNT - 1u);
    const uint2 base = uint2((slice & 3u) * STBN_SLICE_SIZE, (slice >> 2u) * STBN_SLICE_SIZE);
    const uint2 coord = base + (px & (STBN_SLICE_SIZE - 1u));
    return tex[NonUniformResourceIndex(stbnSlot)].Load(int3(int2(coord), 0)).x;
}

float2 stbnSample2(uint stbnSlot, uint2 px, uint frame)
{
    return float2(stbnSample(stbnSlot, px, frame),
                  stbnSample(stbnSlot, px + uint2(37u, 17u), frame + 3u));
}

float stbnSampleOffset(uint stbnSlot, uint2 px, uint frame, uint2 offset, uint frameOffset)
{
    return stbnSample(stbnSlot, px + offset, frame + frameOffset);
}
