#pragma once

static const uint EXPOSURE_BIN_COUNT = 256u;
static const float EXPOSURE_MIN_EV = -8.0;
static const float EXPOSURE_MAX_EV = 8.0;
static const uint EXPOSURE_MAX_WEIGHT = 16u;
static const float EXPOSURE_KEY = 0.8;
static const float EXPOSURE_MIN = 1.0 / 256.0;
static const float EXPOSURE_MAX = 256.0;
static const float HIGHLIGHT_MASS = 0.05;
static const float HIGHLIGHT_FRACTION = 0.1;
static const float SKY_REFERENCE_LUMINANCE = 0.95;
static const float SKY_MAX_EXPOSED_LUMINANCE = 2.0;

float skyBackdropScale(float totalExposure)
{
    if (!(totalExposure > 0.0) || isinf(totalExposure)) {
        return 1.0;
    }
    return min(1.0, SKY_MAX_EXPOSED_LUMINANCE / (totalExposure * SKY_REFERENCE_LUMINANCE));
}

uint luminanceToBin(float luminance, float minEv, float maxEv)
{
    if (!(luminance > 0.0)) {
        return 0u;
    }
    const float ev = log2(luminance);
    if (ev < minEv) {
        return 0u;
    }
    const float t = clamp((ev - minEv) / (maxEv - minEv), 0.0, 1.0);
    return 1u + uint(t * float(EXPOSURE_BIN_COUNT - 2u) + 0.5);
}

float binToEv(uint bin, float minEv, float maxEv)
{
    return minEv + float(bin - 1u) / float(EXPOSURE_BIN_COUNT - 2u) * (maxEv - minEv);
}

float averageLuminanceFromSums(float weightedEv, float total, float previousLuminance)
{
    if (!(total > 0.0)) {
        return previousLuminance;
    }
    return exp2(weightedEv / total);
}

// meteredLuminance of render/exposure_math.hpp.
float meteredLuminance(float average, float highlight)
{
    return max(average, highlight * HIGHLIGHT_FRACTION);
}

float adaptLuminance(float previous, float target, float dt, float speed)
{
    if (!(previous > 0.0) || isinf(previous)) {
        return target;
    }
    if (!(dt > 0.0)) {
        return previous;
    }
    const float evPrevious = log2(previous);
    const float evTarget = log2(target);
    const float blend = 1.0 - exp(-dt * speed);
    return exp2(evPrevious + (evTarget - evPrevious) * blend);
}

float exposureFromLuminance(float averageLuminance, float key, float minExposure, float maxExposure)
{
    const float lum = max(averageLuminance, 1.0e-9);
    return clamp(key / lum, minExposure, maxExposure);
}

uint exposureCentreWeight(float u, float v)
{
    const float dx = (u - 0.5) * 2.0;
    const float dy = (v - 0.5) * 2.0;
    const float falloff = clamp(1.0 - (dx * dx + dy * dy), 0.0, 1.0);
    return 1u + uint(falloff * float(EXPOSURE_MAX_WEIGHT - 1u));
}
