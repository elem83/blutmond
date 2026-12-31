#pragma once
#include "blue_noise.slang"

static const uint SHADOW_MAX_RAYS = 8u;
static const uint SHADOW_SEQUENCE_FRAMES = 64u;
static const float SHADOW_MIN_BLEND = 0.1;
static const float SHADOW_HISTORY_DEPTH_TOLERANCE = 0.03;
static const float SHADOW_PLANE_TOLERANCE = 0.02;
static const float SHADOW_RADIUS_SCALE = 1.5;
static const float SHADOW_MAX_RADIUS_PIXELS = 48.0;
static const float SHADOW_STABLE_COUNT = 8.0;
static const uint SHADOW_SKIP_PERIOD = 4u;

float2 r2Sample(uint index)
{
    const float i = float(index) + 1.0;
    return frac(float2(0.5, 0.5) + float2(0.7548776662466927, 0.5698402909980532) * i);
}

float interleavedGradientNoise(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

float2 shadowRayRandomsStbn(uint stbnSlot, uint2 px, uint frame, uint rayIndex, uint rayCount)
{
    const float2 shift = stbnSample2(stbnSlot, px, frame);
    return frac(r2Sample((frame % SHADOW_SEQUENCE_FRAMES) * rayCount + rayIndex) + shift);
}

float shadowSpatialRotationStbn(uint stbnSlot, uint2 px, uint frame)
{
    return 6.2831853 * stbnSample(stbnSlot, px, frame);
}

float2 shadowRayRandoms(uint2 px, uint frame, uint rayIndex, uint rayCount)
{
    const float2 p = float2(px);
    const float2 shift = float2(interleavedGradientNoise(p), interleavedGradientNoise(p + float2(37.0, 17.0)));
    return frac(r2Sample((frame % SHADOW_SEQUENCE_FRAMES) * rayCount + rayIndex) + shift);
}

float3 sunConeDirection(float3 axis, float tanRadius, float u1, float u2)
{
    const float cosMax = 1.0 / sqrt(1.0 + tanRadius * tanRadius);
    const float cosTheta = 1.0 - u1 * (1.0 - cosMax);
    const float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    const float phi = 6.2831853 * u2;
    const float3 up = abs(axis.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    const float3 t = normalize(cross(up, axis));
    const float3 b = cross(axis, t);
    return normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + axis * cosTheta);
}

float shadowMaxHistoryCount()
{
    return max(0.0, round(1.0 / SHADOW_MIN_BLEND) - 1.0);
}

float shadowBlendAlpha(float count)
{
    return 1.0 / (min(max(count, 0.0), shadowMaxHistoryCount()) + 1.0);
}

float shadowNextCount(float count)
{
    return min(max(count, 0.0) + 1.0, shadowMaxHistoryCount());
}

bool shadowHistoryDepthMatches(float storedViewZ, float expectedViewZ)
{
    return storedViewZ > 0.0 && expectedViewZ > 0.0 && abs(storedViewZ - expectedViewZ) <= SHADOW_HISTORY_DEPTH_TOLERANCE * expectedViewZ;
}

bool shadowStableHistory(float vis, float blockerDistance, float count)
{
    return count >= SHADOW_STABLE_COUNT && ((vis >= 0.999 && blockerDistance <= 0.0) || vis <= 0.001);
}

bool shadowSkipTrace(uint frame, uint pixelHash)
{
    return ((frame + pixelHash) % SHADOW_SKIP_PERIOD) != 0u;
}

static const float ATROUS_KERNEL[3] = { 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0 };

float atrousKernelWeight(int dx, int dy)
{
    return ATROUS_KERNEL[abs(dx)] * ATROUS_KERNEL[abs(dy)];
}

float atrousPlaneWeight(float planeDistance, float tol)
{
    return saturate(1.0 - abs(planeDistance) / max(tol, 1.0e-6));
}

float atrousRadiusWeight(float offsetPixels, float radiusPixels)
{
    return radiusPixels > 0.0 ? saturate(1.0 - offsetPixels / radiusPixels) : 0.0;
}

float atrousTapWeight(int dx, int dy, uint step, float planeDistance, float planeTol, float radiusPixels)
{
    if (dx == 0 && dy == 0) {
        return atrousKernelWeight(0, 0);
    }
    const float offset = float(step) * sqrt(float(dx * dx + dy * dy));
    return atrousKernelWeight(dx, dy) * atrousPlaneWeight(planeDistance, planeTol) * atrousRadiusWeight(offset, radiusPixels);
}

static const float SHADOW_GOLDEN_ANGLE = 2.39996323;
static const float SHADOW_BLUR_SIGMA_PER_RADIUS = 0.2;
static const float SHADOW_BLUR_MIN_SIGMA = 0.8;
static const float SHADOW_BLUR_MAX_SIGMA = 3.2;
static const float SHADOW_BLUR_TAPS_PER_SIGMA = 2.5;
static const int SHADOW_BLUR_MAX_RADIUS = 8;
static const float SHADOW_NORMAL_POWER = 16.0;

float2 vogelDiskSample(uint index, uint count, float rotation)
{
    const float r = sqrt((float(index) + 0.5) / float(max(count, 1u)));
    const float theta = float(index) * SHADOW_GOLDEN_ANGLE + rotation;
    return float2(r * cos(theta), r * sin(theta));
}

float shadowSpatialRotation(uint2 px)
{
    return 6.2831853 * interleavedGradientNoise(float2(px));
}

float3 sunDiskDirection(float3 axis, float tanRadius, float2 disk)
{
    const float3 up = abs(axis.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    const float3 t = normalize(cross(up, axis));
    const float3 b = cross(axis, t);
    return normalize(axis + (t * disk.x + b * disk.y) * tanRadius);
}

float shadowBlurSigma(float radiusTexels)
{
    return clamp(radiusTexels * SHADOW_BLUR_SIGMA_PER_RADIUS, SHADOW_BLUR_MIN_SIGMA, SHADOW_BLUR_MAX_SIGMA);
}

int shadowBlurRadius(float sigma)
{
    return clamp(int(ceil(sigma * SHADOW_BLUR_TAPS_PER_SIGMA)), 1, SHADOW_BLUR_MAX_RADIUS);
}

float shadowNormalWeight(float normalDot)
{
    return pow(saturate(normalDot), SHADOW_NORMAL_POWER);
}

float shadowBlurTapWeight(int offset, float sigma, float planeDistance, float planeTol, float normalDot)
{
    const float d = float(offset);
    return exp(-(d * d) / (2.0 * sigma * sigma)) * atrousPlaneWeight(planeDistance, planeTol) * shadowNormalWeight(normalDot);
}

float penumbraRadiusPixels(float blockerDistance, float tanRadius, float viewZ, float pixelsPerUnitAtOne)
{
    if (!(blockerDistance > 0.0) || !(viewZ > 0.0)) {
        return 0.0;
    }
    const float px = blockerDistance * tanRadius * pixelsPerUnitAtOne / viewZ * SHADOW_RADIUS_SCALE;
    return min(px, SHADOW_MAX_RADIUS_PIXELS);
}
