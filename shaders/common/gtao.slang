#pragma once
// GTAO maths: the Slang twin of src/render/gtao_math.hpp (the CPU file is the specification; keep the constants and formulas identical).
// Port of XeGTAO (https://github.com/GameTechDev/XeGTAO, Source/Rendering/Shaders/XeGTAO.hlsli and XeGTAO.h)
static const float GTAO_PI = 3.1415926535897932384626433832795;
static const float GTAO_PI_HALF = 1.5707963267948966192313216916398;

static const float GTAO_RADIUS_MULTIPLIER = 1.457;
static const float GTAO_SAMPLE_DISTRIBUTION_POWER = 2.0;
static const float GTAO_DEPTH_MIP_SAMPLING_OFFSET = 3.30;
static const float GTAO_OCCLUSION_TERM_SCALE = 1.5;
static const float GTAO_THIN_SLOPE_FUDGE = 0.05;
static const float GTAO_MIN_VISIBILITY = 0.03;
static const float GTAO_SKY_DEPTH = 65504.0;
static const uint GTAO_HILBERT_WIDTH = 64u;

uint gtaoHilbertIndex(uint x, uint y)
{
    uint posX = x % GTAO_HILBERT_WIDTH;
    uint posY = y % GTAO_HILBERT_WIDTH;
    uint index = 0u;
    for (uint curLevel = GTAO_HILBERT_WIDTH / 2u; curLevel > 0u; curLevel /= 2u) {
        const uint regionX = (posX & curLevel) > 0u ? 1u : 0u;
        const uint regionY = (posY & curLevel) > 0u ? 1u : 0u;
        index += curLevel * curLevel * ((3u * regionX) ^ regionY);
        if (regionY == 0u) {
            if (regionX == 1u) {
                posX = (GTAO_HILBERT_WIDTH - 1u) - posX;
                posY = (GTAO_HILBERT_WIDTH - 1u) - posY;
            }
            const uint temp = posX;
            posX = posY;
            posY = temp;
        }
    }
    return index;
}

float2 gtaoR2Noise(uint2 px, uint frame = 0u)
{
    const uint index = gtaoHilbertIndex(px.x, px.y) + 288u * (frame & 63u);
    return frac(float2(0.5, 0.5) + float(index) * float2(0.75487766624669276005, 0.5698402909980532659114));
}

float gtaoDepthMipWeight(float maxDepth, float depth, float radius, float falloffRange)
{
    const float effectRadius = 0.75 * radius * GTAO_RADIUS_MULTIPLIER;
    const float falloffWidth = falloffRange * effectRadius;
    const float falloffFrom = effectRadius * (1.0 - falloffRange);
    const float falloffMul = -1.0 / falloffWidth;
    const float falloffAdd = falloffFrom / falloffWidth + 1.0;
    return saturate((maxDepth - depth) * falloffMul + falloffAdd);
}

float gtaoDepthMipFilter(float d0, float d1, float d2, float d3, float radius, float falloffRange)
{
    const float maxDepth = max(max(d0, d1), max(d2, d3));
    const float w0 = gtaoDepthMipWeight(maxDepth, d0, radius, falloffRange);
    const float w1 = gtaoDepthMipWeight(maxDepth, d1, radius, falloffRange);
    const float w2 = gtaoDepthMipWeight(maxDepth, d2, radius, falloffRange);
    const float w3 = gtaoDepthMipWeight(maxDepth, d3, radius, falloffRange);
    return (w0 * d0 + w1 * d1 + w2 * d2 + w3 * d3) / (w0 + w1 + w2 + w3);
}



float4 gtaoCalculateEdges(float centerZ, float leftZ, float rightZ, float topZ, float bottomZ)
{
    float4 edges = float4(leftZ, rightZ, topZ, bottomZ) - centerZ;
    const float slopeLR = (edges.y - edges.x) * 0.5;
    const float slopeTB = (edges.w - edges.z) * 0.5;
    const float4 adjusted = edges + float4(slopeLR, -slopeLR, slopeTB, -slopeTB);
    edges = min(abs(edges), abs(adjusted));
    return saturate(float4(1.25, 1.25, 1.25, 1.25) - edges / (centerZ * 0.011));
}

float gtaoPackEdges(float4 edges)
{
    edges = round(saturate(edges) * 2.9);
    return dot(edges, float4(64.0 / 255.0, 16.0 / 255.0, 4.0 / 255.0, 1.0 / 255.0));
}

float4 gtaoUnpackEdges(float packedValue)
{
    const uint v = uint(packedValue * 255.5);
    return saturate(float4(float((v >> 6u) & 3u), float((v >> 4u) & 3u), float((v >> 2u) & 3u), float(v & 3u)) / 3.0);
}

float gtaoFastAcos(float inX)
{
    const float x = abs(inX);
    const float res = (-0.156583 * x + 1.570796) * sqrt(max(0.0, 1.0 - x));
    return inX >= 0.0 ? res : 3.141593 - res;
}

float3 gtaoMultiBounce(float ao, float3 albedo)
{
    const float3 a = 2.0404 * albedo - 0.3324;
    const float3 b = -4.7951 * albedo + 0.6417;
    const float3 c = 2.7552 * albedo + 0.6903;
    return saturate(max(float3(ao, ao, ao), ((ao * a + b) * ao + c) * ao));
}
