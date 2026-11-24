#pragma once
// Pure CPU side of the ambient occlusion: every function with a twin in
// shaders/common/gtao.slang is the specification of that shader code.
//
// GTAO (ground truth ambient occlusion) after Jimenez, Wu, Pesce, Jarabo: "Practical Real-Time Strategies for Accurate
// Indirect Occlusion" (SIGGRAPH 2016), through its implementation XeGTAO by Intel (Filip Strugar, Steve McCalla; MIT
// license, Copyright (C) 2016-2021 Intel Corporation, https://github.com/GameTechDev/XeGTAO): depth prefilter with a 5
// level mip chain, the horizon search main pass with a Hilbert curve driven R2 noise, an edge aware denoise. XeGTAO's
// temporal part (the noise index advancing every frame) is NOT used: the noise is the spatial pattern of frame 0 and
// the denoise is purely spatial.
//
// Pipeline (render/gtao.hpp, shaders/gtao.slang), between the gbuffer and the shading:
//   1. prefilter  view depth of the working resolution (1 / `scale` of the render size) + 4 coarser mips (weighted
//   average that keeps the far surface)
//   2. main       per pixel `slices` slices x `steps` steps per side: the horizon angles, the integral of the visible
//   arc -> visibility (R8) and the
//                 4 packed depth edges (R8)
//   3. denoise    N passes of a 3 x 3 edge aware blur driven by the packed edges
//   4. shading    bilateral upsample + multi-bounce (gtaoMultiBounce) on the indirect light
//
// View space of these functions: XeGTAO's, x right, y UP, z FORWARD (the camera looks along +z). The renderer's own
// view space looks down -z: gtaoToXeViewSpace flips z. Screen y points down.
#include <cmath>
#include <cstdint>

#include <algorithm>
#include <glm/glm.hpp>

inline constexpr float kGtaoRadiusMultiplier =
    1.457F;  // widens the effect radius to counter the inherent screen space bias
inline constexpr float kGtaoDefaultFalloffRange = 0.615F;  // samples between radius * (1 - falloff) and radius fade out
inline constexpr float kGtaoSampleDistributionPower =
    2.0F;  // sample positions pushed towards the centre: small crevices matter more
inline constexpr float kGtaoDefaultThinOccluder = 0.0F;
inline constexpr float kGtaoDefaultFinalPower = 2.2F;
inline constexpr float kGtaoDepthMipSamplingOffset = 3.30F;  // the mip a sample reads: log2(offset in pixels) - this
inline constexpr float kGtaoOcclusionTermScale =
    1.5F;  // the raw term can overshoot 1 (it averages out): stored divided by this in UNORM
inline constexpr float kGtaoDenoiseBlurBeta = 1.2F;
inline constexpr float kGtaoThinSlopeFudge =
    0.05F;  // XeGTAO pulls the projected normal length 5 % towards 1 (over-darkening on slopes)
inline constexpr float kGtaoMinVisibility = 0.03F;  // no pixel is totally occluded
inline constexpr uint32_t kGtaoDepthMipLevels = 5;
inline constexpr uint32_t kGtaoDefaultQuality = 2;
inline constexpr uint32_t kGtaoMaxQuality = 3;
inline constexpr uint32_t kGtaoDefaultDenoise = 2;
inline constexpr uint32_t kGtaoDefaultScale = 2;
inline constexpr uint32_t kGtaoMaxDenoise = 3;
inline constexpr float kGtaoDefaultRadius = 0.6F;  // world units (metres at the scale of Intel Sponza)
inline constexpr float kGtaoSkyDepth =
    65504.0F;  // the view depth stored for pixels without geometry (far: such samples never occlude)

// Slices and steps (samples per side) of a quality level 0..3: low, medium, high, ultra (XeGTAO's presets). Clamped.
struct GtaoQuality {
    uint32_t slices;
    uint32_t steps;
};
inline auto gtaoQuality(uint32_t level) -> GtaoQuality {
    constexpr GtaoQuality kPresets[4] = {{1, 2}, {2, 2}, {3, 3}, {9, 3}};
    return kPresets[std::min(level, kGtaoMaxQuality)];
}

inline constexpr uint32_t kGtaoHilbertLevel = 6;
inline constexpr uint32_t kGtaoHilbertWidth = 1U << kGtaoHilbertLevel;
inline constexpr uint32_t kGtaoHilbertArea = kGtaoHilbertWidth * kGtaoHilbertWidth;

// Index of the cell (x, y) of the 64 x 64 Hilbert curve (https://www.shadertoy.com/view/3tB3z3, XeGTAO HilbertIndex); x
// and y are taken modulo 64.
inline auto gtaoHilbertIndex(uint32_t x, uint32_t y) -> uint32_t {
    uint32_t posX = x % kGtaoHilbertWidth;
    uint32_t posY = y % kGtaoHilbertWidth;
    uint32_t index = 0;
    for (uint32_t curLevel = kGtaoHilbertWidth / 2U; curLevel > 0U; curLevel /= 2U) {
        const uint32_t regionX = (posX & curLevel) > 0U ? 1U : 0U;
        const uint32_t regionY = (posY & curLevel) > 0U ? 1U : 0U;
        index += curLevel * curLevel * ((3U * regionX) ^ regionY);
        if (regionY == 0U) {
            if (regionX == 1U) {
                posX = (kGtaoHilbertWidth - 1U) - posX;
                posY = (kGtaoHilbertWidth - 1U) - posY;
            }
            std::swap(posX, posY);
        }
    }
    return index;
}

// The two noise values (slice rotation, sample offset) of a pixel: the R2 sequence (Roberts 2018) at the Hilbert index
// of the pixel, frac(0.5 + index * (a1, a2)). XeGTAO adds 288 * (frame % 64) to the index for TAA: not here, the noise
// is the same every frame.
inline auto gtaoR2Noise(uint32_t x, uint32_t y) -> glm::vec2 {
    const float index = static_cast<float>(gtaoHilbertIndex(x, y));
    const float nx = 0.5F + (index * 0.75487766624669276005F);
    const float ny = 0.5F + (index * 0.5698402909980532659114F);
    return {nx - std::floor(nx), ny - std::floor(ny)};
}

// Weight of `depth` in the average of a 2 x 2 block whose farthest depth is `maxDepth` (XeGTAO_DepthMIPFilter): 1
// within effectRadius * (1 - falloff) of the farthest depth, falling to 0 at effectRadius (effectRadius = 0.75 x radius
// x kGtaoRadiusMultiplier). The mip keeps the far surface: a near thin occluder in front of a far surface does not pull
// the coarse depth towards the camera.
inline auto gtaoDepthMipWeight(float maxDepth, float depth, float radius, float falloffRange) -> float {
    const float effectRadius = 0.75F * radius * kGtaoRadiusMultiplier;
    const float falloffWidth = falloffRange * effectRadius;
    const float falloffFrom = effectRadius * (1.0F - falloffRange);
    const float falloffMul = -1.0F / falloffWidth;
    const float falloffAdd = (falloffFrom / falloffWidth) + 1.0F;
    return std::clamp(((maxDepth - depth) * falloffMul) + falloffAdd, 0.0F, 1.0F);
}
inline auto gtaoDepthMipFilter(float d0, float d1, float d2, float d3, float radius, float falloffRange) -> float {
    const float maxDepth = std::max(std::max(d0, d1), std::max(d2, d3));
    const float w0 = gtaoDepthMipWeight(maxDepth, d0, radius, falloffRange);
    const float w1 = gtaoDepthMipWeight(maxDepth, d1, radius, falloffRange);
    const float w2 = gtaoDepthMipWeight(maxDepth, d2, radius, falloffRange);
    const float w3 = gtaoDepthMipWeight(maxDepth, d3, radius, falloffRange);
    return ((w0 * d0) + (w1 * d1) + (w2 * d2) + (w3 * d3)) / (w0 + w1 + w2 + w3);
}

inline auto gtaoViewZFromDepth(float depth, float nearPlane) -> float {
    return nearPlane / depth;
}
inline auto gtaoViewRayTan(const glm::mat4& invProj) -> glm::vec4 {
    const glm::vec4 a = invProj * glm::vec4{0.0F, 0.0F, 1.0F, 1.0F};
    const glm::vec4 b = invProj * glm::vec4{1.0F, 1.0F, 1.0F, 1.0F};
    const glm::vec2 ta = glm::vec2{a} / (-a.z);
    const glm::vec2 tb = glm::vec2{b} / (-b.z);
    const glm::vec2 scale = tb - ta;
    return {ta.x, ta.y, scale.x, scale.y};
}
inline auto gtaoViewPosition(const glm::vec4& tanTransform, glm::vec2 ndc, float viewZ) -> glm::vec3 {
    const glm::vec2 t = glm::vec2{tanTransform.x, tanTransform.y} + (ndc * glm::vec2{tanTransform.z, tanTransform.w});
    return {t.x * viewZ, t.y * viewZ, -viewZ};
}
// The renderer's view space -> XeGTAO's (z forward): only z flips (a reflection: every dot and cross product of the
// algorithm is consistent).
inline auto gtaoToXeViewSpace(const glm::vec3& p) -> glm::vec3 {
    return {p.x, p.y, -p.z};
}

// Depth edges towards the left / right / top / bottom neighbour (XeGTAO_CalculateEdges): 1 = same surface, 0 = depth
// discontinuity; the slope of the surface (linear depth change across the pixel) is not an edge. Neighbours are in
// screen space (top = y - 1).
inline auto gtaoCalculateEdges(float centerZ, float leftZ, float rightZ, float topZ, float bottomZ) -> glm::vec4 {
    glm::vec4 edges = glm::vec4{leftZ, rightZ, topZ, bottomZ} - centerZ;
    const float slopeLR = (edges.y - edges.x) * 0.5F;
    const float slopeTB = (edges.w - edges.z) * 0.5F;
    const glm::vec4 adjusted = edges + glm::vec4{slopeLR, -slopeLR, slopeTB, -slopeTB};
    edges = glm::min(glm::abs(edges), glm::abs(adjusted));
    return glm::clamp(glm::vec4{1.25F} - (edges / (centerZ * 0.011F)), 0.0F, 1.0F);
}
// 2 bits per edge (4 levels 0, 1/3, 2/3, 1) in one 8 bit UNORM value.
inline auto gtaoPackEdges(glm::vec4 edges) -> float {
    edges = glm::round(glm::clamp(edges, 0.0F, 1.0F) * 2.9F);
    return glm::dot(edges, glm::vec4{64.0F / 255.0F, 16.0F / 255.0F, 4.0F / 255.0F, 1.0F / 255.0F});
}
inline auto gtaoUnpackEdges(float packedValue) -> glm::vec4 {
    const uint32_t v = static_cast<uint32_t>(packedValue * 255.5F);
    return glm::clamp(glm::vec4{static_cast<float>((v >> 6U) & 3U), static_cast<float>((v >> 4U) & 3U),
                                static_cast<float>((v >> 2U) & 3U), static_cast<float>(v & 3U)} /
                          3.0F,
                      0.0F, 1.0F);
}

// input [-1, 1], output [0, pi]: the polynomial acos of S. Lagarde (error <= 0.009 rad; XeGTAO_FastACos, with a real
// sqrt).
inline auto gtaoFastAcos(float inX) -> float {
    constexpr float kPi = 3.141593F;
    constexpr float kHalfPi = 1.570796F;
    const float x = std::abs(inX);
    const float res = ((-0.156583F * x) + kHalfPi) * std::sqrt(std::max(0.0F, 1.0F - x));
    return inX >= 0.0F ? res : kPi - res;
}

struct GtaoSlice {
    float cosNorm;
    float n;
    float projLen;
};
inline auto gtaoSliceSetup(const glm::vec3& viewVec, const glm::vec3& normal, float phi) -> GtaoSlice {
    const glm::vec3 directionVec{std::cos(phi), std::sin(phi), 0.0F};
    const glm::vec3 orthoDirectionVec = directionVec - (glm::dot(directionVec, viewVec) * viewVec);
    const glm::vec3 axisVec = glm::normalize(glm::cross(orthoDirectionVec, viewVec));
    const glm::vec3 projectedNormal = normal - (axisVec * glm::dot(normal, axisVec));
    const float signNorm = glm::dot(orthoDirectionVec, projectedNormal) > 0.0F
                               ? 1.0F
                               : (glm::dot(orthoDirectionVec, projectedNormal) < 0.0F ? -1.0F : 0.0F);
    const float projLen = glm::length(projectedNormal);
    const float cosNorm = std::clamp(glm::dot(projectedNormal, viewVec) / projLen, 0.0F, 1.0F);
    return {.cosNorm = cosNorm, .n = signNorm * gtaoFastAcos(cosNorm), .projLen = projLen};
}
inline auto gtaoLowHorizonCos(float n) -> glm::vec2 {
    return {std::cos(n + 1.5707964F), std::cos(n - 1.5707964F)};
}
inline auto gtaoSliceVisibility(const GtaoSlice& slice, float horizonCos0, float horizonCos1, float slopeFudge)
    -> float {
    const float projLen = slice.projLen + ((1.0F - slice.projLen) * slopeFudge);
    const float h0 = -gtaoFastAcos(horizonCos1);
    const float h1 = gtaoFastAcos(horizonCos0);
    const float iarc0 = (slice.cosNorm + (2.0F * h0 * std::sin(slice.n)) - std::cos((2.0F * h0) - slice.n)) / 4.0F;
    const float iarc1 = (slice.cosNorm + (2.0F * h1 * std::sin(slice.n)) - std::cos((2.0F * h1) - slice.n)) / 4.0F;
    return projLen * (iarc0 + iarc1);
}

inline auto gtaoMultiBounce(float ao, float albedo) -> float {
    const float a = (2.0404F * albedo) - 0.3324F;
    const float b = (-4.7951F * albedo) + 0.6417F;
    const float c = (2.7552F * albedo) + 0.6903F;
    return std::clamp(std::max(ao, (((ao * a) + b) * ao + c) * ao), 0.0F, 1.0F);
}
