#pragma once
#include <cmath>
#include <cstdint>

#include <algorithm>
#include <array>
#include <glm/glm.hpp>

// Which shadow chain runs (--shadow-temporal selects Temporal).
enum class ShadowMode : uint32_t { Spatial = 0, Temporal = 1 };

inline constexpr uint32_t kShadowDefaultRays =
    4;  // spatial mode: rays per pixel (the whole disk sampling lives in this one frame)
inline constexpr uint32_t kShadowTemporalRays =
    2;  // temporal mode: rays per pixel and frame (the history adds the rest)
inline constexpr uint32_t kShadowMaxRays = 8;
inline constexpr uint32_t kShadowDefaultFilter =
    3;  // temporal mode: a-trous iterations (the spatial mode has its one blur)
inline constexpr uint32_t kShadowDefaultScale = 1;
inline constexpr uint32_t kShadowMaxFilter = 5;
inline constexpr float kShadowDefaultSunAngleDeg = 1.0F;
inline constexpr float kShadowMaxSunAngleDeg = 10.0F;

inline constexpr float kShadowMinBlend = 0.1F;
inline constexpr float kShadowHistoryDepthTolerance = 0.03F;
inline constexpr float kShadowPlaneTolerance = 0.02F;
inline constexpr float kShadowRadiusScale = 1.5F;  // filter radius = this x the penumbra half width in pixels
inline constexpr float kShadowMaxRadiusPixels = 48.0F;

inline constexpr uint32_t kShadowSequenceFrames = 64;

inline auto sunTanRadius(float angleDeg) -> float {
    return std::tan(glm::radians(angleDeg));
}

inline auto r2Sample(uint32_t index) -> glm::vec2 {
    constexpr double kA1 = 0.7548776662466927;  // 1 / g, g = the plastic number
    constexpr double kA2 = 0.5698402909980532;  // 1 / g^2
    const double i = static_cast<double>(index) + 1.0;
    const double x = 0.5 + (kA1 * i);
    const double y = 0.5 + (kA2 * i);
    return {static_cast<float>(x - std::floor(x)), static_cast<float>(y - std::floor(y))};
}

inline auto interleavedGradientNoise(glm::vec2 pixel) -> float {
    const float f = (52.9829189F * glm::fract(glm::dot(pixel, glm::vec2{0.06711056F, 0.00583715F})));
    return glm::fract(f);
}

inline auto shadowRayRandoms(glm::uvec2 px, uint32_t frame, uint32_t rayIndex, uint32_t rayCount) -> glm::vec2 {
    const glm::vec2 p{static_cast<float>(px.x), static_cast<float>(px.y)};
    const glm::vec2 shift{interleavedGradientNoise(p), interleavedGradientNoise(p + glm::vec2{37.0F, 17.0F})};
    const glm::vec2 u = r2Sample(((frame % kShadowSequenceFrames) * rayCount) + rayIndex) + shift;
    return u - glm::floor(u);
}

inline auto sunConeDirection(const glm::vec3& axis, float tanRadius, float u1, float u2) -> glm::vec3 {
    const float cosMax = 1.0F / std::sqrt(1.0F + (tanRadius * tanRadius));
    const float cosTheta = 1.0F - (u1 * (1.0F - cosMax));
    const float sinTheta = std::sqrt(std::max(0.0F, 1.0F - (cosTheta * cosTheta)));
    const float phi = 6.2831853F * u2;
    const glm::vec3 up = std::abs(axis.y) < 0.99F ? glm::vec3{0.0F, 1.0F, 0.0F} : glm::vec3{1.0F, 0.0F, 0.0F};
    const glm::vec3 t = glm::normalize(glm::cross(up, axis));
    const glm::vec3 b = glm::cross(axis, t);
    return glm::normalize((t * (sinTheta * std::cos(phi))) + (b * (sinTheta * std::sin(phi))) + (axis * cosTheta));
}

inline auto shadowMaxHistoryCount(float minBlend = kShadowMinBlend) -> float {
    return std::max(0.0F, std::round(1.0F / std::max(minBlend, 1.0e-3F)) - 1.0F);
}
inline auto shadowBlendAlpha(float count, float minBlend = kShadowMinBlend) -> float {
    return 1.0F / (std::min(std::max(count, 0.0F), shadowMaxHistoryCount(minBlend)) + 1.0F);
}
inline auto shadowNextCount(float count, float minBlend = kShadowMinBlend) -> float {
    return std::min(std::max(count, 0.0F) + 1.0F, shadowMaxHistoryCount(minBlend));
}
inline auto shadowHistoryDepthMatches(float storedViewZ, float expectedViewZ,
                                      float relTol = kShadowHistoryDepthTolerance) -> bool {
    return storedViewZ > 0.0F && expectedViewZ > 0.0F &&
           std::abs(storedViewZ - expectedViewZ) <= relTol * expectedViewZ;
}
inline auto shadowClampHistory(float history, float lo, float hi) -> float {
    return std::clamp(history, std::min(lo, hi), std::max(lo, hi));
}

inline constexpr float kShadowStableCount = 8.0F;  // <= shadowMaxHistoryCount()
inline constexpr uint32_t kShadowSkipPeriod = 4;
inline auto shadowStableHistory(float vis, float blockerDistance, float count) -> bool {
    return count >= kShadowStableCount && ((vis >= 0.999F && blockerDistance <= 0.0F) || vis <= 0.001F);
}
// Skip this frame's trace of a stable pixel? Staggered over the frames by the per pixel hash.
inline auto shadowSkipTrace(uint32_t frame, uint32_t pixelHash) -> bool {
    return ((frame + pixelHash) % kShadowSkipPeriod) != 0U;
}

inline constexpr std::array<float, 3> kAtrousKernel{3.0F / 8.0F, 1.0F / 4.0F, 1.0F / 16.0F};
inline auto atrousStepWidth(uint32_t iteration) -> uint32_t {
    return 1U << iteration;
}
inline auto atrousKernelWeight(int dx, int dy) -> float {
    return kAtrousKernel[static_cast<size_t>(std::abs(dx))] * kAtrousKernel[static_cast<size_t>(std::abs(dy))];
}
inline auto atrousPlaneWeight(float planeDistance, float tol) -> float {
    return std::clamp(1.0F - (std::abs(planeDistance) / std::max(tol, 1.0e-6F)), 0.0F, 1.0F);
}
inline auto atrousRadiusWeight(float offsetPixels, float radiusPixels) -> float {
    return radiusPixels > 0.0F ? std::clamp(1.0F - (offsetPixels / radiusPixels), 0.0F, 1.0F) : 0.0F;
}
inline auto atrousTapWeight(int dx, int dy, uint32_t iteration, float planeDistance, float planeTol, float radiusPixels)
    -> float {
    if (dx == 0 && dy == 0) {
        return atrousKernelWeight(0, 0);
    }
    const float step = static_cast<float>(atrousStepWidth(iteration));
    const float offset = step * std::sqrt(static_cast<float>((dx * dx) + (dy * dy)));
    return atrousKernelWeight(dx, dy) * atrousPlaneWeight(planeDistance, planeTol) *
           atrousRadiusWeight(offset, radiusPixels);
}
inline auto atrousIterationActive(uint32_t iteration, float radiusPixels) -> bool {
    return radiusPixels > static_cast<float>(atrousStepWidth(iteration));
}

inline constexpr float kShadowGoldenAngle = 2.39996323F;  // pi * (3 - sqrt(5))
inline constexpr float kShadowBlurSigmaPerRadius =
    0.2F;  // sigma (shadow texels) per texel of penumbra filter radius (penumbraRadiusPixels)
inline constexpr float kShadowBlurMinSigma =
    0.8F;  // contact shadows / small penumbrae: the minimum smoothing that still hides the 4 ray noise
inline constexpr float kShadowBlurMaxSigma =
    3.2F;  // taps reach 2.5 sigma = 8 texels = one 8 x 8 trace group (the blur skip test looks one group away)
inline constexpr float kShadowBlurTapsPerSigma = 2.5F;  // the kernel reaches this many sigma (weight 0.044 at the end)
inline constexpr int kShadowBlurMaxRadius = 8;          // taps per side: ceil(2.5 * 3.2)
inline constexpr float kShadowNormalPower = 16.0F;

inline auto vogelDiskSample(uint32_t index, uint32_t count, float rotation) -> glm::vec2 {
    const float r = std::sqrt((static_cast<float>(index) + 0.5F) / static_cast<float>(std::max(count, 1U)));
    const float theta = (static_cast<float>(index) * kShadowGoldenAngle) + rotation;
    return {r * std::cos(theta), r * std::sin(theta)};
}
inline auto shadowSpatialRotation(glm::uvec2 px) -> float {
    return 6.2831853F * interleavedGradientNoise({static_cast<float>(px.x), static_cast<float>(px.y)});
}
inline auto sunDiskDirection(const glm::vec3& axis, float tanRadius, glm::vec2 disk) -> glm::vec3 {
    const glm::vec3 up = std::abs(axis.y) < 0.99F ? glm::vec3{0.0F, 1.0F, 0.0F} : glm::vec3{1.0F, 0.0F, 0.0F};
    const glm::vec3 t = glm::normalize(glm::cross(up, axis));
    const glm::vec3 b = glm::cross(axis, t);
    return glm::normalize(axis + (((t * disk.x) + (b * disk.y)) * tanRadius));
}
inline auto shadowBlurSigma(float radiusTexels) -> float {
    return std::clamp(radiusTexels * kShadowBlurSigmaPerRadius, kShadowBlurMinSigma, kShadowBlurMaxSigma);
}
// Taps per side of the blur for a sigma.
inline auto shadowBlurRadius(float sigma) -> int {
    return std::clamp(static_cast<int>(std::ceil(sigma * kShadowBlurTapsPerSigma)), 1, kShadowBlurMaxRadius);
}
inline auto shadowNormalWeight(float normalDot) -> float {
    return std::pow(std::clamp(normalDot, 0.0F, 1.0F), kShadowNormalPower);
}
inline auto shadowBlurTapWeight(int offset, float sigma, float planeDistance, float planeTol, float normalDot)
    -> float {
    const float d = static_cast<float>(offset);
    return std::exp(-(d * d) / (2.0F * sigma * sigma)) * atrousPlaneWeight(planeDistance, planeTol) *
           shadowNormalWeight(normalDot);
}

inline auto penumbraHalfWidth(float blockerDistance, float tanRadius) -> float {
    return std::max(blockerDistance, 0.0F) * tanRadius;
}
inline auto penumbraRadiusPixels(float blockerDistance, float tanRadius, float viewZ, float pixelsPerUnitAtOne)
    -> float {
    if (!(blockerDistance > 0.0F) || !(viewZ > 0.0F)) {
        return 0.0F;
    }
    const float px = penumbraHalfWidth(blockerDistance, tanRadius) * pixelsPerUnitAtOne / viewZ * kShadowRadiusScale;
    return std::min(px, kShadowMaxRadiusPixels);
}
inline auto penumbraFullWidth(float blockerDistance, float tanRadius) -> float {
    return 2.0F * penumbraHalfWidth(blockerDistance, tanRadius);
}
