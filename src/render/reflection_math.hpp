#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>

inline void reflectionBasis(const glm::vec3& n, glm::vec3& t, glm::vec3& b) {
    const glm::vec3 up = std::abs(n.y) < 0.999F ? glm::vec3{0.0F, 1.0F, 0.0F} : glm::vec3{1.0F, 0.0F, 0.0F};
    t = glm::normalize(glm::cross(up, n));
    b = glm::cross(n, t);
}

inline auto reflectionSampleGGX(const glm::vec3& n, const glm::vec3& v, float roughness, const glm::vec2& u)
    -> glm::vec3 {
    const float a = std::max(roughness * roughness, 1.0e-4F);
    const float phi = 2.0F * 3.14159265358979323846F * u.x;
    const float cosTheta = std::sqrt((1.0F - u.y) / std::max(1.0F + (a * a - 1.0F) * u.y, 1.0e-6F));
    const float sinTheta = std::sqrt(std::max(1.0F - cosTheta * cosTheta, 0.0F));
    glm::vec3 t;
    glm::vec3 b;
    reflectionBasis(n, t, b);
    const glm::vec3 h = glm::normalize(t * (sinTheta * std::cos(phi)) + b * (sinTheta * std::sin(phi)) + n * cosTheta);
    return glm::reflect(-v, h);
}

inline auto reflectionReprojectUV(const glm::vec2& reflectionPixel, const glm::vec2& velocityPixels, uint32_t scale,
                                  const glm::uvec2& reflectionSize) -> glm::vec2 {
    const auto s = static_cast<float>(std::max(scale, 1U));
    return (reflectionPixel + 0.5F - velocityPixels / s) /
           glm::vec2{static_cast<float>(reflectionSize.x), static_cast<float>(reflectionSize.y)};
}

inline auto reflectionVarianceBox(const std::array<glm::vec3, 9>& samples, uint32_t count) -> std::array<glm::vec3, 2> {
    glm::vec3 lo{1.0e9F};
    glm::vec3 hi{-1.0e9F};
    glm::vec3 sum{0.0F};
    glm::vec3 sum2{0.0F};
    for (uint32_t i = 0; i < count; ++i) {
        lo = glm::min(lo, samples[i]);
        hi = glm::max(hi, samples[i]);
        sum += samples[i];
        sum2 += samples[i] * samples[i];
    }
    const float n = static_cast<float>(std::max(count, 1U));
    const glm::vec3 mean = sum / n;
    const glm::vec3 variance = glm::max(sum2 / n - mean * mean, glm::vec3{0.0F});
    const glm::vec3 sigma = glm::sqrt(variance);
    return {glm::max(lo, mean - 1.25F * sigma), glm::min(hi, mean + 1.25F * sigma)};
}

inline auto reflectionClipHistory(const glm::vec3& history, const std::array<glm::vec3, 2>& box) -> glm::vec3 {
    return glm::clamp(history, box[0], box[1]);
}

inline auto reflectionHitDistanceAlpha(float hitDistance, float maxDistance) -> float {
    if (!(hitDistance > 0.0F)) {
        return 1.0F;
    }
    return std::clamp(hitDistance / std::max(maxDistance, 1.0e-3F), 0.0F, 1.0F);
}
