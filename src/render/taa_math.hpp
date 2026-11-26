#pragma once
#include <cmath>
#include <cstdint>

#include <algorithm>
#include <array>
#include <glm/glm.hpp>

inline constexpr uint32_t kTaaDefaultSamples = 8;
inline constexpr uint32_t kTaaMaxSamples = 64;

inline auto halton(uint32_t index, uint32_t base) -> float {
    float result = 0.0F;
    float fraction = 1.0F;
    const auto b = static_cast<float>(base);
    while (index > 0) {
        fraction /= b;
        result += fraction * static_cast<float>(index % base);
        index /= base;
    }
    return result;
}

inline auto taaJitterOffset(uint64_t frameIndex, uint32_t samples) -> glm::vec2 {
    samples = std::min(samples, kTaaMaxSamples);
    if (samples <= 1) {
        return {0.0F, 0.0F};
    }
    const auto i = static_cast<uint32_t>(frameIndex % samples) + 1U;
    return {halton(i, 2) - 0.5F, halton(i, 3) - 0.5F};
}

inline auto taaJitterNdc(const glm::vec2& offsetPixels, const glm::uvec2& size) -> glm::vec2 {
    return {-offsetPixels.x * 2.0F / static_cast<float>(size.x), -offsetPixels.y * 2.0F / static_cast<float>(size.y)};
}

inline auto jitterProjection(glm::mat4 proj, const glm::vec2& jitterNdc) -> glm::mat4 {
    proj[2][0] -= jitterNdc.x;
    proj[2][1] -= jitterNdc.y;
    return proj;
}

inline auto catmullRomWeights(float t) -> std::array<float, 4> {
    const float t2 = t * t;
    const float t3 = t2 * t;
    return {(-0.5F * t3) + t2 - (0.5F * t), (1.5F * t3) - (2.5F * t2) + 1.0F, (-1.5F * t3) + (2.0F * t2) + (0.5F * t),
            (0.5F * t3) - (0.5F * t2)};
}

struct CatmullRomTaps {
    float w0;
    float w12;
    float w3;
    float offset12;  // in [0, 1]: distance from texel 0 towards texel 1 of the middle tap
};

inline auto catmullRomBilinearTaps(float t) -> CatmullRomTaps {
    const auto w = catmullRomWeights(t);
    const float w12 = w[1] + w[2];
    return {w[0], w12, w[3], w[2] / w12};
}

inline constexpr glm::vec3 kTaaLumaWeights{0.2126F, 0.7152F, 0.0722F};  // Rec. 709

inline auto taaLuma(const glm::vec3& rgb) -> float {
    return glm::dot(rgb, kTaaLumaWeights);
}

inline auto rgbToYCoCg(const glm::vec3& c) -> glm::vec3 {
    return {(0.25F * c.x) + (0.5F * c.y) + (0.25F * c.z), (0.5F * c.x) - (0.5F * c.z),
            (-0.25F * c.x) + (0.5F * c.y) - (0.25F * c.z)};
}

inline auto yCoCgToRgb(const glm::vec3& c) -> glm::vec3 {
    return {c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z};
}

inline auto taaCompress(const glm::vec3& rgb) -> glm::vec3 {
    return rgb / (1.0F + taaLuma(rgb));
}

inline constexpr float kTaaMaxCompressedLuma = 0.999995F;

inline auto taaUncompress(const glm::vec3& rgb) -> glm::vec3 {
    return rgb / (1.0F - std::min(taaLuma(rgb), kTaaMaxCompressedLuma));
}

inline constexpr float kTaaInvalidVelocity = 1.0e4F;
inline constexpr float kTaaMinClipW = 1.0e-3F;

inline auto reprojectionVelocityH(const glm::vec4& world, const glm::mat4& viewProj, const glm::mat4& prevViewProj,
                                  const glm::uvec2& size) -> glm::vec2 {
    const glm::vec4 cur = viewProj * world;
    const glm::vec4 prev = prevViewProj * world;
    if (!(prev.w > kTaaMinClipW) || !(cur.w > kTaaMinClipW)) {
        return {kTaaInvalidVelocity, kTaaInvalidVelocity};
    }
    const glm::vec2 curPx = (glm::vec2{cur} / cur.w * 0.5F) * glm::vec2{size};
    const glm::vec2 prevPx = (glm::vec2{prev} / prev.w * 0.5F) * glm::vec2{size};
    return curPx - prevPx;  // the +0.5 offsets of both cancel
}

inline auto reprojectionVelocity(const glm::vec3& world, const glm::mat4& viewProj, const glm::mat4& prevViewProj,
                                 const glm::uvec2& size) -> glm::vec2 {
    return reprojectionVelocityH(glm::vec4{world, 1.0F}, viewProj, prevViewProj, size);
}

inline auto reprojectionVelocityDirection(const glm::vec3& direction, const glm::mat4& viewProj,
                                          const glm::mat4& prevViewProj, const glm::uvec2& size) -> glm::vec2 {
    return reprojectionVelocityH(glm::vec4{direction, 0.0F}, viewProj, prevViewProj, size);
}

inline constexpr float kTaaBlendStatic = 0.1F;
inline constexpr float kTaaBlendMoving = 0.3F;
inline constexpr float kTaaMotionRefPixels = 8.0F;

inline auto taaBlendWeight(float velocityPixels, bool historyValid) -> float {
    if (!historyValid) {
        return 1.0F;
    }
    const float motion =
        std::isnan(velocityPixels) ? 1.0F : std::clamp(velocityPixels / kTaaMotionRefPixels, 0.0F, 1.0F);
    return kTaaBlendStatic + ((kTaaBlendMoving - kTaaBlendStatic) * motion);
}

inline auto clipTowardsBoxCenter(const glm::vec3& sample, const glm::vec3& centre, const glm::vec3& extent)
    -> glm::vec3 {
    const glm::vec3 v = sample - centre;
    const glm::vec3 ratio = glm::abs(v) / glm::max(extent, glm::vec3{1.0e-6F});
    const float m = std::max({ratio.x, ratio.y, ratio.z});
    return m > 1.0F ? centre + (v / m) : sample;
}
