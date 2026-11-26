#pragma once
#include <cmath>
#include <cstdint>

#include <algorithm>
#include <array>
#include <glm/glm.hpp>

inline constexpr uint32_t kBloomMaxMips = 6;
// Default composite strength: bloom is a subtle glow, tuned on Intel Sponza.
inline constexpr float kBloomDefaultStrength = 0.05F;
inline constexpr float kBloomMaxStrength = 1.0F;

constexpr auto bloomMipDim(uint32_t full, uint32_t level) -> uint32_t {
    const uint32_t base = std::max(1U, (full + 1U) / 2U);
    return level >= 32U ? 1U : std::max(1U, base >> level);
}

constexpr auto bloomMipCount(uint32_t width, uint32_t height) -> uint32_t {
    uint32_t count = 1;
    while (count < kBloomMaxMips && std::max(bloomMipDim(width, count - 1), bloomMipDim(height, count - 1)) > 1U) {
        ++count;
    }
    return count;
}

inline constexpr std::array<std::array<float, 2>, 13> kBloomDownTapOffsets{
    {{-2, 2}, {0, 2}, {2, 2}, {-2, 0}, {0, 0}, {2, 0}, {-2, -2}, {0, -2}, {2, -2}, {-1, 1}, {1, 1}, {-1, -1}, {1, -1}}};
// Weights of the plain (non Karis) 13 tap filter.
inline constexpr std::array<float, 13> kBloomDownWeights{
    0.03125F, 0.0625F, 0.03125F, 0.0625F, 0.125F, 0.0625F, 0.03125F, 0.0625F, 0.03125F, 0.125F, 0.125F, 0.125F, 0.125F};
inline constexpr std::array<std::array<uint32_t, 4>, 5> kBloomKarisGroups{
    {{0, 1, 3, 4}, {1, 2, 4, 5}, {3, 4, 6, 7}, {4, 5, 7, 8}, {9, 10, 11, 12}}};
inline constexpr std::array<float, 5> kBloomKarisGroupWeights{0.125F, 0.125F, 0.125F, 0.125F, 0.5F};

constexpr auto bloomLuma(const glm::vec3& rgb) -> float {
    return (rgb.x * 0.2126F) + (rgb.y * 0.7152F) + (rgb.z * 0.0722F);
}

// Karis weight of a box of luminance `luma` (>= 0).
constexpr auto bloomKarisWeight(float luma) -> float {
    return 1.0F / (1.0F + luma);
}

inline auto bloomDownsample13(const std::array<glm::vec3, 13>& taps, bool karis, float exposure = 1.0F) -> glm::vec3 {
    if (!karis) {
        glm::vec3 sum{0.0F};
        for (size_t i = 0; i < 13; ++i) {
            sum += taps[i] * kBloomDownWeights[i];
        }
        return sum;
    }
    glm::vec3 sum{0.0F};
    float weightSum = 0.0F;
    for (size_t g = 0; g < 5; ++g) {
        glm::vec3 box{0.0F};
        for (const uint32_t t : kBloomKarisGroups[g]) {
            box += taps[t] * 0.25F;
        }
        const float w = kBloomKarisGroupWeights[g] * bloomKarisWeight(bloomLuma(box) * exposure);
        sum += box * w;
        weightSum += w;
    }
    return sum / weightSum;
}

// 3x3 tent, row major (y, x), offsets -1 / 0 / +1 texels of the smaller mip.
inline constexpr std::array<float, 9> kBloomTentWeights{1.0F / 16, 2.0F / 16, 1.0F / 16, 2.0F / 16, 4.0F / 16,
                                                        2.0F / 16, 1.0F / 16, 2.0F / 16, 1.0F / 16};

inline auto bloomTent9(const std::array<glm::vec3, 9>& taps) -> glm::vec3 {
    glm::vec3 sum{0.0F};
    for (size_t i = 0; i < 9; ++i) {
        sum += taps[i] * kBloomTentWeights[i];
    }
    return sum;
}

constexpr auto bloomLevelWeight(uint32_t /*level*/, uint32_t levels) -> float {
    return 1.0F / static_cast<float>(std::max(levels, 1U));
}

constexpr auto bloomUpsampleBlend(uint32_t level, uint32_t levels) -> float {
    float above = 0.0F;  // weight of the levels coarser than `level`
    for (uint32_t j = level + 1; j < levels; ++j) {
        above += bloomLevelWeight(j, levels);
    }
    const float own = bloomLevelWeight(level, levels);
    return above / (above + own);
}

// colour = lerp(hdr, bloom, strength), strength clamped to [0, 1].
inline auto bloomComposite(const glm::vec3& hdr, const glm::vec3& bloom, float strength) -> glm::vec3 {
    const float s = std::clamp(strength, 0.0F, 1.0F);
    return (hdr * (1.0F - s)) + (bloom * s);
}
