#pragma once
#include <cmath>
#include <cstdint>

#include <algorithm>
#include <glm/glm.hpp>

inline auto octSignNotZero(float v) -> float {
    return v >= 0.0F ? 1.0F : -1.0F;
}

// n need not be unit length; a zero vector encodes as +Z.
inline auto octEncode(glm::vec3 n) -> glm::vec2 {
    const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    if (!(l1 > 0.0F)) {
        return {0.0F, 0.0F};
    }
    n /= l1;
    glm::vec2 e{n.x, n.y};
    if (n.z < 0.0F) {
        e = glm::vec2{(1.0F - std::abs(e.y)) * octSignNotZero(e.x), (1.0F - std::abs(e.x)) * octSignNotZero(e.y)};
    }
    return e;
}

inline auto octDecode(glm::vec2 e) -> glm::vec3 {
    glm::vec3 n{e.x, e.y, 1.0F - std::abs(e.x) - std::abs(e.y)};
    if (n.z < 0.0F) {
        n = glm::vec3{(1.0F - std::abs(n.y)) * octSignNotZero(n.x), (1.0F - std::abs(n.x)) * octSignNotZero(n.y), n.z};
    }
    return glm::normalize(n);
}

inline auto packOct(glm::vec3 n) -> uint32_t {
    const glm::vec2 e = glm::clamp(octEncode(n) * 0.5F + 0.5F, 0.0F, 1.0F);
    const auto x = static_cast<uint32_t>(std::floor((e.x * 65535.0F) + 0.5F));
    const auto y = static_cast<uint32_t>(std::floor((e.y * 65535.0F) + 0.5F));
    return x | (y << 16U);
}

inline auto unpackOct(uint32_t packed) -> glm::vec3 {
    const glm::vec2 u{static_cast<float>(packed & 0xFFFFU), static_cast<float>(packed >> 16U)};
    return octDecode((u / 65535.0F) * 2.0F - 1.0F);
}
