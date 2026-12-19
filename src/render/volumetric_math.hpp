#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include "shared/volumetrics.inl"

namespace volumetric {

inline constexpr float kDefaultDensity = 0.008F;
inline constexpr float kDefaultHeightFalloff = 0.12F;
inline constexpr float kDefaultBaseHeight = 0.0F;
inline constexpr float kDefaultAnisotropy = 0.65F;
inline constexpr float kDefaultRange = 120.0F;
inline constexpr float kDefaultAmbientScale = 0.35F;
inline constexpr float kDefaultSunScale = 1.0F;
inline constexpr float kDefaultTemporalBlend = 0.08F;
inline constexpr float kDefaultMaxExtinction = 4.0F;
inline constexpr float kDefaultDitherStrength = 0.5F;

struct Settings {
    glm::uvec3 grid{VOLUMETRIC_DEFAULT_X, VOLUMETRIC_DEFAULT_Y, VOLUMETRIC_DEFAULT_Z};
    float range = kDefaultRange;
    float density = kDefaultDensity;
    float heightFalloff = kDefaultHeightFalloff;
    float baseHeight = kDefaultBaseHeight;
    glm::vec3 color{0.78F, 0.84F, 0.92F};
    float anisotropy = kDefaultAnisotropy;
    float ambientScale = kDefaultAmbientScale;
    float sunScale = kDefaultSunScale;
    float temporalBlend = kDefaultTemporalBlend;
    float maxExtinction = kDefaultMaxExtinction;
    float ditherStrength = kDefaultDitherStrength;
    bool punctualShadows = false;
};

inline auto sliceToLinearDepth(float slice01, float nearZ, float farZ) -> float {
    const float n = std::max(nearZ, 1.0e-4F);
    const float f = std::max(farZ, n + 1.0e-3F);
    return n * std::pow(f / n, std::clamp(slice01, 0.0F, 1.0F));
}

inline auto linearDepthToSlice(float depth, float nearZ, float farZ) -> float {
    const float n = std::max(nearZ, 1.0e-4F);
    const float f = std::max(farZ, n + 1.0e-3F);
    const float d = std::clamp(depth, n, f);
    return std::log(d / n) / std::log(f / n);
}

inline auto halton(uint32_t index, uint32_t base) -> float {
    float f = 1.0F;
    float r = 0.0F;
    while (index > 0U) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(index % base);
        index /= base;
    }
    return r;
}

inline auto makeBoxVolume(const glm::mat4& localToWorld, const glm::vec3& color, float density,
                          float anisotropy = 0.6F, float edgeFalloff = 0.15F) -> FogVolume {
    FogVolume v{};
    v.world_to_local = toTransform3x4(glm::inverse(localToWorld));
    v.color = color;
    v.density = density;
    v.anisotropy = anisotropy;
    v.edge_falloff = edgeFalloff;
    v.shape = FOG_VOLUME_BOX;
    v.flags = FOG_VOLUME_FLAG_ADDITIVE;
    v.blend = 1.0F;
    return v;
}

inline auto makeSphereVolume(const glm::vec3& center, float radius, const glm::vec3& color, float density,
                             float anisotropy = 0.6F, float edgeFalloff = 0.25F) -> FogVolume {
    const float r = std::max(radius, 1.0e-4F);
    const float invR = 1.0F / r;
    glm::mat4 m{1.0F};
    m[0][0] = invR;
    m[1][1] = invR;
    m[2][2] = invR;
    m[3] = glm::vec4{-center * invR, 1.0F};
    FogVolume v{};
    v.world_to_local = toTransform3x4(m);
    v.color = color;
    v.density = density;
    v.anisotropy = anisotropy;
    v.edge_falloff = edgeFalloff;
    v.shape = FOG_VOLUME_SPHERE;
    v.flags = FOG_VOLUME_FLAG_ADDITIVE;
    v.blend = 1.0F;
    return v;
}

inline auto makeCylinderVolume(const glm::mat4& localToWorld, const glm::vec3& color, float density,
                               float anisotropy = 0.65F, float edgeFalloff = 0.2F) -> FogVolume {
    FogVolume v{};
    v.world_to_local = toTransform3x4(glm::inverse(localToWorld));
    v.color = color;
    v.density = density;
    v.anisotropy = anisotropy;
    v.edge_falloff = edgeFalloff;
    v.shape = FOG_VOLUME_CYLINDER;
    v.flags = FOG_VOLUME_FLAG_ADDITIVE;
    v.blend = 1.0F;
    return v;
}

}
