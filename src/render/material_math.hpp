#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>

// Same constants as shaders/common/brdf.slang.
inline constexpr float kMaterialPi = 3.14159265358979F;
inline constexpr float kMaterialMinRoughness = 0.045F;

inline auto materialIorF0(float ior) -> float {
    if (ior == 1.5F) {
        return 0.04F;
    }
    const float f = (ior - 1.0F) / (ior + 1.0F);
    return f * f;
}

inline auto materialSpecularF0(const glm::vec3& albedo, float metalness, float ior, float specularFactor,
                               const glm::vec3& specularColor) -> glm::vec3 {
    const glm::vec3 tint = glm::min(specularFactor * specularColor, glm::vec3{1.0F});
    return glm::mix(glm::vec3{materialIorF0(ior)} * tint, albedo, glm::clamp(metalness, 0.0F, 1.0F));
}

inline auto materialSchlickScalar(float f0, float cosTheta) -> float {
    const float x = std::clamp(1.0F - cosTheta, 0.0F, 1.0F);
    const float x5 = x * x * x * x * x;
    return f0 + (1.0F - f0) * x5;
}

inline auto materialClearcoatWeight(float clearcoatFactor, float coatF0, float nDotVc) -> float {
    if (clearcoatFactor <= 0.0F) {
        return 0.0F;
    }
    return clearcoatFactor * materialSchlickScalar(coatF0, std::clamp(nDotVc, 0.0F, 1.0F));
}

// The base layer keeps (1 - w): energy conservation per the glTF clearcoat spec.
inline auto materialClearcoatBaseScale(float w) -> float {
    return 1.0F - w;
}

inline auto materialClearcoatDirect(const glm::vec3& n, const glm::vec3& v, const glm::vec3& l,
                                    float coatRoughness) -> float {
    const float noL = glm::dot(n, l);
    if (noL <= 0.0F) {
        return 0.0F;
    }
    const float noV = std::max(glm::dot(n, v), 0.0F);
    const glm::vec3 h = glm::normalize(v + l);
    const float noH = std::clamp(glm::dot(n, h), 0.0F, 1.0F);
    const float r = std::clamp(coatRoughness, kMaterialMinRoughness, 1.0F);
    const float alpha = r * r;
    const float a2 = alpha * alpha;
    const float d = noH * noH * (a2 - 1.0F) + 1.0F;
    const float dist = a2 / (kMaterialPi * d * d);
    const float gv = noL * std::sqrt(noV * noV * (1.0F - a2) + a2);
    const float gl = noV * std::sqrt(noL * noL * (1.0F - a2) + a2);
    const float vis = 0.5F / std::max(gv + gl, 1.0e-6F);
    return noL * dist * vis;
}
