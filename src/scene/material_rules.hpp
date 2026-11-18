#pragma once
#include <cstdint>

#include "shared/scene.inl"

enum class TransparencyMode : uint8_t { LegacyCutout = 0, Forward = 1 };

enum class MaterialAlphaMode : uint8_t { Opaque = 0, Mask = 1, Blend = 2 };

struct MaterialClassification {
    uint32_t blendMode = BLEND_MODE_OPAQUE;
    uint32_t materialClass = MATERIAL_CLASS_OPAQUE;
};

// Raw classification from the glTF material, before the renderer's transparency mode is applied.
constexpr auto classifyMaterial(MaterialAlphaMode alpha, float transmission, float thickness) noexcept
    -> MaterialClassification {
    const bool transmissive = transmission > 0.0F || thickness > 0.0F;
    MaterialClassification out;
    out.blendMode = alpha == MaterialAlphaMode::Blend   ? BLEND_MODE_ALPHA
                    : alpha == MaterialAlphaMode::Mask ? BLEND_MODE_MASKED
                                                       : BLEND_MODE_OPAQUE;
    if (transmissive) {
        out.materialClass = MATERIAL_CLASS_TRANSMISSIVE;
    } else if (alpha == MaterialAlphaMode::Blend) {
        out.materialClass = MATERIAL_CLASS_BLENDED;
    } else if (alpha == MaterialAlphaMode::Mask) {
        out.materialClass = MATERIAL_CLASS_MASKED;
    }
    return out;
}

constexpr auto routeMaterial(const MaterialClassification& raw, TransparencyMode mode) noexcept
    -> MaterialClassification {
    if (mode == TransparencyMode::Forward || raw.blendMode != BLEND_MODE_ALPHA) {
        return raw;
    }
    MaterialClassification legacy = raw;
    legacy.blendMode = BLEND_MODE_MASKED;
    if (legacy.materialClass == MATERIAL_CLASS_BLENDED) {
        legacy.materialClass = MATERIAL_CLASS_MASKED;
    }
    return legacy;
}
