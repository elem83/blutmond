#pragma once
#include <cmath>
#include <cstdint>

#include "shared/lights.inl"

#include <algorithm>
#include <glm/glm.hpp>
#include <tuple>

namespace lights_cull {

inline constexpr uint32_t kMaxLights = MAX_LIGHTS;
inline constexpr float kMaxViewZ = MASK_MAX_VIEW_Z;
inline constexpr uint32_t kCellsX = MASK_CELLS_X;
inline constexpr uint32_t kCellsY = MASK_CELLS_Y;
inline constexpr uint32_t kSlices = MASK_SLICES;

struct Params {
    float c00;     // camera.proj[0][0]
    float c11;     // camera.proj[1][1]
    float near_z;  // camera.near_plane
    float max_z;   // kMaxViewZ for every caller: the far boundary of the grid is fixed for a whole scene
};

inline auto sliceZ(uint32_t boundary, const Params& p) -> float {
    const uint32_t b = boundary < MASK_SLICES ? boundary : MASK_SLICES;
    const float ratio = p.max_z / p.near_z;
    return p.near_z * std::pow(ratio, static_cast<float>(b) / static_cast<float>(MASK_SLICES));
}

inline auto cellIndexForPoint(glm::vec3 viewPos, const Params& p) -> glm::uvec3 {
    const float d = glm::clamp(-viewPos.z, p.near_z, p.max_z);
    const glm::vec2 ndc{viewPos.x * p.c00 / d, viewPos.y * p.c11 / d};
    const glm::vec2 cell = (ndc * 0.5F + 0.5F) * glm::vec2{MASK_CELLS_X, MASK_CELLS_Y};
    const float ratio = p.max_z / p.near_z;
    const float slice = static_cast<float>(MASK_SLICES) * std::log(std::max(d, 1.0e-9F) / p.near_z) / std::log(ratio);
    const uint32_t cx = std::min(static_cast<uint32_t>(std::max(cell.x, 0.0F)), MASK_CELLS_X - 1U);
    const uint32_t cy = std::min(static_cast<uint32_t>(std::max(cell.y, 0.0F)), MASK_CELLS_Y - 1U);
    const uint32_t cz = std::min(static_cast<uint32_t>(std::max(slice, 0.0F)), MASK_SLICES - 1U);
    return {cx, cy, cz};
}

inline auto maskWordIndex(glm::uvec3 cell, uint32_t word) -> uint32_t {
    const uint32_t cellLinear = cell.x + cell.y * MASK_CELLS_X + cell.z * MASK_CELLS_X * MASK_CELLS_Y;
    return 4U * cellLinear + word;
}

inline auto sphereIntersectsCell(glm::vec3 center, float radius, glm::uvec3 cell, const Params& p) -> bool {
    const float d0 = sliceZ(cell.z, p);
    const float d1 = sliceZ(cell.z + 1U, p);
    const auto axisRange = [d0, d1](float nLo, float nHi) -> std::tuple<float, float> {
        const float v[4]{nLo * d0, nLo * d1, nHi * d0, nHi * d1};
        return {std::min(std::min(v[0], v[1]), std::min(v[2], v[3])),
                std::max(std::max(v[0], v[1]), std::max(v[2], v[3]))};
    };
    const float n0x = 2.0F * static_cast<float>(cell.x) / static_cast<float>(MASK_CELLS_X) - 1.0F;
    const float n1x = 2.0F * static_cast<float>(cell.x + 1U) / static_cast<float>(MASK_CELLS_X) - 1.0F;
    const auto [xLo, xHi] = axisRange(n0x / p.c00, n1x / p.c00);
    const float n0y = 2.0F * static_cast<float>(cell.y) / static_cast<float>(MASK_CELLS_Y) - 1.0F;
    const float n1y = 2.0F * static_cast<float>(cell.y + 1U) / static_cast<float>(MASK_CELLS_Y) - 1.0F;
    const auto [yLo, yHi] = axisRange(n0y / p.c11, n1y / p.c11);
    const glm::vec3 boxMin{xLo, yLo, -d1};
    const glm::vec3 boxMax{xHi, yHi, -d0};
    const glm::vec3 closest = glm::clamp(center, boxMin, boxMax);
    const glm::vec3 diff = closest - center;
    return glm::dot(diff, diff) <= radius * radius;
}

}  // namespace lights_cull
