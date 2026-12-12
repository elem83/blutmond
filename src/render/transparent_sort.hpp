#pragma once
#include "shared/globals.inl"
#include "shared/transparent.inl"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

constexpr uint32_t kMaxTransparentDraws = 4096;

// Mip chain depth of an image of this extent (log2 of the larger dimension + 1).
inline auto transparentMipLevels(uint32_t width, uint32_t height) -> uint32_t {
    const uint32_t largest = width > height ? width : height;
    uint32_t levels = 1;
    while ((largest >> levels) != 0U && levels < 16U) {
        ++levels;
    }
    return levels;
}

// One instance with its mesh and LOD already selected: everything needed to cull, sort and draw it.
struct TransparentCandidate {
    glm::mat4 world{1.0F};
    glm::vec3 centre{0.0F};
    float radius = 0.0F;
    uint32_t meshIndex = 0;
    uint32_t materialIndex = 0;
    uint32_t meshletCount = 0;
    uint32_t blendMode = BLEND_MODE_OPAQUE;
    uint32_t entityIndex = 0;
};

// Sphere vs the five world-space planes of the camera (xyz = unit normal pointing inside, w).
inline auto transparentSphereVisible(const CameraInfo& camera, const glm::vec3& centre, float radius) -> bool {
    for (const float4& plane : camera.frustum_planes) {
        if (glm::dot(glm::vec3{plane}, centre) + plane.w < -radius) {
            return false;
        }
    }
    return true;
}

inline auto buildTransparentDrawList(std::span<const TransparentCandidate> candidates, const CameraInfo& camera,
                                     uint32_t capacity = kMaxTransparentDraws) -> std::vector<TransparentDraw> {
    struct Sorted {
        float distance2 = 0.0F;
        TransparentDraw draw{};
    };
    std::vector<Sorted> sorted;
    sorted.reserve(candidates.size());
    for (const TransparentCandidate& candidate : candidates) {
        if (candidate.meshletCount == 0 || !transparentSphereVisible(camera, candidate.centre, candidate.radius)) {
            continue;
        }
        const glm::vec3 toCandidate = camera.position - candidate.centre;
        sorted.push_back({.distance2 = glm::dot(toCandidate, toCandidate),
                          .draw = {.world = candidate.world,
                                   .mesh_index = candidate.meshIndex,
                                   .material_index = candidate.materialIndex,
                                    .meshlet_count = candidate.meshletCount,
                                    .blend_mode = candidate.blendMode,
                                    .entity_index = candidate.entityIndex}});
    }
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const Sorted& a, const Sorted& b) { return a.distance2 > b.distance2; });
    if (sorted.size() > capacity) {
        sorted.resize(capacity);
    }
    std::vector<TransparentDraw> draws;
    draws.reserve(sorted.size());
    for (const Sorted& entry : sorted) {
        draws.push_back(entry.draw);
    }
    return draws;
}
