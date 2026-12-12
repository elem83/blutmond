#pragma once
#include <cstdint>

#include "shared/scene.inl"

#include <glm/glm.hpp>
#include <span>

// Group indices are the compact GPU ones (see Scene::load).
struct InstanceSource {
    std::span<const uint32_t> entityGroups;  // entity -> mesh group
    std::span<const glm::mat4> entityWorld;  // entity -> world matrix
    std::span<const GPUMesh> meshes;         // [group * MAX_LODS + lod], CPU copy of the mesh manifest
    std::span<const uint8_t> lodCounts;      // per group
    std::span<const GPUMaterial> materials;  // CPU copy of the material manifest
    std::span<const float> entityRadiusScale;
    std::span<const uint32_t> entityIndex;
    std::span<const uint32_t> entityMaterial;
    std::span<const uint32_t> entityFlags;
    std::span<const uint32_t> entityNodes;
    std::span<const int32_t> entitySkins;
    std::span<const uint32_t> entityScenes;
    std::span<const uint32_t> entityAssetGroups;
};
