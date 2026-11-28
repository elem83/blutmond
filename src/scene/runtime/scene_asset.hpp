#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

#include <glm/glm.hpp>

#include "scene/gltf_loader.hpp"
#include "scene/meshlets.hpp"
#include "scene/runtime/handles.hpp"

namespace scene::runtime {

enum class AssetState : uint8_t {
    Loading,
    Ready,
    Failed,
};

struct SceneAsset {
    AssetHandle handle{};
    std::filesystem::path path;
    bool builtin = false;
    AssetState state = AssetState::Ready;
    glm::mat4 world{1.0F};
    CpuScene cpu;
    std::vector<std::vector<BuiltLod>> lods;
    int sceneIndex = -1;
};

}
