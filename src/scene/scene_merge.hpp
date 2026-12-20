#pragma once
#include <cstdint>

#include "scene/gltf_loader.hpp"
#include "scene/scene_limits.hpp"

#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct MergeStats {
    uint32_t scenes = 0;
    uint32_t texturesDeduplicated = 0;
    uint64_t droppedGroups = 0;
    uint64_t droppedEntities = 0;
    uint64_t materialsOverLimit = 0;
};

// The result always has texture 0 (placeholder) and material 0 (default), also for no inputs.
auto mergeScenes(std::span<const CpuScene> scenes, const SceneLimits& limits = {}, MergeStats* stats = nullptr)
    -> CpuScene;

inline constexpr const char* kSponzaCurtainsScene = "assets/scenes/intel-sponza-curtains/scene.gltf";
inline constexpr const char* kSponzaIvyScene = "assets/scenes/intel-sponza-ivy/scene.gltf";
inline constexpr const char* kSponzaTreesScene = "assets/scenes/intel-sponza-trees/scene.gltf";
inline constexpr const char* kSponzaCandlesScene = "assets/scenes/intel-sponza-candles/scene.gltf";

auto expandSceneSpec(std::string_view spec) -> std::vector<std::string>;

auto gatherScenePaths(std::string_view primary, std::span<const std::string> adds, bool sponzaAddons,
                      const std::function<bool(const std::string&)>& exists,
                      std::vector<std::string>* skipped = nullptr) -> std::vector<std::string>;

auto loadSceneSet(std::span<const std::string> paths, const SceneLimits& limits = {}, MergeStats* stats = nullptr)
    -> std::expected<CpuScene, std::string>;
