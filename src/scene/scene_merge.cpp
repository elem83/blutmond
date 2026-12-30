#include "scene/fbx_loader.hpp"
#include "scene/scene_merge.hpp"

#include <chrono>

#include <algorithm>
#include <format>
#include <future>
#include <map>
#include <print>
#include <utility>

namespace {

auto isPathLike(std::string_view token) -> bool {
    return token.find('/') != std::string_view::npos || token.find('.') != std::string_view::npos ||
           token.starts_with("builtin:");
}

}  // namespace

auto mergeScenes(std::span<const CpuScene> scenes, const SceneLimits& limits, MergeStats* stats) -> CpuScene {
    MergeStats local;
    MergeStats& st = stats != nullptr ? *stats : local;
    st = {};
    st.scenes = static_cast<uint32_t>(scenes.size());

    CpuScene out;
    out.textures.emplace_back();
    out.materials.emplace_back();
    for (const CpuScene& s : scenes) {
        if (!s.textures.empty()) {
            out.textures[0] = s.textures[0];
            break;
        }
    }
    for (const CpuScene& s : scenes) {
        if (!s.materials.empty()) {
            out.materials[0] = s.materials[0];
            break;
        }
    }

    std::map<std::pair<std::string, bool>, uint32_t> textureKeys;
    for (const CpuScene& s : scenes) {
        // Textures (all of them, in source order).
        std::vector<uint32_t> texMap(s.textures.size(), 0);
        for (size_t t = 1; t < s.textures.size(); ++t) {
            const CpuTexture& tex = s.textures[t];
            const bool dedupe = !tex.path.empty() && tex.embedded.empty();
            std::pair<std::string, bool> key;
            if (dedupe) {
                key = {tex.path.lexically_normal().generic_string(), tex.srgb};
                if (const auto it = textureKeys.find(key); it != textureKeys.end()) {
                    texMap[t] = it->second;
                    ++st.texturesDeduplicated;
                    continue;
                }
            }
            texMap[t] = static_cast<uint32_t>(out.textures.size());
            out.textures.push_back(tex);
            if (dedupe) {
                textureKeys.emplace(std::move(key), texMap[t]);
            }
        }
        const auto mapTexture = [&](uint32_t t) { return t < texMap.size() ? texMap[t] : 0U; };

        // Materials: 0 -> the merged default, 1.. appended (or the default when over the limit).
        std::vector<uint32_t> matMap(s.materials.size(), 0);
        for (size_t m = 1; m < s.materials.size(); ++m) {
            if (out.materials.size() >= limits.maxMaterials) {
                ++st.materialsOverLimit;
                continue;
            }
            CpuMaterial mat = s.materials[m];
            mat.diffuseTex = mapTexture(mat.diffuseTex);
            mat.opacityTex = mapTexture(mat.opacityTex);
            mat.normalTex = mapTexture(mat.normalTex);
            mat.roughnessMetalnessTex = mapTexture(mat.roughnessMetalnessTex);
            mat.emissiveTex = mapTexture(mat.emissiveTex);
            matMap[m] = static_cast<uint32_t>(out.materials.size());
            out.materials.push_back(std::move(mat));
        }

        const uint32_t nodeOffset = static_cast<uint32_t>(out.nodes.size());
        for (const CpuNode& node : s.nodes) {
            CpuNode copy = node;
            copy.parent = node.parent >= 0 ? node.parent + static_cast<int32_t>(nodeOffset) : -1;
            for (uint32_t& child : copy.children) {
                child += nodeOffset;
            }
            out.nodes.push_back(std::move(copy));
        }
        const uint32_t skinOffset = static_cast<uint32_t>(out.skins.size());
        for (const CpuSkin& skin : s.skins) {
            CpuSkin copy = skin;
            for (uint32_t& joint : copy.joints) {
                joint += nodeOffset;
            }
            out.skins.push_back(std::move(copy));
        }
        for (const CpuAnimation& anim : s.animations) {
            CpuAnimation copy = anim;
            for (CpuChannel& channel : copy.channels) {
                if (channel.node != kNoNode) {
                    channel.node += nodeOffset;
                }
            }
            out.animations.push_back(std::move(copy));
        }

        // Mesh groups.
        std::vector<uint32_t> groupMap(s.meshGroups.size(), kDroppedGroup);
        for (size_t g = 0; g < s.meshGroups.size(); ++g) {
            if (out.meshGroups.size() >= limits.maxGroups) {
                ++st.droppedGroups;
                continue;
            }
            CpuMeshGroup group = s.meshGroups[g];
            group.materialIndex = group.materialIndex < matMap.size() ? matMap[group.materialIndex] : 0U;
            if (group.skinIndex >= 0) {
                group.skinIndex = static_cast<int32_t>(skinOffset) + group.skinIndex;
            }
            groupMap[g] = static_cast<uint32_t>(out.meshGroups.size());
            out.meshGroups.push_back(std::move(group));
        }

        // Entities.
        for (const CpuEntity& e : s.entities) {
            const bool inRange = e.meshGroupIndex < groupMap.size();
            const uint32_t group = inRange ? groupMap[e.meshGroupIndex] : kDroppedGroup;
            if (inRange && group == kDroppedGroup) {
                ++st.droppedEntities;  // its group was dropped by the group limit
                continue;
            }
            if (out.entities.size() >= limits.maxEntities) {
                ++st.droppedEntities;
                continue;
            }
            CpuEntity copy = e;
            copy.meshGroupIndex = group;
            if (copy.nodeIndex != kNoNode) {
                copy.nodeIndex += nodeOffset;
            }
            if (copy.skinIndex >= 0) {
                copy.skinIndex = static_cast<int32_t>(skinOffset) + copy.skinIndex;
            }
            out.entities.push_back(copy);
        }

        for (const CpuLight& light : s.lights) {
            CpuLight copy = light;
            if (copy.nodeIndex != kNoNode) {
                copy.nodeIndex += nodeOffset;
            }
            out.lights.push_back(copy);
        }
    }

    if (st.droppedGroups != 0 || st.droppedEntities != 0 || st.materialsOverLimit != 0) {
        std::println(stderr,
                     "scene merge: capacity exceeded (limits {} mesh groups / {} materials / {} entities): dropped {} "
                     "mesh group(s), {} entit(ies), {} material(s) fell back to the default",
                     limits.maxGroups, limits.maxMaterials, limits.maxEntities, st.droppedGroups, st.droppedEntities,
                     st.materialsOverLimit);
    }
    return out;
}

auto expandSceneSpec(std::string_view spec) -> std::vector<std::string> {
    std::vector<std::string> out;
    size_t begin = 0;
    while (begin <= spec.size()) {
        size_t end = spec.find('+', begin);
        if (end == std::string_view::npos) {
            end = spec.size();
        }
        const std::string_view token = spec.substr(begin, end - begin);
        begin = end + 1;
        if (token.empty()) {
            continue;
        }
        if (isPathLike(token)) {
            out.emplace_back(token);
        } else if (token == "curtains" || token == "ivy" || token == "trees" || token == "candles") {
            out.push_back(std::format("assets/scenes/intel-sponza-{}/scene.gltf", token));
        } else {
            out.push_back(std::format("assets/scenes/{}/scene.gltf", token));
        }
    }
    return out;
}

auto gatherScenePaths(std::string_view primary, std::span<const std::string> adds, bool sponzaAddons,
                      const std::function<bool(const std::string&)>& exists, std::vector<std::string>* skipped)
    -> std::vector<std::string> {
    std::vector<std::string> out;
    if (!primary.empty()) {
        out.emplace_back(primary);
    }
    for (const std::string& a : adds) {
        out.push_back(a);
    }
    if (sponzaAddons) {
        for (const char* addon : {kSponzaCurtainsScene, kSponzaIvyScene, kSponzaTreesScene, kSponzaCandlesScene}) {
            if (std::ranges::find(out, std::string{addon}) != out.end()) {
                continue;
            }
            if (exists(addon)) {
                out.emplace_back(addon);
            } else if (skipped != nullptr) {
                skipped->emplace_back(addon);
            }
        }
    }
    return out;
}

auto loadSceneSet(std::span<const std::string> paths, const SceneLimits& limits, MergeStats* stats)
    -> std::expected<CpuScene, std::string> {
    using Result = std::expected<CpuScene, std::string>;
    std::vector<std::future<Result>> jobs(paths.size());
    std::vector<double> seconds(paths.size(), 0.0);
    for (size_t i = 0; i < paths.size(); ++i) {
        jobs[i] = std::async(std::launch::async, [&paths, &seconds, i]() -> Result {
            const auto t0 = std::chrono::steady_clock::now();
            auto r = loadScene(std::filesystem::path{paths[i]});
            seconds[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return r;
        });
    }
    std::vector<CpuScene> scenes;
    scenes.reserve(paths.size());
    std::string error;
    for (size_t i = 0; i < jobs.size(); ++i) {
        Result r = jobs[i].get();  // all jobs are joined even after a failure
        if (!r) {
            if (error.empty()) {
                error = std::format("{}: {}", paths[i], r.error());
            }
            continue;
        }
        if (paths.size() > 1) {
            std::println("scene '{}': parsed in {:.2f} s: {} mesh groups, {} materials, {} textures, {} entities",
                         paths[i], seconds[i], r->meshGroups.size(), r->materials.size(), r->textures.size(),
                         r->entities.size());
        }
        scenes.push_back(std::move(*r));
    }
    if (!error.empty()) {
        return std::unexpected(error);
    }
    if (scenes.size() == 1) {
        return std::move(scenes[0]);
    }
    return mergeScenes(scenes, limits, stats);
}
