#include "scene/bc_cook.hpp"

#include "scene/bc_encode.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/fbx_loader.hpp"
#include "scene/scene.hpp"

#include <chrono>
#include <optional>
#include <print>
#include <vector>

namespace scene {

auto cookTextures(std::span<const std::string> scenePaths, uint32_t maxTextureSize,
                  const std::filesystem::path& cacheDir, int pruneDays) -> CookStats {
    const auto start = std::chrono::steady_clock::now();
    CookStats stats;

    for (const std::string& path : scenePaths) {
        const auto cpu = loadScene(path);
        if (!cpu) {
            std::println(stderr, "bc-cook: {}: {}", path, cpu.error());
            ++stats.failed;
            continue;
        }

        // Which textures are normal maps is read off the materials, the same rule the runtime uses.
        std::vector<bool> isNormal(cpu->textures.size(), false);
        for (const CpuMaterial& m : cpu->materials) {
            for (const uint32_t index : {m.normalTex, m.clearcoatNormalTex}) {
                if (index < isNormal.size()) {
                    isNormal[index] = true;
                }
            }
        }

        for (size_t i = 1; i < cpu->textures.size(); ++i) {  // [0] is the white placeholder
            if (!cpu->textures[i].valid) {
                continue;
            }
            const std::optional<DecodedImage> decoded = decodeTexture(cpu->textures[i], maxTextureSize);
            if (!decoded) {
                ++stats.skipped;
                continue;
            }
            const BcUsage usage = isNormal[i] ? BcUsage::Normal : BcUsage::Color;
            const auto bc = encodeBcCached(decoded->rgba, decoded->width, decoded->height, usage,
                                           cpu->textures[i].srgb, cacheDir, true);
            if (bc) {
                ++stats.encoded;
            } else {
                ++stats.skipped;
            }
        }
    }

    if (pruneDays > 0) {
        stats.pruned = pruneBcCache(cacheDir, pruneDays);
    }
    stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return stats;
}

}  // namespace scene
