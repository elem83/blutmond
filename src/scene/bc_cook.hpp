#pragma once
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

namespace scene {

// Offline half of the texture path. Encodes every texture of the given scene set into `cacheDir`, so the
// runtime only ever sees cache hits. Creates no Vulkan device: safe to run in a CI container or on a
// build machine with no GPU.
//
// This is the entry point an engine cooker should call. `--bc-cook` in the blutmond binary is a thin
// wrapper around it.
struct CookStats {
    uint32_t encoded = 0;
    uint32_t skipped = 0;   // undecodable or empty source
    uint32_t failed = 0;    // scene failed to load
    std::size_t pruned = 0; // stale blobs removed
    double seconds = 0.0;
};

// pruneDays <= 0 disables pruning. Blobs are content addressed, so an unused file is never needed again.
auto cookTextures(std::span<const std::string> scenePaths, uint32_t maxTextureSize,
                  const std::filesystem::path& cacheDir, int pruneDays = 30) -> CookStats;

}  // namespace scene
