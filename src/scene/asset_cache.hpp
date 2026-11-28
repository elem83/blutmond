#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "scene/gltf_loader.hpp"
#include "scene/meshlets.hpp"

namespace scene::cache {

constexpr uint32_t kFormatVersion = 1;
constexpr uint32_t kLodGeneratorVersion = 1;

struct Options {
    std::filesystem::path dir = "cache/assets";
    bool enabled = true;
    bool rebuild = false;
};

struct Stats {
    uint32_t groups = 0;
    uint32_t hits = 0;
    uint32_t misses = 0;
    uint64_t bytesRead = 0;
    uint64_t bytesWritten = 0;
    double loadSeconds = 0.0;
    double buildSeconds = 0.0;
};

struct Entry {
    uint64_t meshHash = 0;
    std::vector<BuiltLod> lods;
};

auto paramsHash() -> uint64_t;

auto hashMesh(const MeshInput& mesh) -> uint64_t;
auto hashFile(const std::filesystem::path& path) -> std::expected<uint64_t, std::string>;

auto encode(const std::vector<Entry>& entries) -> std::vector<std::byte>;
auto decode(std::span<const std::byte> bytes, std::string* error) -> std::optional<std::vector<Entry>>;

auto readFile(const std::filesystem::path& path) -> std::expected<std::vector<std::byte>, std::string>;
auto writeFile(const std::filesystem::path& path, std::span<const std::byte> bytes)
    -> std::expected<void, std::string>;

auto buildLods(const CpuScene& cpu) -> std::vector<std::vector<BuiltLod>>;

auto loadLods(const std::filesystem::path& sourcePath, const CpuScene& cpu, const Options& options,
              Stats* stats) -> std::vector<std::vector<BuiltLod>>;

auto prune(const std::filesystem::path& dir, uint64_t keepParams, std::chrono::seconds maxAge) -> uint32_t;

}
