#pragma once

#include "scene/gltf_loader.hpp"

#include <expected>
#include <filesystem>
#include <span>
#include <string>

auto isFbxPath(const std::filesystem::path& path) -> bool;
auto loadFbx(const std::filesystem::path& path) -> std::expected<CpuScene, std::string>;
auto loadFbxFromMemory(std::span<const std::byte> data, const std::filesystem::path& baseDir)
    -> std::expected<CpuScene, std::string>;
auto loadScene(const std::filesystem::path& path) -> std::expected<CpuScene, std::string>;
