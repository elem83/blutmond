#pragma once
#include "frame/frame.hpp"

#include <expected>
#include <optional>
#include <string>
#include <string_view>

namespace frame {

auto readSceneFrameId(std::string_view scenePath) -> std::optional<std::string>;

// Resolves and validates the builder id. On failure the message lists the known ids.
auto resolveFrameId(std::string_view explicitId, std::string_view scenePath) -> std::expected<std::string, std::string>;

}  // namespace frame
