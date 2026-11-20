#include "frame/registry.hpp"

#include <algorithm>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>

namespace frame {

namespace {

auto registry() -> std::unordered_map<std::string, FrameBuilder>& {
    static std::unordered_map<std::string, FrameBuilder> frames;
    return frames;
}

auto builtinsRegistered() -> bool& {
    static bool registered = false;
    return registered;
}

void ensureBuiltins() {
    if (builtinsRegistered()) {
        return;
    }
    builtinsRegistered() = true;
    registry().emplace(std::string{defaultFrameId()}, defaultFrame);
    registry().emplace("no-gtao", noGtaoFrame);
    registry().emplace("menu", menuFrame);
    registry().emplace("glass", glassFrame);
}

auto knownIds() -> std::string {
    const std::vector<std::string_view> ids = frameIds();
    std::string out;
    for (const std::string_view id : ids) {
        if (!out.empty()) {
            out += ", ";
        }
        out += id;
    }
    return out;
}

}  // namespace

void registerFrame(const std::string_view id, const FrameBuilder fn) {
    // A duplicate id is a programming error: the registry owns one builder per id.
    const bool inserted = registry().emplace(std::string{id}, fn).second;
    assert(inserted && "duplicate frame builder id");
    (void)inserted;
}

auto findFrame(const std::string_view id) -> FrameBuilder {
    ensureBuiltins();
    const auto it = registry().find(std::string{id});
    return it != registry().end() ? it->second : nullptr;
}

auto frameIds() -> std::vector<std::string_view> {
    ensureBuiltins();
    std::vector<std::string_view> ids;
    ids.reserve(registry().size());
    for (const auto& [id, fn] : registry()) {
        (void)fn;
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

auto defaultFrameId() -> std::string_view {
    return "default";
}

auto readSceneFrameId(const std::string_view scenePath) -> std::optional<std::string> {
    if (scenePath.empty()) {
        return std::nullopt;
    }
    std::error_code ec;
    const std::filesystem::path path{std::string{scenePath} + ".frame"};
    if (!std::filesystem::is_regular_file(path, ec)) {
        return std::nullopt;
    }
    std::ifstream file(path);
    if (!file) {
        return std::nullopt;
    }
    std::string line;
    while (std::getline(file, line)) {
        const size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            continue;
        }
        const size_t last = line.find_last_not_of(" \t\r\n");
        std::string token = line.substr(first, last - first + 1);
        if (token.empty() || token[0] == '#') {
            continue;
        }
        return token;
    }
    return std::nullopt;
}

auto resolveFrameId(const std::string_view explicitId, const std::string_view scenePath)
    -> std::expected<std::string, std::string> {
    ensureBuiltins();
    const std::string id = !explicitId.empty() ? std::string{explicitId}
                                               : readSceneFrameId(scenePath).value_or(std::string{defaultFrameId()});
    if (findFrame(id) == nullptr) {
        return std::unexpected("unknown frame builder '" + id + "' (known: " + knownIds() + ")");
    }
    return id;
}

}  // namespace frame
