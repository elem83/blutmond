#pragma once
#include "frame/frame.hpp"
#include "settings.hpp"

#include <cstdint>
#include <string_view>

namespace frame {

struct SettingsDiff {
    bool runtime = false;
    bool size = false;
    bool structural = false;
    bool scene = false;

    [[nodiscard]] auto any() const -> bool {
        return runtime || size || structural || scene;
    }
};

auto diffSettings(const RenderSettings& a, const RenderSettings& b) -> SettingsDiff;

auto structuralHash(std::string_view builderId, const SceneFrameCaps& caps, const RenderSettings& settings) -> uint64_t;

}  // namespace frame
