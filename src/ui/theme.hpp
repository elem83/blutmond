#pragma once
// ImGui look: fonts and style. Optional in the host sense -- if this is never
// called you get ImGui's defaults. Call once, after ImGui::CreateContext() and
// before the first NewFrame().
#include <imgui.h>

#include <string>

namespace ui {

struct Theme {
    // Display scale (HiDPI). Fonts and every style size multiply by it.
    // <= 0 means 1. BLUTMOND_UI_SCALE overrides it.
    float scale = 1.0f;
    // Base text size at scale 1.
    float textSize = 15.0f;
    // Accent, ImGui packed colour (IM_COL32).
    ImU32 accent = IM_COL32(198, 90, 82, 255);
    // Font paths. Empty = search assets/fonts/, then a few system locations.
    // BLUTMOND_UI_FONT / BLUTMOND_UI_MONO override them.
    std::string textFont;
    // Provides both the mono font and the icon glyphs (Nerd Font patch set).
    std::string monoFont;
    bool icons = true;
};

void applyTheme(const Theme& theme = {});

// Null when the font was not found (ImGui then uses its built-in bitmap font).
[[nodiscard]] auto textFont() -> ImFont*;
[[nodiscard]] auto monoFont() -> ImFont*;
[[nodiscard]] auto monoFontSmall() -> ImFont*;
[[nodiscard]] auto accent() -> ImU32;

// Font Awesome codepoints shipped by the Nerd Font patch set. Safe to use only
// when icons were actually merged (monoFont found and icons enabled); otherwise
// they render as '?'.
namespace icon {
inline constexpr const char* kGpu = "\uf2db";    // microchip
inline constexpr const char* kClock = "\uf017";  // clock
inline constexpr const char* kCube = "\uf1b2";   // cube
inline constexpr const char* kSun = "\uf185";    // sun
inline constexpr const char* kGear = "\uf013";   // gear
inline constexpr const char* kLayer = "\uf24c";  // layers
}  // namespace icon

}  // namespace ui
