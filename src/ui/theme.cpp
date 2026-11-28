#include "ui/theme.hpp"

#include <cmath>
#include <cstdlib>

#include <algorithm>
#include <filesystem>
#include <print>
#include <vector>

namespace ui {

namespace {

ImFont* g_text = nullptr;
ImFont* g_mono = nullptr;
ImFont* g_monoSmall = nullptr;
ImU32 g_accent = IM_COL32(198, 90, 82, 255);

auto withAlpha(const ImU32 color, const int alpha) -> ImU32 {
    return (color & 0x00FFFFFFU) | (static_cast<ImU32>(alpha) << 24U);
}

auto envOr(const char* name, const std::string& fallback) -> std::string {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0' ? std::string{value} : fallback;
}

auto envFloat(const char* name, const float fallback) -> float {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const float parsed = std::strtof(value, &end);
    return end != value && parsed > 0.0F ? parsed : fallback;
}

// First existing candidate, or an empty string.
auto findFont(const std::vector<std::string>& candidates) -> std::string {
    std::error_code ec;
    for (const std::string& path : candidates) {
        if (!path.empty() && std::filesystem::is_regular_file(path, ec)) {
            return path;
        }
    }
    return {};
}

auto textFontCandidates(const std::string& requested) -> std::vector<std::string> {
    return {
        requested,
        "assets/fonts/text.ttf",
        "assets/fonts/Inter-Regular.ttf",
        "assets/fonts/AdwaitaSans-Regular.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/LiberationSans-Regular.ttf",
    };
}

auto monoFontCandidates(const std::string& requested) -> std::vector<std::string> {
    return {
        requested,
        "assets/fonts/mono.ttf",
        "assets/fonts/JetBrainsMonoNerdFont-Regular.ttf",
        "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf",
        "/usr/share/fonts/JetBrainsMono/JetBrainsMonoNerdFont-Regular.ttf",
        "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    };
}

const ImWchar kIconGlyphRange[] = {0xf000, 0xf2ff, 0};

void applyStyle(ImGuiStyle& style, const float scale, const ImU32 accentColor) {
    ImGuiStyle defaults;
    style = defaults;

    style.WindowRounding = 4.0F;
    style.ChildRounding = 2.0F;
    style.FrameRounding = 2.0F;
    style.PopupRounding = 2.0F;
    style.ScrollbarRounding = 4.0F;
    style.GrabRounding = 2.0F;
    style.TabRounding = 2.0F;

    style.WindowBorderSize = 1.0F;
    style.ChildBorderSize = 1.0F;
    style.FrameBorderSize = 0.0F;
    style.PopupBorderSize = 1.0F;

    style.WindowPadding = ImVec2(14.0F, 12.0F);
    style.FramePadding = ImVec2(9.0F, 5.0F);
    style.CellPadding = ImVec2(8.0F, 4.0F);
    style.ItemSpacing = ImVec2(9.0F, 7.0F);
    style.ItemInnerSpacing = ImVec2(7.0F, 5.0F);
    style.IndentSpacing = 18.0F;
    style.ScrollbarSize = 10.0F;
    style.GrabMinSize = 10.0F;
    style.WindowTitleAlign = ImVec2(0.0F, 0.5F);
    style.WindowMenuButtonPosition = ImGuiDir_None;

    ImVec4* c = style.Colors;
    c[ImGuiCol_Text] = ImColor(IM_COL32(214, 218, 225, 255));
    c[ImGuiCol_TextDisabled] = ImColor(IM_COL32(106, 114, 128, 255));
    c[ImGuiCol_WindowBg] = ImColor(IM_COL32(20, 22, 26, 242));
    c[ImGuiCol_ChildBg] = ImColor(IM_COL32(23, 26, 31, 255));
    c[ImGuiCol_PopupBg] = ImColor(IM_COL32(26, 30, 36, 250));
    c[ImGuiCol_Border] = ImColor(IM_COL32(42, 47, 56, 255));
    c[ImGuiCol_BorderShadow] = ImColor(IM_COL32(0, 0, 0, 0));
    c[ImGuiCol_FrameBg] = ImColor(IM_COL32(31, 36, 43, 255));
    c[ImGuiCol_FrameBgHovered] = ImColor(IM_COL32(38, 44, 53, 255));
    c[ImGuiCol_FrameBgActive] = ImColor(IM_COL32(46, 53, 63, 255));
    c[ImGuiCol_TitleBg] = ImColor(IM_COL32(20, 22, 26, 255));
    c[ImGuiCol_TitleBgActive] = ImColor(IM_COL32(26, 30, 36, 255));
    c[ImGuiCol_TitleBgCollapsed] = ImColor(IM_COL32(20, 22, 26, 200));
    c[ImGuiCol_MenuBarBg] = ImColor(IM_COL32(23, 26, 31, 255));
    c[ImGuiCol_ScrollbarBg] = ImColor(IM_COL32(0, 0, 0, 0));
    c[ImGuiCol_ScrollbarGrab] = ImColor(IM_COL32(51, 58, 69, 255));
    c[ImGuiCol_ScrollbarGrabHovered] = ImColor(IM_COL32(65, 74, 87, 255));
    c[ImGuiCol_ScrollbarGrabActive] = ImColor(IM_COL32(78, 89, 104, 255));
    c[ImGuiCol_CheckMark] = ImColor(accentColor);
    c[ImGuiCol_SliderGrab] = ImColor(accentColor);
    c[ImGuiCol_SliderGrabActive] = ImColor(withAlpha(accentColor, 255));
    c[ImGuiCol_Button] = ImColor(IM_COL32(35, 41, 49, 255));
    c[ImGuiCol_ButtonHovered] = ImColor(IM_COL32(44, 51, 61, 255));
    c[ImGuiCol_ButtonActive] = ImColor(accentColor);
    c[ImGuiCol_Header] = ImColor(withAlpha(accentColor, 64));
    c[ImGuiCol_HeaderHovered] = ImColor(withAlpha(accentColor, 96));
    c[ImGuiCol_HeaderActive] = ImColor(withAlpha(accentColor, 140));
    c[ImGuiCol_Separator] = ImColor(IM_COL32(42, 47, 56, 255));
    c[ImGuiCol_SeparatorHovered] = ImColor(withAlpha(accentColor, 160));
    c[ImGuiCol_SeparatorActive] = ImColor(accentColor);
    c[ImGuiCol_ResizeGrip] = ImColor(withAlpha(accentColor, 40));
    c[ImGuiCol_ResizeGripHovered] = ImColor(withAlpha(accentColor, 110));
    c[ImGuiCol_ResizeGripActive] = ImColor(withAlpha(accentColor, 190));
    c[ImGuiCol_Tab] = ImColor(IM_COL32(26, 30, 36, 255));
    c[ImGuiCol_TabHovered] = ImColor(withAlpha(accentColor, 110));
    c[ImGuiCol_TabSelected] = ImColor(IM_COL32(35, 41, 49, 255));
    c[ImGuiCol_TabDimmed] = ImColor(IM_COL32(20, 22, 26, 255));
    c[ImGuiCol_TabDimmedSelected] = ImColor(IM_COL32(28, 32, 38, 255));
    c[ImGuiCol_PlotLines] = ImColor(IM_COL32(150, 160, 176, 255));
    c[ImGuiCol_PlotLinesHovered] = ImColor(accentColor);
    c[ImGuiCol_PlotHistogram] = ImColor(accentColor);
    c[ImGuiCol_PlotHistogramHovered] = ImColor(withAlpha(accentColor, 200));
    c[ImGuiCol_TableHeaderBg] = ImColor(IM_COL32(26, 30, 36, 255));
    c[ImGuiCol_TableBorderStrong] = ImColor(IM_COL32(42, 47, 56, 255));
    c[ImGuiCol_TableBorderLight] = ImColor(IM_COL32(34, 39, 47, 255));
    c[ImGuiCol_TableRowBg] = ImColor(IM_COL32(0, 0, 0, 0));
    c[ImGuiCol_TableRowBgAlt] = ImColor(IM_COL32(255, 255, 255, 6));
    c[ImGuiCol_TextSelectedBg] = ImColor(withAlpha(accentColor, 90));
    c[ImGuiCol_NavHighlight] = ImColor(accentColor);
    c[ImGuiCol_DragDropTarget] = ImColor(accentColor);

    style.ScaleAllSizes(scale);
}

}  // namespace

void applyTheme(const Theme& theme) {
    ImGuiIO& io = ImGui::GetIO();
    const float scale = envFloat("BLUTMOND_UI_SCALE", theme.scale > 0.0F ? theme.scale : 1.0F);
    g_accent = theme.accent;
    applyStyle(ImGui::GetStyle(), scale, theme.accent);

    const float size = theme.textSize * scale;
    const float small = std::max(size - (2.0F * scale), size * 0.7F);

    const std::string textPath = findFont(textFontCandidates(envOr("BLUTMOND_UI_FONT", theme.textFont)));
    const std::string monoPath = findFont(monoFontCandidates(envOr("BLUTMOND_UI_MONO", theme.monoFont)));

    ImFontConfig cfg;
    cfg.OversampleH = 2;
    cfg.OversampleV = 1;
    cfg.PixelSnapH = false;

    if (!textPath.empty()) {
        g_text = io.Fonts->AddFontFromFileTTF(textPath.c_str(), size, &cfg);
    } else {
        std::println(stderr, "ui: no UI font found, using the ImGui bitmap font");
        g_text = io.Fonts->AddFontDefault();
    }

    if (!monoPath.empty()) {
        g_mono = io.Fonts->AddFontFromFileTTF(monoPath.c_str(), size, &cfg);
        g_monoSmall = io.Fonts->AddFontFromFileTTF(monoPath.c_str(), small, &cfg);
        if (theme.icons && g_text != nullptr) {
            ImFontConfig icons;
            icons.MergeMode = true;
            icons.PixelSnapH = true;
            icons.GlyphMinAdvanceX = size;
            icons.GlyphOffset = ImVec2(0.0F, std::floor(size * 0.08F));
            io.Fonts->AddFontFromFileTTF(monoPath.c_str(), size, &icons, kIconGlyphRange);
        }
    } else if (theme.icons) {
        std::println(stderr, "ui: no mono font found, icons disabled");
    }
}

auto textFont() -> ImFont* {
    return g_text;
}

auto monoFont() -> ImFont* {
    return g_mono;
}

auto monoFontSmall() -> ImFont* {
    return g_monoSmall;
}

auto accent() -> ImU32 {
    return g_accent;
}

}  // namespace ui
