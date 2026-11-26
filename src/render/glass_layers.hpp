#pragma once
#include <algorithm>
#include <cstdint>

struct GlassLayerRange {
    uint32_t first = 0;
    uint32_t last = 0;
    [[nodiscard]] constexpr auto empty() const -> bool {
        return first >= last;
    }
};

// `secondLayerDeclared` false = one composite pass, which draws everything.
constexpr auto glassLayerRange(const uint32_t drawCount, const bool secondLayerDeclared, const bool second)
    -> GlassLayerRange {
    if (!secondLayerDeclared || drawCount <= 1U) {
        return second ? GlassLayerRange{} : GlassLayerRange{.first = 0, .last = drawCount};
    }
    const uint32_t half = std::max(drawCount / 2U, 1U);
    return second ? GlassLayerRange{.first = half, .last = drawCount} : GlassLayerRange{.first = 0, .last = half};
}
