#pragma once

#include <cmath>

#include <optional>


inline constexpr float kOverlayMsTau = 0.35F;

inline auto smoothMs(std::optional<float> previous, float nowMs, float dtSeconds) -> float {
    if (std::isfinite(nowMs) && previous != std::nullopt && dtSeconds > 0.0F) {
        return *previous + (1.0F - std::exp(-dtSeconds / kOverlayMsTau)) * (nowMs - *previous);
    }
    if (std::isfinite(nowMs)) {
        return previous == std::nullopt ? nowMs : (std::isfinite(*previous) ? *previous : nowMs);
    }
    return previous.value_or(0.0F);
}

// FPS of a smoothed frame time; 0 for anything a division would not survive.
inline auto fpsFromMs(float ms) -> float {
    if (!std::isfinite(ms) || ms <= 0.0F) {
        return 0.0F;
    }
    return 1000.0F / ms;
}
