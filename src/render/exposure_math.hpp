#pragma once
#include <cmath>
#include <cstdint>

#include <algorithm>
#include <span>

inline constexpr uint32_t kExposureBinCount = 256;
inline constexpr float kExposureMinEv = -8.0F;
inline constexpr float kExposureMaxEv = 8.0F;
inline constexpr uint32_t kExposureMaxWeight = 16;  // weight of a pixel at the screen centre (edges and corners: 1)
// Exposure policy. The tonemap multiplies the scene referred HDR colour by `exposure` (the ONLY place the exposure is
// applied) and AgX (tonemap.slang) maps exposed 1.0 to middle grey, so the exposure maps the average luminance to
// kExposureKey (a little below 1: the log average of a scene with bright sky and dark corners sits under the "visually
// average" luminance, and Timberdoodle uses 1 / 1.2 as well: autoexposure.glsl compute_exposure() = 1 / (1.2 *
// 2^ev100), the same key 0.83; its extra compensation curve is not ported, our dark-scene limit is the clamp below).
// Sky pixels are NOT metered (autoexposure.slang skips pixels without a triangle), so a GI-darkened outdoor scene is
// exposed for its geometry. The clamp is [-8, +8] EV around 1: the histogram [-8, 8] EV with key 0.8 asks for 0.003 ..
// 205 at the very most, so it only guards against NaN / degenerate input. Manual compensation (--exposure-comp <EV>)
// multiplies on top of it, in the tonemap (GlobalData::exposure).
inline constexpr float kExposureKey = 0.8F;
inline constexpr float kMinExposure = 1.0F / 256.0F;
inline constexpr float kMaxExposure = 256.0F;

inline constexpr float kSkyReferenceLuminance = 0.95F;
inline constexpr float kSkyMaxExposedLuminance = 2.0F;

inline auto skyBackdropScale(float totalExposure) -> float {
    if (!(totalExposure > 0.0F) || !std::isfinite(totalExposure)) {
        return 1.0F;
    }
    return std::min(1.0F, kSkyMaxExposedLuminance / (totalExposure * kSkyReferenceLuminance));
}
inline constexpr float kHighlightMass =
    0.05F;  // the brightest 5 % of the (metered, centre weighted) pixels are the highlights
inline constexpr float kHighlightFraction = 0.1F;
inline constexpr float kExposureAdaptSpeed = 2.0F;  // 1 / s, in EV space: tau = 0.5 s

// Bin of a luminance (see the header comment). Never returns more than kExposureBinCount - 1.
inline auto luminanceToBin(float luminance, float minEv, float maxEv) -> uint32_t {
    if (!(luminance > 0.0F)) {  // 0, negative, NaN
        return 0;
    }
    const float ev = std::log2(luminance);
    if (ev < minEv) {
        return 0;
    }
    const float t = std::clamp((ev - minEv) / (maxEv - minEv), 0.0F, 1.0F);  // +inf -> 1
    return 1U + static_cast<uint32_t>((t * static_cast<float>(kExposureBinCount - 2U)) + 0.5F);
}

// log2 luminance of a bin (bin >= 1).
inline auto binToEv(uint32_t bin, float minEv, float maxEv) -> float {
    return minEv + (static_cast<float>(bin - 1U) / static_cast<float>(kExposureBinCount - 2U) * (maxEv - minEv));
}

inline auto computeAverageLuminance(std::span<const uint32_t> histogram, float minEv, float maxEv,
                                    float previousLuminance) -> float {
    double total = 0.0;
    double weightedEv = 0.0;
    for (uint32_t bin = 1; bin < histogram.size(); ++bin) {
        const double count = static_cast<double>(histogram[bin]);
        total += count;
        weightedEv += count * static_cast<double>(binToEv(bin, minEv, maxEv));
    }
    if (!(total > 0.0)) {
        return previousLuminance;
    }
    return std::exp2(static_cast<float>(weightedEv / total));
}

inline auto computeHighlightLuminance(std::span<const uint32_t> histogram, float fraction, float minEv, float maxEv,
                                      float fallback) -> float {
    double total = 0.0;
    for (uint32_t bin = 1; bin < histogram.size(); ++bin) {
        total += static_cast<double>(histogram[bin]);
    }
    const double wanted = total * static_cast<double>(std::clamp(fraction, 0.0F, 1.0F));
    if (!(wanted > 0.0)) {
        return fallback;
    }
    double remaining = wanted;
    double sum = 0.0;
    for (uint32_t bin = static_cast<uint32_t>(histogram.size()) - 1U; bin >= 1U && remaining > 0.0; --bin) {
        const double take = std::min(static_cast<double>(histogram[bin]), remaining);
        sum += take * static_cast<double>(std::exp2(binToEv(bin, minEv, maxEv)));
        remaining -= take;
    }
    return static_cast<float>(sum / wanted);
}

inline auto meteredLuminance(float average, float highlight) -> float {
    return std::max(average, highlight * kHighlightFraction);
}

inline auto adaptLuminance(float previous, float target, float dt, float speed) -> float {
    if (!(previous > 0.0F) || !std::isfinite(previous)) {
        return target;
    }
    if (!(dt > 0.0F)) {
        return previous;
    }
    const float evPrevious = std::log2(previous);
    const float evTarget = std::log2(target);
    const float blend = 1.0F - std::exp(-dt * speed);
    return std::exp2(evPrevious + ((evTarget - evPrevious) * blend));
}

inline auto exposureFromLuminance(float averageLuminance, float key, float minExposure, float maxExposure) -> float {
    const float lum = std::max(averageLuminance, 1.0e-9F);
    return std::clamp(key / lum, minExposure, maxExposure);
}

inline auto exposureCentreWeight(float u, float v) -> uint32_t {
    const float dx = (u - 0.5F) * 2.0F;
    const float dy = (v - 0.5F) * 2.0F;
    const float falloff = std::clamp(1.0F - ((dx * dx) + (dy * dy)), 0.0F, 1.0F);
    return 1U + static_cast<uint32_t>(falloff * static_cast<float>(kExposureMaxWeight - 1U));
}
