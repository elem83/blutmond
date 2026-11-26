#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/camera_pose.hpp"

#include <algorithm>
#include <array>
#include <glm/glm.hpp>
#include <optional>
#include <vector>

namespace flicker {

inline auto luma(const uint8_t* rgba) -> float {
    return ((0.2126F * static_cast<float>(rgba[0])) + (0.7152F * static_cast<float>(rgba[1])) +
            (0.0722F * static_cast<float>(rgba[2]))) *
           (1.0F / 255.0F);
}

// 8 bit luma of an RGBA8 image.
inline auto luma8(const std::vector<uint8_t>& rgba) -> std::vector<uint8_t> {
    std::vector<uint8_t> out(rgba.size() / 4);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<uint8_t>(std::lround(std::clamp(luma(&rgba[i * 4]), 0.0F, 1.0F) * 255.0F));
    }
    return out;
}

struct PairStats {
    double meanAbs = 0.0;
    double meanShift = 0.0;
    double meanAbsNorm = 0.0;
    uint32_t over = 0;
    uint32_t darkPixels = 0;
    uint32_t darkOver = 0;
    double darkMeanAbs = 0.0;
    double darkMeanAbsNorm = 0.0;
};

// A set of pixels (1 = member) and its statistics over a frame pair / triple / error image.
struct RegionStat {
    uint32_t pixels = 0;
    double meanAbs = 0.0;
    uint32_t over = 0;  // pixels above the threshold
};

using Mask = std::vector<uint8_t>;

inline auto heatRgba(const std::vector<float>& values, float fullScale) -> std::vector<uint8_t> {
    std::vector<uint8_t> out(values.size() * 4, 255);
    const float inv = 1.0F / std::max(fullScale, 1e-6F);
    for (size_t i = 0; i < values.size(); ++i) {
        const float v = std::clamp(values[i] * inv, 0.0F, 1.0F);
        out[(i * 4) + 0] = static_cast<uint8_t>(std::lround(std::clamp(3.0F * v, 0.0F, 1.0F) * 255.0F));
        out[(i * 4) + 1] = static_cast<uint8_t>(std::lround(std::clamp((3.0F * v) - 1.0F, 0.0F, 1.0F) * 255.0F));
        out[(i * 4) + 2] = static_cast<uint8_t>(std::lround(std::clamp((3.0F * v) - 2.0F, 0.0F, 1.0F) * 255.0F));
    }
    return out;
}

class Recorder {
   public:
    Recorder(uint32_t width, uint32_t height, float threshold, float darkLimit)
        : w_(width), h_(height), threshold_(threshold), dark_(darkLimit) {}

    void add(const std::vector<uint8_t>& rgba) {
        const size_t n = static_cast<size_t>(w_) * h_;
        std::vector<float> cur(n);
        std::vector<uint8_t> cur8(n);
        for (size_t i = 0; i < n; ++i) {
            cur[i] = luma(&rgba[i * 4]);
            cur8[i] = static_cast<uint8_t>(std::lround(std::clamp(cur[i], 0.0F, 1.0F) * 255.0F));
        }
        if (!prev_.empty()) {
            pairs_.push_back(pairStats(prev_, cur));
        }
        prev_ = std::move(cur);
        frames_.push_back(std::move(cur8));
    }

    auto pairs() const -> const std::vector<PairStats>& {
        return pairs_;
    }
    auto frameCount() const -> size_t {
        return frames_.size();
    }
    // 8 bit luma of recorded frame `i` (0 = the first added).
    auto frame(size_t i) const -> const std::vector<uint8_t>& {
        return frames_[i];
    }
    auto width() const -> uint32_t {
        return w_;
    }
    auto height() const -> uint32_t {
        return h_;
    }
    auto threshold() const -> float {
        return threshold_;
    }
    auto darkLimit() const -> float {
        return dark_;
    }

    // Mean of the per pair statistics (counts rounded).
    auto average() const -> PairStats {
        return average(0, pairs_.size());
    }
    auto average(size_t first, size_t count) const -> PairStats {
        PairStats a;
        count = std::min(count, pairs_.size() - std::min(first, pairs_.size()));
        if (count == 0) {
            return a;
        }
        double over = 0.0;
        double darkPixels = 0.0;
        double darkOver = 0.0;
        for (size_t i = first; i < first + count; ++i) {
            const PairStats& p = pairs_[i];
            a.meanAbs += p.meanAbs;
            a.meanShift += p.meanShift;
            a.meanAbsNorm += p.meanAbsNorm;
            a.darkMeanAbs += p.darkMeanAbs;
            a.darkMeanAbsNorm += p.darkMeanAbsNorm;
            over += p.over;
            darkPixels += p.darkPixels;
            darkOver += p.darkOver;
        }
        const double inv = 1.0 / static_cast<double>(count);
        a.meanAbs *= inv;
        a.meanShift *= inv;
        a.meanAbsNorm *= inv;
        a.darkMeanAbs *= inv;
        a.darkMeanAbsNorm *= inv;
        a.over = static_cast<uint32_t>(std::lround(over * inv));
        a.darkPixels = static_cast<uint32_t>(std::lround(darkPixels * inv));
        a.darkOver = static_cast<uint32_t>(std::lround(darkOver * inv));
        return a;
    }

    auto heatmapRgba(float fullScale, size_t first = 0, size_t count = SIZE_MAX) const -> std::vector<uint8_t> {
        const size_t n = static_cast<size_t>(w_) * h_;
        std::vector<float> acc(n, 0.0F);
        const size_t pairCount = frames_.empty() ? 0 : frames_.size() - 1;
        first = std::min(first, pairCount);
        count = std::min(count, pairCount - first);
        for (size_t p = first; p < first + count; ++p) {
            for (size_t i = 0; i < n; ++i) {
                acc[i] += std::abs(static_cast<float>(frames_[p + 1][i]) - static_cast<float>(frames_[p][i]));
            }
        }
        const float scale = count > 0 ? 1.0F / (255.0F * static_cast<float>(count)) : 0.0F;
        for (float& a : acc) {
            a *= scale;
        }
        return heatRgba(acc, fullScale);
    }

   private:
    auto pairStats(const std::vector<float>& a, const std::vector<float>& b) const -> PairStats {
        const size_t n = a.size();
        PairStats s;
        double sumAbs = 0.0;
        double sumDiff = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const float d = b[i] - a[i];
            sumAbs += std::abs(d);
            sumDiff += d;
            if (std::abs(d) > threshold_) {
                ++s.over;
            }
        }
        const double shift = sumDiff / static_cast<double>(n);
        double sumNorm = 0.0;
        double darkAbs = 0.0;
        double darkNorm = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const float d = b[i] - a[i];
            sumNorm += std::abs(static_cast<double>(d) - shift);
            if (a[i] < dark_) {
                ++s.darkPixels;
                darkAbs += std::abs(d);
                darkNorm += std::abs(static_cast<double>(d) - shift);
                if (std::abs(d) > threshold_) {
                    ++s.darkOver;
                }
            }
        }
        s.meanAbs = sumAbs / static_cast<double>(n);
        s.meanShift = shift;
        s.meanAbsNorm = sumNorm / static_cast<double>(n);
        if (s.darkPixels > 0) {
            s.darkMeanAbs = darkAbs / s.darkPixels;
            s.darkMeanAbsNorm = darkNorm / s.darkPixels;
        }
        return s;
    }

    uint32_t w_;
    uint32_t h_;
    float threshold_;
    float dark_;
    std::vector<float> prev_;
    std::vector<PairStats> pairs_;
    std::vector<std::vector<uint8_t>> frames_;
};

// Pixels (of `reference`) whose luma is below `darkLimit`.
inline auto darkMask(const std::vector<uint8_t>& reference, float darkLimit) -> Mask {
    Mask m(reference.size());
    for (size_t i = 0; i < reference.size(); ++i) {
        m[i] = (static_cast<float>(reference[i]) * (1.0F / 255.0F)) < darkLimit ? 1 : 0;
    }
    return m;
}

inline auto maskAnd(const Mask& a, const Mask& b) -> Mask {
    Mask m(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        m[i] = (a[i] != 0 && b[i] != 0) ? 1 : 0;
    }
    return m;
}

inline auto diffRegion(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const Mask* sel, float threshold)
    -> RegionStat {
    RegionStat r;
    double sum = 0.0;
    const float level = threshold * 255.0F;
    for (size_t i = 0; i < a.size(); ++i) {
        if (sel != nullptr && (*sel)[i] == 0) {
            continue;
        }
        const float d = std::abs(static_cast<float>(a[i]) - static_cast<float>(b[i]));
        sum += d;
        ++r.pixels;
        if (d > level) {
            ++r.over;
        }
    }
    r.meanAbs = r.pixels > 0 ? sum / (255.0 * r.pixels) : 0.0;
    return r;
}

inline auto errorDeltaRegion(const std::vector<uint8_t>& i1, const std::vector<uint8_t>& r1,
                             const std::vector<uint8_t>& i0, const std::vector<uint8_t>& r0, const Mask* sel,
                             float threshold) -> RegionStat {
    RegionStat r;
    double sum = 0.0;
    const float level = threshold * 255.0F;
    for (size_t i = 0; i < i1.size(); ++i) {
        if (sel != nullptr && (*sel)[i] == 0) {
            continue;
        }
        const float d = std::abs((static_cast<float>(i1[i]) - static_cast<float>(r1[i])) -
                                 (static_cast<float>(i0[i]) - static_cast<float>(r0[i])));
        sum += d;
        ++r.pixels;
        if (d > level) {
            ++r.over;
        }
    }
    r.meanAbs = r.pixels > 0 ? sum / (255.0 * r.pixels) : 0.0;
    return r;
}

struct PixelStat {
    uint32_t pixels = 0;
    double mean = 0.0;
    double p99 = 0.0;
    double max = 0.0;
    size_t maxIndex = 0;
    uint32_t over = 0;
    uint32_t big = 0;
};

inline auto errorDeltaPixels(const std::vector<uint8_t>& i1, const std::vector<uint8_t>& r1,
                             const std::vector<uint8_t>& i0, const std::vector<uint8_t>& r0, const Mask* sel,
                             float threshold, float bigThreshold, std::vector<float>* peak = nullptr) -> PixelStat {
    PixelStat r;
    std::array<uint32_t, 512> hist{};
    double sum = 0.0;
    int best = -1;
    for (size_t i = 0; i < i1.size(); ++i) {
        if (sel != nullptr && (*sel)[i] == 0) {
            continue;
        }
        const int d = std::abs((static_cast<int>(i1[i]) - static_cast<int>(r1[i])) -
                               (static_cast<int>(i0[i]) - static_cast<int>(r0[i])));
        ++hist[static_cast<size_t>(std::min(d, 511))];
        sum += d;
        ++r.pixels;
        if (d > best) {
            best = d;
            r.maxIndex = i;
        }
        if (peak != nullptr) {
            (*peak)[i] = std::max((*peak)[i], static_cast<float>(d) * (1.0F / 255.0F));
        }
    }
    if (r.pixels == 0) {
        return r;
    }
    const float level = threshold * 255.0F;
    const float bigLevel = bigThreshold * 255.0F;
    const uint32_t keep = std::max<uint32_t>(1, r.pixels / 100);  // the top 1% start where this many pixels are above
    uint32_t above = 0;
    bool p99Found = false;
    for (int v = 511; v >= 0; --v) {
        if (static_cast<float>(v) > level) {
            r.over += hist[static_cast<size_t>(v)];
        }
        if (static_cast<float>(v) > bigLevel) {
            r.big += hist[static_cast<size_t>(v)];
        }
        above += hist[static_cast<size_t>(v)];
        if (!p99Found && above >= keep) {
            r.p99 = static_cast<double>(v) / 255.0;
            p99Found = true;
        }
    }
    r.mean = sum / (255.0 * r.pixels);
    r.max = static_cast<double>(std::max(best, 0)) / 255.0;
    return r;
}

inline auto secondDiffRegion(const std::vector<uint8_t>& prev, const std::vector<uint8_t>& cur,
                             const std::vector<uint8_t>& next, const Mask* sel, float threshold) -> RegionStat {
    RegionStat r;
    double sum = 0.0;
    const float level = threshold * 255.0F;
    for (size_t i = 0; i < cur.size(); ++i) {
        if (sel != nullptr && (*sel)[i] == 0) {
            continue;
        }
        const float d =
            std::abs(static_cast<float>(next[i]) - (2.0F * static_cast<float>(cur[i])) + static_cast<float>(prev[i]));
        sum += d;
        ++r.pixels;
        if (d > level) {
            ++r.over;
        }
    }
    r.meanAbs = r.pixels > 0 ? sum / (255.0 * r.pixels) : 0.0;
    return r;
}

inline auto settledIndex(const std::vector<double>& errors, double epsilon) -> std::optional<size_t> {
    if (errors.empty() || !(errors.back() < epsilon)) {
        return std::nullopt;
    }
    size_t i = errors.size();
    while (i > 0 && errors[i - 1] < epsilon) {
        --i;
    }
    return i;
}

inline auto edgeMask(const std::vector<uint8_t>& normalRgba, const std::vector<uint8_t>& depthRgba, uint32_t w,
                     uint32_t h, int normalThreshold, int depthThreshold, int dilate) -> Mask {
    const auto idx = [w](uint32_t x, uint32_t y) { return (static_cast<size_t>(y) * w) + x; };
    Mask edge(static_cast<size_t>(w) * h, 0);
    const auto differs = [&](size_t a, size_t b) {
        const bool skyA = depthRgba[a * 4] == 0;
        const bool skyB = depthRgba[b * 4] == 0;
        if (skyA != skyB) {
            return true;
        }
        if (skyA) {
            return false;
        }
        const int dn = std::abs(normalRgba[a * 4] - normalRgba[b * 4]) +
                       std::abs(normalRgba[(a * 4) + 1] - normalRgba[(b * 4) + 1]) +
                       std::abs(normalRgba[(a * 4) + 2] - normalRgba[(b * 4) + 2]);
        return dn > normalThreshold || std::abs(depthRgba[a * 4] - depthRgba[b * 4]) > depthThreshold;
    };
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            if (x + 1 < w && differs(idx(x, y), idx(x + 1, y))) {
                edge[idx(x, y)] = edge[idx(x + 1, y)] = 1;
            }
            if (y + 1 < h && differs(idx(x, y), idx(x, y + 1))) {
                edge[idx(x, y)] = edge[idx(x, y + 1)] = 1;
            }
        }
    }
    if (dilate <= 0) {
        return edge;
    }
    // Separable box dilation.
    Mask tmp(edge.size(), 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t x0 = x > static_cast<uint32_t>(dilate) ? x - static_cast<uint32_t>(dilate) : 0;
            const uint32_t x1 = std::min(w - 1, x + static_cast<uint32_t>(dilate));
            uint8_t v = 0;
            for (uint32_t k = x0; k <= x1 && v == 0; ++k) {
                v = edge[idx(k, y)];
            }
            tmp[idx(x, y)] = v;
        }
    }
    Mask out(edge.size(), 0);
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t y0 = y > static_cast<uint32_t>(dilate) ? y - static_cast<uint32_t>(dilate) : 0;
        const uint32_t y1 = std::min(h - 1, y + static_cast<uint32_t>(dilate));
        for (uint32_t x = 0; x < w; ++x) {
            uint8_t v = 0;
            for (uint32_t k = y0; k <= y1 && v == 0; ++k) {
                v = tmp[idx(x, k)];
            }
            out[idx(x, y)] = v;
        }
    }
    return out;
}

inline constexpr float kFlickerFps = 60.0F;  // frames per simulated second (the headless time step)

inline auto poseAt(const CameraPose& base, const glm::vec3& drift, float spinDegPerSec, uint32_t frame, uint32_t warmup,
                   uint32_t move) -> CameraPose {
    const uint32_t moved = frame > warmup ? std::min(frame - warmup, move) : 0U;
    const float t = static_cast<float>(moved) / kFlickerFps;
    CameraPose p = base;
    p.position += drift * t;
    p.yaw += glm::radians(spinDegPerSec) * t;
    return p;
}

}  // namespace flicker
