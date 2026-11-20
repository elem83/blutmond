#include <cmath>
#include <cstdio>

#include "app.hpp"
#include "render/flicker_math.hpp"

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <stb_image_write.h>
#include <string>

namespace {

constexpr int kEdgeDilate = 3;
constexpr int kEdgeNormalThreshold = 40;
constexpr int kEdgeDepthThreshold = 5;
constexpr float kBigStep = 0.06F;  // a 'pop': a pixel whose lighting error changes by more than this (about 15 of 255
                                   // levels) between two frames
constexpr size_t kEdgeMotionFrames =
    10;  // the edge mask is that of the final pose: only the last motion pairs line up with it

void writePng(const std::filesystem::path& path, const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h) {
    if (stbi_write_png(path.string().c_str(), static_cast<int>(w), static_cast<int>(h), 4, rgba.data(),
                       static_cast<int>(w * 4)) == 0) {
        std::println(stderr, "flicker: failed to write {}", path.string());
    }
}

auto greyRgba(const std::vector<uint8_t>& luma8) -> std::vector<uint8_t> {
    std::vector<uint8_t> out(luma8.size() * 4, 255);
    for (size_t i = 0; i < luma8.size(); ++i) {
        out[i * 4] = out[(i * 4) + 1] = out[(i * 4) + 2] = luma8[i];
    }
    return out;
}

auto maskRgba(const flicker::Mask& mask) -> std::vector<uint8_t> {
    std::vector<uint8_t> out(mask.size(), 0);
    for (size_t i = 0; i < mask.size(); ++i) {
        out[i] = mask[i] != 0 ? 255 : 0;
    }
    return greyRgba(out);
}

// |a - b| in luma, multiplied by `gain`, as grey.
auto errorRgba(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, float gain) -> std::vector<uint8_t> {
    std::vector<uint8_t> out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = static_cast<uint8_t>(
            std::clamp(std::abs(static_cast<float>(a[i]) - static_cast<float>(b[i])) * gain, 0.0F, 255.0F));
    }
    return greyRgba(out);
}

struct Region {
    const char* name;
    const flicker::Mask* mask;  // nullptr = all pixels
};

}  // namespace

auto App::runFlicker() -> int {
    renderer_.setOverlayVisible(
        false);  // pure reference frames: the statistical screenshots must not contain the overlay
    const std::filesystem::path dir = settings_.flickerDir.empty() ? std::filesystem::path{"out/flicker"}
                                                                   : std::filesystem::path{settings_.flickerDir};
    if (!loadScene()) {
        return 1;
    }
    if (!scene_.collection()) {
        std::println(stderr, "flicker: needs a scene");
        return 1;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);

    const CameraPose base = view_.camera().pose();
    glm::vec3 drift{settings_.cameraDrift[0], settings_.cameraDrift[1], settings_.cameraDrift[2]};
    if (drift == glm::vec3{0.0F} && settings_.cameraSpinDegPerSec == 0.0F) {
        drift = 1.5F * glm::vec3{std::cos(base.yaw), 0.0F, std::sin(base.yaw)};  // walk forward on the horizontal plane
    }
    const uint32_t warmup = settings_.flickerWarmup;
    const uint32_t move = settings_.flickerMove;
    const uint32_t frozen = settings_.flickerFrozen;
    const VkExtent2D extent = device_.swapchain().extent();
    const uint32_t w = extent.width;
    const uint32_t h = extent.height;
    const float thr = settings_.flickerThreshold;
    flicker::Recorder rec{w, h, thr, settings_.flickerDark};
    std::vector<double> exposures;  // one per recorded frame (auto exposure only)
    std::vector<uint8_t> rgba;
    view_.setFrameDt(1.0F / flicker::kFlickerFps);

    std::println("flicker: window mode {}", settings_.flickerWindow);
    std::println(
        "flicker: {}x{}, {} warm up + {} moving + {} frozen frames, drift ({:.2f}, {:.2f}, {:.2f}) /s, spin {:.1f} "
        "deg/s, start ({:.2f}, {:.2f}, {:.2f}) yaw {:.1f} pitch {:.1f}",
        w, h, warmup, move, frozen, drift.x, drift.y, drift.z, settings_.cameraSpinDegPerSec, base.position.x,
        base.position.y, base.position.z, glm::degrees(base.yaw), glm::degrees(base.pitch));

    const bool windowStatic = settings_.flickerWindow == "static";
    const bool windowScroll = settings_.flickerWindow == "scroll";
    const auto setPose = [&](uint32_t frame) {
        const CameraPose p = flicker::poseAt(base, drift, settings_.cameraSpinDegPerSec, frame, warmup, move);
        view_.camera().setPose(windowScroll ? base : p);
        if (windowStatic) {
            view_.setPgiCenter(base.position);
        } else if (windowScroll) {
            view_.setPgiCenter(p.position);
        }
    };
    const uint32_t total = warmup + move + frozen + 1;
    for (uint32_t f = 0; f < total; ++f) {
        setPose(f);
        if (f == warmup && settings_.flickerFreeze && renderer_.pgi()) {
            renderer_.pgi()->setFrozen(true);
        }
        if (f == warmup && !settings_.flickerAutoExposure && !view_.frozenExposure()) {
            const AutoExposureState st = renderer_.readExposureState(framesRendered_);
            view_.setFrozenExposure(st.exposure * std::exp2(settings_.exposureCompEv));
            std::println("flicker: exposure frozen at {:.4f} (auto {:.4f} x compensation {:+.2f} EV)",
                         *view_.frozenExposure(), st.exposure, settings_.exposureCompEv);
        }
        if (!renderFrame()) {
            std::println(stderr, "flicker: headless swapchain went out of date");
            return 1;
        }
        if (f < warmup) {
            continue;
        }
        if (!readLdr(view_.ldr(), rgba)) {
            return 1;
        }
        rec.add(rgba);
        if (!view_.frozenExposure()) {
            exposures.push_back(static_cast<double>(renderer_.readExposureState(framesRendered_).exposure));
        }
        if (settings_.flickerSaveAll) {
            writePng(dir / std::format("frame_{:04}.png", f - warmup), rgba, w, h);
            if (settings_.flickerSaveGeom) {
                std::vector<uint8_t> geom;
                view_.debugView().view = DEBUG_VIEW_WORLD_NORMAL;
                if (!renderFrame() || !readLdr(view_.ldr(), geom)) {
                    return 1;
                }
                writePng(dir / std::format("nrm_{:04}.png", f - warmup), geom, w, h);
                view_.debugView().view = DEBUG_VIEW_DEPTH;
                if (!renderFrame() || !readLdr(view_.ldr(), geom)) {
                    return 1;
                }
                writePng(dir / std::format("dep_{:04}.png", f - warmup), geom, w, h);
                view_.debugView().view = DEBUG_VIEW_FINAL;
            }
        }
        if (f + 1 == total) {
            writePng(dir / "reference.png", rgba, w, h);
        }
    }

    std::vector<uint8_t> normalImg;
    std::vector<uint8_t> depthImg;
    view_.debugView().view = DEBUG_VIEW_WORLD_NORMAL;
    if (!renderFrame() || !readLdr(view_.ldr(), normalImg)) {
        return 1;
    }
    view_.debugView().view = DEBUG_VIEW_DEPTH;
    if (!renderFrame() || !readLdr(view_.ldr(), depthImg)) {
        return 1;
    }
    view_.debugView().view = DEBUG_VIEW_FINAL;

    std::vector<std::vector<uint8_t>> motionRef;
    std::vector<flicker::Mask> motionEdge;
    const uint32_t hold = settings_.flickerHold;
    if (hold > 0 && move > 0 && view_.frozenExposure()) {
        for (uint32_t t = 0; t <= move; ++t) {
            setPose(warmup + t);
            for (uint32_t i = 0; i < (t == 0 ? 4 * hold : hold); ++i) {
                if (!renderFrame()) {
                    return 1;
                }
            }
            if (!readLdr(view_.ldr(), rgba)) {
                return 1;
            }
            motionRef.push_back(flicker::luma8(rgba));
            view_.debugView().view = DEBUG_VIEW_WORLD_NORMAL;
            if (!renderFrame() || !readLdr(view_.ldr(), normalImg)) {
                return 1;
            }
            view_.debugView().view = DEBUG_VIEW_DEPTH;
            if (!renderFrame() || !readLdr(view_.ldr(), depthImg)) {
                return 1;
            }
            view_.debugView().view = DEBUG_VIEW_FINAL;
            motionEdge.push_back(
                flicker::edgeMask(normalImg, depthImg, w, h, kEdgeNormalThreshold, kEdgeDepthThreshold, kEdgeDilate));
            if (settings_.flickerSaveAll) {
                writePng(dir / std::format("ref_{:04}.png", t), rgba, w, h);
            }
        }
    }

    const size_t count = rec.frameCount();  // move + frozen + 1
    const size_t refIdx = count - 1;
    const std::vector<uint8_t>& ref = rec.frame(refIdx);
    const flicker::Mask dark = flicker::darkMask(ref, settings_.flickerDark);
    const flicker::Mask edge = motionEdge.empty() ? flicker::edgeMask(normalImg, depthImg, w, h, kEdgeNormalThreshold,
                                                                      kEdgeDepthThreshold, kEdgeDilate)
                                                  : motionEdge.back();
    const flicker::Mask darkEdge = flicker::maskAnd(dark, edge);
    const std::array<Region, 4> regions{{{.name = "all", .mask = nullptr},
                                         {.name = "dark", .mask = &dark},
                                         {.name = "edge", .mask = &edge},
                                         {.name = "dark+edge", .mask = &darkEdge}}};
    const auto fraction = [&](const flicker::Mask& m) {
        return 100.0 * static_cast<double>(std::count(m.begin(), m.end(), uint8_t{1})) / static_cast<double>(m.size());
    };
    std::println(
        "flicker: regions: dark (reference luma < {:.2f}) {:.1f}% of the pixels, edge (normal / depth discontinuity, "
        "dilated {} px) {:.1f}%, dark edge {:.1f}%",
        settings_.flickerDark, fraction(dark), kEdgeDilate, fraction(edge), fraction(darkEdge));
    writePng(dir / "edge_mask.png", maskRgba(edge), w, h);

    static constexpr std::array<size_t, 22> kSamples{0,  1,  2,  3,   4,   6,   8,   12,  16,  20,  30,
                                                     45, 60, 90, 120, 180, 240, 360, 480, 540, 580, 599};
    std::array<std::vector<double>, 4> errs;
    std::array<std::vector<uint32_t>, 4> errOver;
    std::array<std::vector<double>, 4> deltas;  // frame k vs k - 1 (entry 0: the last motion pair)
    for (size_t r = 0; r < regions.size(); ++r) {
        errs[r].assign(frozen + 1, 0.0);
        errOver[r].assign(frozen + 1, 0);
        deltas[r].assign(frozen + 1, 0.0);
        for (const size_t k : kSamples) {
            if (k >= frozen) {
                continue;
            }
            const auto e = flicker::diffRegion(rec.frame(move + k), ref, regions[r].mask, thr);
            errs[r][k] = e.meanAbs;
            errOver[r][k] = e.over;
            const bool havePrev = k > 0 || move > 0;
            deltas[r][k] =
                havePrev
                    ? flicker::diffRegion(rec.frame(move + k), rec.frame(move + k - 1), regions[r].mask, thr).meanAbs
                    : 0.0;
        }
    }
    std::println("");
    std::println(
        "frozen phase: error against the converged reference (frame {} after the stop), mean |dLuma| x1000 (1.0 = 0.26 "
        "levels of 255):",
        frozen);
    std::println("  k   | err all  dark  edge  d+e  | pix>{:.2f}: all  edge | frame-to-frame all  dark  edge  d+e",
                 thr);
    for (const size_t k : kSamples) {
        if (k >= frozen) {
            continue;
        }
        std::println(" {:4} | {:7.2f} {:5.2f} {:5.2f} {:5.2f} | {:9} {:6} | {:15.2f} {:5.2f} {:5.2f} {:5.2f}", k,
                     errs[0][k] * 1e3, errs[1][k] * 1e3, errs[2][k] * 1e3, errs[3][k] * 1e3, errOver[0][k],
                     errOver[2][k], deltas[0][k] * 1e3, deltas[1][k] * 1e3, deltas[2][k] * 1e3, deltas[3][k] * 1e3);
    }
    constexpr size_t kLag = 20;
    constexpr size_t kLagStride = 5;  // S is sampled every 5th k
    std::array<std::vector<double>, 4> drift20;
    std::array<double, 4> driftFloor{};
    std::array<std::optional<size_t>, 4> driftSettled{};
    for (size_t r = 0; r < regions.size(); ++r) {
        for (size_t k = 0; k + kLag <= frozen; k += kLagStride) {
            drift20[r].push_back(
                flicker::diffRegion(rec.frame(move + k), rec.frame(move + k + kLag), regions[r].mask, thr).meanAbs);
        }
        if (drift20[r].empty()) {
            drift20[r].push_back(
                0.0);  // fewer frozen frames than the lag: no drift statistics (but no out of range access either)
        }
        const size_t tail = std::max<size_t>(1, std::min<size_t>(100, drift20[r].size() / 3));
        double sum = 0.0;
        for (size_t i = drift20[r].size() - tail; i < drift20[r].size(); ++i) {
            sum += drift20[r][i];
        }
        driftFloor[r] = sum / static_cast<double>(tail);
        driftSettled[r] = flicker::settledIndex(drift20[r], std::max(1.5 * driftFloor[r], 5e-4));
        if (driftSettled[r]) {
            *driftSettled[r] *= kLagStride;
        }
    }
    std::println("drift after the stop S(k) = mean |frame(k+{}) - frame(k)| x1000 (late value = noise floor):", kLag);
    std::println("  k   | all   dark  edge  d+e");
    for (const size_t k :
         {size_t{0}, size_t{5}, size_t{10}, size_t{20}, size_t{40}, size_t{80}, size_t{160}, size_t{320}}) {
        if (k / kLagStride < drift20[0].size()) {
            const size_t i = k / kLagStride;
            std::println(" {:4} | {:5.2f} {:5.2f} {:5.2f} {:5.2f}", k, drift20[0][i] * 1e3, drift20[1][i] * 1e3,
                         drift20[2][i] * 1e3, drift20[3][i] * 1e3);
        }
    }
    std::println("  late | {:5.2f} {:5.2f} {:5.2f} {:5.2f}", driftFloor[0] * 1e3, driftFloor[1] * 1e3,
                 driftFloor[2] * 1e3, driftFloor[3] * 1e3);
    std::println("  settled from k = all {} dark {} edge {} dark+edge {}",
                 driftSettled[0] ? static_cast<long>(*driftSettled[0]) : -1L,
                 driftSettled[1] ? static_cast<long>(*driftSettled[1]) : -1L,
                 driftSettled[2] ? static_cast<long>(*driftSettled[2]) : -1L,
                 driftSettled[3] ? static_cast<long>(*driftSettled[3]) : -1L);
    const auto settleK = [&](size_t r) { return driftSettled[r] ? static_cast<long>(*driftSettled[r]) : -1L; };

    const size_t steadyFirst = count - 1 - std::min<size_t>(30, frozen - 1);
    std::array<flicker::RegionStat, 4> steady{};
    for (size_t r = 0; r < regions.size(); ++r) {
        double sum = 0.0;
        uint64_t over = 0;
        uint32_t pixels = 0;
        const size_t pairsN = count - 1 - steadyFirst;
        for (size_t p = steadyFirst; p + 1 < count; ++p) {
            const auto d = flicker::diffRegion(rec.frame(p), rec.frame(p + 1), regions[r].mask, thr);
            sum += d.meanAbs;
            over += d.over;
            pixels = d.pixels;
        }
        steady[r] = {.pixels = pixels,
                     .meanAbs = sum / static_cast<double>(pairsN),
                     .over = static_cast<uint32_t>(over / pairsN)};
    }
    std::println(
        "steady state (last {} frozen pairs): mean |d| x1000 all {:.3f} dark {:.3f} edge {:.3f} dark+edge {:.3f}; "
        "pixels over {:.2f} per frame: all {} edge {} dark {}",
        count - 1 - steadyFirst, steady[0].meanAbs * 1e3, steady[1].meanAbs * 1e3, steady[2].meanAbs * 1e3,
        steady[3].meanAbs * 1e3, thr, steady[0].over, steady[2].over, steady[1].over);

    {
        const size_t pairsN = count - 1 - steadyFirst;
        std::vector<float> peak(static_cast<size_t>(w) * h, 0.0F);
        std::vector<uint16_t> flips(static_cast<size_t>(w) * h, 0);
        for (size_t p = steadyFirst; p + 1 < count; ++p) {
            const auto& a = rec.frame(p);
            const auto& b = rec.frame(p + 1);
            for (size_t i = 0; i < peak.size(); ++i) {
                const float d = std::abs(static_cast<float>(a[i]) - static_cast<float>(b[i])) * (1.0F / 255.0F);
                peak[i] = std::max(peak[i], d);
                flips[i] = static_cast<uint16_t>(flips[i] + (d > thr ? 1 : 0));
            }
        }
        uint32_t overAll = 0;
        uint32_t overEdge = 0;
        uint32_t overFlicker =
            0;  // pixels above thr in at least a quarter of the pairs: a persistent flicker, not a single event
        for (size_t i = 0; i < peak.size(); ++i) {
            overAll += peak[i] > kBigStep ? 1U : 0U;
            overEdge += (peak[i] > kBigStep && edge[i] != 0) ? 1U : 0U;
            overFlicker += flips[i] * 4U >= pairsN ? 1U : 0U;
        }
        // worst pixels, at least 12 px apart
        std::vector<size_t> order(peak.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        const size_t top = std::min<size_t>(order.size(), 4000);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top), order.end(),
                          [&](size_t a, size_t b) { return peak[a] > peak[b]; });
        std::string worst;
        std::vector<std::pair<size_t, size_t>> taken;
        for (size_t k = 0; k < top && taken.size() < 6; ++k) {
            const size_t x = order[k] % w;
            const size_t y = order[k] / w;
            bool near = false;
            for (const auto& t : taken) {
                near = near || (std::abs(static_cast<long>(t.first) - static_cast<long>(x)) < 12 &&
                                std::abs(static_cast<long>(t.second) - static_cast<long>(y)) < 12);
            }
            if (!near) {
                taken.emplace_back(x, y);
                worst += std::format(" ({},{}):{:.3f}{}", x, y, peak[order[k]], edge[order[k]] != 0 ? "e" : "");
            }
        }
        std::println(
            "STEADY peak step over the last {} pairs: pixels > {:.2f}: all {} (edge set {}), pixels > {:.2f} in >= 1/4 "
            "of the pairs {}; worst (x,y):peak [e = edge]:{}",
            pairsN, kBigStep, overAll, overEdge, thr, overFlicker, worst);
        writePng(dir / "heat_steady_peak.png", flicker::heatRgba(peak, 0.15F), w, h);
    }

    struct MotionAcc {
        double d1 = 0.0;
        double d1Dark = 0.0;
        double d2 = 0.0;
        double d2Dark = 0.0;
        double over1 = 0.0;
        double over2 = 0.0;
        double over2Dark = 0.0;
        uint32_t n1 = 0;
        uint32_t n2 = 0;
    } m;
    struct EdgeAcc {
        double d1 = 0.0;
        double d2 = 0.0;
        double d1De = 0.0;
        double d2De = 0.0;
        double over2 = 0.0;
        uint32_t n = 0;
    } me;
    for (size_t p = 0; p < move; ++p) {
        const flicker::Mask darkNow = flicker::darkMask(rec.frame(p), settings_.flickerDark);
        const auto d1 = flicker::diffRegion(rec.frame(p), rec.frame(p + 1), nullptr, thr);
        const auto d1Dark = flicker::diffRegion(rec.frame(p), rec.frame(p + 1), &darkNow, thr);
        m.d1 += d1.meanAbs;
        m.d1Dark += d1Dark.meanAbs;
        m.over1 += d1.over;
        ++m.n1;
        if (p >= 1) {
            const auto d2 = flicker::secondDiffRegion(rec.frame(p - 1), rec.frame(p), rec.frame(p + 1), nullptr, thr);
            const auto d2Dark =
                flicker::secondDiffRegion(rec.frame(p - 1), rec.frame(p), rec.frame(p + 1), &darkNow, thr);
            m.d2 += d2.meanAbs;
            m.d2Dark += d2Dark.meanAbs;
            m.over2 += d2.over;
            m.over2Dark += d2Dark.over;
            ++m.n2;
            if (p + kEdgeMotionFrames >= move) {
                const auto e1 = flicker::diffRegion(rec.frame(p), rec.frame(p + 1), &edge, thr);
                const auto e2 = flicker::secondDiffRegion(rec.frame(p - 1), rec.frame(p), rec.frame(p + 1), &edge, thr);
                const auto e1d = flicker::diffRegion(rec.frame(p), rec.frame(p + 1), &darkEdge, thr);
                const auto e2d =
                    flicker::secondDiffRegion(rec.frame(p - 1), rec.frame(p), rec.frame(p + 1), &darkEdge, thr);
                me.d1 += e1.meanAbs;
                me.d2 += e2.meanAbs;
                me.d1De += e1d.meanAbs;
                me.d2De += e2d.meanAbs;
                me.over2 += e2.over;
                ++me.n;
            }
        }
    }
    const auto avg = [](double sum, uint32_t n) { return n > 0 ? sum / static_cast<double>(n) : 0.0; };
    std::println("");
    std::println("motion phase ({} pairs): mean |d| x1000 all {:.3f} dark {:.3f}; pixels |d|>{:.2f} per frame {:.0f}",
                 m.n1, avg(m.d1, m.n1) * 1e3, avg(m.d1Dark, m.n1) * 1e3, thr, avg(m.over1, m.n1));
    std::println(
        "motion phase second difference |d2| x1000 all {:.3f} dark {:.3f}; pixels |d2|>{:.2f} per frame: all {:.0f} "
        "dark {:.0f}",
        avg(m.d2, m.n2) * 1e3, avg(m.d2Dark, m.n2) * 1e3, thr, avg(m.over2, m.n2), avg(m.over2Dark, m.n2));
    std::println(
        "motion phase edge pixels (last {} pairs, mask of the final pose): |d| x1000 edge {:.3f} dark+edge {:.3f}; "
        "|d2| x1000 edge {:.3f} dark+edge {:.3f}; |d2|>{:.2f} per frame {:.0f}",
        me.n, avg(me.d1, me.n) * 1e3, avg(me.d1De, me.n) * 1e3, avg(me.d2, me.n) * 1e3, avg(me.d2De, me.n) * 1e3, thr,
        avg(me.over2, me.n));

    struct EfAcc {
        std::array<double, 4> e{};      // mean |E_t| per region
        std::array<double, 4> f{};      // mean |E_t - E_(t-1)| per region
        std::array<double, 3> fOver{};  // pixels with F above the threshold per frame: all, dark, edge
        double fMax = 0.0;              // worst frame (all pixels)
        size_t fMaxAt = 0;
        uint32_t n = 0;
    } ef;
    struct PopAcc {
        double maxAll = 0.0;  // worst pixel over all pairs
        size_t maxAt = 0;     // its pair
        size_t maxPixel = 0;  // its pixel index
        double p99Max = 0.0;  // worst per frame p99
        double p99Sum = 0.0;
        double bigSum = 0.0;     // pixels above kBigStep, summed over the pairs
        uint32_t bigFrames = 0;  // pairs with at least one such pixel
        uint32_t n = 0;
    };
    std::array<PopAcc, 4> popF{};
    std::array<PopAcc, 4> popRaw{};
    std::vector<float> peakHeat;  // per pixel worst F over the motion
    PopAcc popInterior{};
    struct PopEvent {
        size_t t;
        uint32_t big;
        double max;
    };
    std::vector<PopEvent> popEvents;  // pairs with interior pixels above kBigStep
    std::vector<float> peakInterior;
    std::vector<uint8_t> zeroImg;
    std::vector<float> flickerHeat;
    std::vector<std::array<double, 8>> efSeries;  // per t: E all dark edge d+e, F all dark edge d+e (CSV)
    if (!motionRef.empty()) {
        flickerHeat.assign(static_cast<size_t>(w) * h, 0.0F);
        peakHeat.assign(static_cast<size_t>(w) * h, 0.0F);
        peakInterior.assign(static_cast<size_t>(w) * h, 0.0F);
        zeroImg.assign(static_cast<size_t>(w) * h, 0);
        efSeries.assign(move + 1, std::array<double, 8>{});
        for (size_t t = 0; t <= move; ++t) {
            const flicker::Mask darkT = flicker::darkMask(motionRef[t], settings_.flickerDark);
            const flicker::Mask darkEdgeT = flicker::maskAnd(darkT, motionEdge[t]);
            const std::array<const flicker::Mask*, 4> sel{nullptr, &darkT, &motionEdge[t], &darkEdgeT};
            for (size_t r = 0; r < 4; ++r) {
                efSeries[t][r] = flicker::diffRegion(rec.frame(t), motionRef[t], sel[r], thr).meanAbs;
            }
            if (t == 0) {
                continue;
            }
            for (size_t r = 0; r < 4; ++r) {
                const auto f = flicker::errorDeltaRegion(rec.frame(t), motionRef[t], rec.frame(t - 1), motionRef[t - 1],
                                                         sel[r], thr);
                efSeries[t][4 + r] = f.meanAbs;
                if (r == 0 || r == 1 || r == 2) {
                    ef.fOver[r] += f.over;
                }
            }
            for (size_t r = 0; r < 4; ++r) {
                const auto addPop = [&](PopAcc& a, const flicker::PixelStat& st) {
                    if (st.pixels == 0) {
                        return;
                    }
                    if (st.max > a.maxAll) {
                        a.maxAll = st.max;
                        a.maxAt = t;
                        a.maxPixel = st.maxIndex;
                    }
                    a.p99Max = std::max(a.p99Max, st.p99);
                    a.p99Sum += st.p99;
                    a.bigSum += st.big;
                    a.bigFrames += st.big > 0 ? 1U : 0U;
                    ++a.n;
                };
                addPop(popF[r],
                       flicker::errorDeltaPixels(rec.frame(t), motionRef[t], rec.frame(t - 1), motionRef[t - 1], sel[r],
                                                 thr, kBigStep, r == 0 ? &peakHeat : nullptr));
                addPop(popRaw[r], flicker::errorDeltaPixels(rec.frame(t), zeroImg, rec.frame(t - 1), zeroImg, sel[r],
                                                            thr, kBigStep));
            }
            {
                flicker::Mask interior(motionEdge[t].size());
                for (size_t i = 0; i < interior.size(); ++i) {
                    interior[i] = (motionEdge[t][i] == 0 && motionEdge[t - 1][i] == 0) ? 1 : 0;
                }
                const auto st = flicker::errorDeltaPixels(rec.frame(t), zeroImg, rec.frame(t - 1), zeroImg, &interior,
                                                          thr, kBigStep, &peakInterior);
                if (st.max > popInterior.maxAll) {
                    popInterior.maxAll = st.max;
                    popInterior.maxAt = t;
                    popInterior.maxPixel = st.maxIndex;
                }
                popInterior.p99Max = std::max(popInterior.p99Max, st.p99);
                popInterior.p99Sum += st.p99;
                popInterior.bigSum += st.big;
                popInterior.bigFrames += st.big > 0 ? 1U : 0U;
                ++popInterior.n;
                if (st.big >= 4) {
                    popEvents.push_back({.t = t, .big = st.big, .max = st.max});
                }
            }
            for (size_t i = 0; i < flickerHeat.size(); ++i) {
                flickerHeat[i] +=
                    std::abs((static_cast<float>(rec.frame(t)[i]) - static_cast<float>(motionRef[t][i])) -
                             (static_cast<float>(rec.frame(t - 1)[i]) - static_cast<float>(motionRef[t - 1][i]))) *
                    (1.0F / 255.0F);
            }
            for (size_t r = 0; r < 4; ++r) {
                ef.e[r] += efSeries[t][r];
                ef.f[r] += efSeries[t][4 + r];
            }
            if (efSeries[t][4] > ef.fMax) {
                ef.fMax = efSeries[t][4];
                ef.fMaxAt = t;
            }
            ++ef.n;
        }
        const double inv = 1.0 / static_cast<double>(std::max(ef.n, 1U));
        for (size_t r = 0; r < 4; ++r) {
            ef.e[r] *= inv;
            ef.f[r] *= inv;
        }
        for (double& o : ef.fOver) {
            o *= inv;
        }
        for (float& v : flickerHeat) {
            v *= static_cast<float>(inv);
        }
        std::println("");
        std::println(
            "LIGHTING (motion vs slow motion reference, {} poses, hold {} frames): error E = |frame - reference of the "
            "same pose| x1000: all {:.3f} dark {:.3f} edge {:.3f} dark+edge {:.3f}",
            ef.n, hold, ef.e[0] * 1e3, ef.e[1] * 1e3, ef.e[2] * 1e3, ef.e[3] * 1e3);
        std::println(
            "LIGHTING flicker F = |E_t - E_(t-1)| x1000: all {:.3f} dark {:.3f} edge {:.3f} dark+edge {:.3f}; worst "
            "frame {} ({:.3f}); pixels F>{:.2f} per frame: all {:.0f} dark {:.0f} edge {:.0f}",
            ef.f[0] * 1e3, ef.f[1] * 1e3, ef.f[2] * 1e3, ef.f[3] * 1e3, ef.fMaxAt, ef.fMax * 1e3, thr, ef.fOver[0],
            ef.fOver[1], ef.fOver[2]);
        {
            const auto& a = popInterior;
            std::println(
                "POPS interior : raw |dI| worst pixel {:.3f} (pose {} at {},{}), worst p99 {:.3f} (mean p99 {:.3f}), "
                "pixels >{:.2f}: {:.1f} per pair, {} of {} pairs",
                a.maxAll, a.maxAt, a.maxPixel % w, a.maxPixel / w, a.p99Max, a.n > 0 ? a.p99Sum / a.n : 0.0, kBigStep,
                a.n > 0 ? a.bigSum / a.n : 0.0, a.bigFrames, a.n);
        }
        std::sort(popEvents.begin(), popEvents.end(),
                  [](const PopEvent& a, const PopEvent& b) { return a.big > b.big; });
        for (size_t i = 0; i < popEvents.size(); ++i) {
            const PopEvent& e = popEvents[i];
            if (i < 12) {
                std::println("POP-EVENT interior pair {} -> {}: {} pixels above {:.2f}, worst {:.3f}", e.t - 1, e.t,
                             e.big, kBigStep, e.max);
            }
            if (i < 3) {  // the pair itself: both frames and the difference, for looking at
                writePng(dir / std::format("pop{}_prev.png", i), greyRgba(rec.frame(e.t - 1)), w, h);
                writePng(dir / std::format("pop{}_cur.png", i), greyRgba(rec.frame(e.t)), w, h);
                std::vector<float> diff(rec.frame(e.t).size());
                for (size_t k = 0; k < diff.size(); ++k) {
                    diff[k] =
                        std::abs(static_cast<float>(rec.frame(e.t)[k]) - static_cast<float>(rec.frame(e.t - 1)[k])) *
                        (1.0F / 255.0F);
                }
                writePng(dir / std::format("pop{}_diff.png", i), flicker::heatRgba(diff, 0.15F), w, h);
            }
        }
        static constexpr std::array<const char*, 4> kRegionNames{"all", "dark", "edge", "dark+edge"};
        for (size_t r = 0; r < 4; ++r) {
            const auto& a = popF[r];
            const auto& b = popRaw[r];
            const auto pix = [&](size_t i) { return std::pair<size_t, size_t>{i % w, i / w}; };
            const auto [fx, fy] = pix(a.maxPixel);
            const auto [rx, ry] = pix(b.maxPixel);
            std::println(
                "POPS {:9}: F worst pixel {:.3f} (pose {} at {},{}), worst p99 {:.3f} (mean p99 {:.3f}), pixels "
                "F>{:.2f}: {:.1f} per pair, {} of {} pairs | raw |dI| worst {:.3f} (pose {} at {},{}), worst p99 "
                "{:.3f}, pixels >{:.2f}: {:.1f} per pair",
                kRegionNames[r], a.maxAll, a.maxAt, fx, fy, a.p99Max, a.n > 0 ? a.p99Sum / a.n : 0.0, kBigStep,
                a.n > 0 ? a.bigSum / a.n : 0.0, a.bigFrames, a.n, b.maxAll, b.maxAt, rx, ry, b.p99Max, kBigStep,
                b.n > 0 ? b.bigSum / b.n : 0.0);
        }
    }

    double expMin = 0.0;
    double expMax = 0.0;
    double expMaxStep = 0.0;
    if (!exposures.empty()) {
        const auto [lo, hi] = std::minmax_element(
            exposures.begin() + static_cast<std::ptrdiff_t>(std::min<size_t>(move, exposures.size() - 1)),
            exposures.end());
        expMin = *lo;
        expMax = *hi;
        for (size_t i = 1; i < exposures.size(); ++i) {
            expMaxStep = std::max(expMaxStep,
                                  std::abs(std::log(std::max(exposures[i], 1e-9) / std::max(exposures[i - 1], 1e-9))));
        }
        std::println(
            "exposure (auto): frozen phase {:.4f} .. {:.4f} (x{:.4f}), largest frame to frame change over the run "
            "{:.3f}%",
            expMin, expMax, expMax / std::max(expMin, 1e-9), expMaxStep * 100.0);
    } else {
        std::println("exposure: fixed at {:.4f}", view_.frozenExposure() ? *view_.frozenExposure() : 0.0F);
    }

    writePng(dir / "heat_motion.png", rec.heatmapRgba(0.05F, 0, move), w, h);
    writePng(dir / "heat_settle30.png", rec.heatmapRgba(0.02F, move, 30), w, h);
    writePng(dir / "heat_steady30.png", rec.heatmapRgba(0.02F, steadyFirst, 30), w, h);
    if (!flickerHeat.empty()) {
        writePng(dir / "heat_flicker.png", flicker::heatRgba(flickerHeat, 0.01F), w, h);
        writePng(dir / "heat_peak.png", flicker::heatRgba(peakHeat, 0.15F), w, h);
        writePng(dir / "heat_peak_interior.png", flicker::heatRgba(peakInterior, 0.15F), w, h);
    }
    for (const size_t k : {size_t{0}, size_t{32}}) {
        if (k < frozen) {
            writePng(dir / std::format("error_k{}.png", k), errorRgba(rec.frame(move + k), ref, 10.0F), w, h);
        }
    }
    {
        std::ofstream csv(dir / "frames.csv");
        csv << "recorded_frame,phase,delta_all,delta_dark,delta2_all,E_all,E_dark,E_edge,E_darkedge,F_all,F_dark,F_"
               "edge,F_darkedge,exposure\n";
        for (size_t i = 0; i < count; ++i) {
            const double d1 = i > 0 ? flicker::diffRegion(rec.frame(i - 1), rec.frame(i), nullptr, thr).meanAbs : 0.0;
            const double d2 =
                i > 0 && i + 1 < count
                    ? flicker::secondDiffRegion(rec.frame(i - 1), rec.frame(i), rec.frame(i + 1), nullptr, thr).meanAbs
                    : 0.0;
            const double dd = i > 0 ? flicker::diffRegion(rec.frame(i - 1), rec.frame(i), &dark, thr).meanAbs : 0.0;
            csv << i << ',' << (i > move ? "frozen" : (i > 0 ? "move" : "static")) << ',' << d1 << ',' << dd << ','
                << d2;
            for (size_t c = 0; c < 8; ++c) {
                csv << ',' << (i < efSeries.size() ? efSeries[i][c] : 0.0);
            }
            csv << ','
                << (i < exposures.size() ? exposures[i] : (view_.frozenExposure() ? *view_.frozenExposure() : 0.0))
                << '\n';
        }
    }
    std::println(
        "flicker: wrote {} (reference.png edge_mask.png heat_motion.png heat_flicker.png heat_settle30.png "
        "heat_steady30.png error_k*.png frames.csv)",
        dir.string());

    std::println(
        "FLICKER-SUMMARY motion_d1={:.5f} motion_d2={:.5f} E_all={:.5f} E_dark={:.5f} E_edge={:.5f} F_all={:.5f} "
        "F_dark={:.5f} F_edge={:.5f} F_darkedge={:.5f} Fover_all={:.0f} Fover_dark={:.0f} "
        "Fover_edge={:.0f} Fmax={:.5f} drift_late_all={:.6f} drift_late_dark={:.6f} drift_late_edge={:.6f} "
        "settle_all={} settle_dark={} settle_edge={} settle_darkedge={} drift0_all={:.5f} drift0_dark={:.5f} "
        "drift0_edge={:.5f} steady_all={:.6f} steady_dark={:.6f} steady_edge={:.6f} steady_over={} exp_range={:.4f} "
        "popF_max_all={:.4f} popF_max_dark={:.4f} popF_max_edge={:.4f} popF_p99_all={:.4f} popF_p99_edge={:.4f} "
        "popF_big_all={:.2f} popF_big_edge={:.2f} popF_frames_all={} "
        "popInt_max={:.4f} popInt_p99={:.4f} popInt_big={:.2f} popInt_frames={} popRaw_max_edge={:.4f} "
        "popRaw_p99_edge={:.4f} popRaw_big_edge={:.2f}",
        avg(m.d1, m.n1), avg(m.d2, m.n2), ef.e[0], ef.e[1], ef.e[2], ef.f[0], ef.f[1], ef.f[2], ef.f[3], ef.fOver[0],
        ef.fOver[1], ef.fOver[2], ef.fMax, driftFloor[0], driftFloor[1], driftFloor[2], settleK(0), settleK(1),
        settleK(2), settleK(3), drift20[0][0], drift20[1][0], drift20[2][0], steady[0].meanAbs, steady[1].meanAbs,
        steady[2].meanAbs, steady[0].over, exposures.empty() ? 1.0 : expMax / std::max(expMin, 1e-9), popF[0].maxAll,
        popF[1].maxAll, popF[2].maxAll, popF[0].p99Max, popF[2].p99Max,
        popF[0].n > 0 ? popF[0].bigSum / popF[0].n : 0.0, popF[2].n > 0 ? popF[2].bigSum / popF[2].n : 0.0,
        popF[0].bigFrames, popInterior.maxAll, popInterior.p99Max,
        popInterior.n > 0 ? popInterior.bigSum / popInterior.n : 0.0, popInterior.bigFrames, popRaw[2].maxAll,
        popRaw[2].p99Max, popRaw[2].n > 0 ? popRaw[2].bigSum / popRaw[2].n : 0.0);
    return 0;
}
