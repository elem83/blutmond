#pragma once
#include <charconv>
#include <cmath>
#include <cstdint>

#include "shared/pgi.inl"

#include <algorithm>
#include <array>
#include <glm/glm.hpp>
#include <optional>
#include <string>
#include <string_view>

namespace pgi {

struct Settings {
    glm::ivec3 grid{16, 12, 16};  // probes per cascade and axis (gx, gy, gz); gy 12 (was 8): the vertical range of the
    uint32_t cascades = 2;  // camera following cascades, spacing doubles per cascade (cascades); with `world` the scene
                            // cascade comes on top (total 3 on Intel Sponza)
    bool world = true;  // world = 0 / 1: a static cascade over the scene bounds as the coarsest one (planCascades): the
    float spacing0 = 1.5F;
    uint32_t traceRes = 12;  // rays per probe = traceRes^2, <= 12 (rays = traceRes); 12 x 12 = 144 like Timberdoodle: 8
                             // (64) was 37% noisier frame to frame, 1.13 ms vs 0.75 ms at 1080p
    float updateFraction = 0.125F;  // fraction of the probes updated per frame once warm (fraction)
    float hysteresis = 0.95F;       // irradiance blend factor of the previous value (hyst)
    float visHysteresis = 0.9F;     // visibility blend factor (vhyst)
    float normalBias = 0.2F;        // sample offset along the geometric normal, fraction of the cascade spacing (nbias)
    float viewBias = 0.1F;          // sample offset towards the viewer, fraction of the cascade spacing (vbias)
    uint32_t warmUpdates = 8;       // a fresh probe updates every frame for this many updates (warm)
    bool multiBounce = true;        // ray hits are lit with the probes' own irradiance (bounce = 0 / 1)
    float maxRadiance = 50.0F;      // per ray radiance clamp (maxrad)
    float ambientFill = 0.06F;
    // Probe relocation + hysteretic classification (DDGI, Majercik et al. 2019 / 2021; see RayStats / relocate below).
    bool relocate = true;    // reloc = 0 / 1: off = the legacy rule (the back face fraction of every single update
                             // decides, no offsets)
    float relocMax = 0.45F;  // rmax: offset limit per axis, fraction of the cascade spacing
    float relocMinFront =
        0.1F;                // rfront: probes are pushed away from front faces closer than this fraction of the spacing
    float offAbove = 0.25F;  // offabove: ON -> OFF when the smoothed bad fraction is above this
    float onBelow = 0.15F;   // onbelow: OFF -> ON when it is below this (the gap is the hysteresis)
};

inline constexpr uint32_t kMaxCascades = 6;
inline constexpr uint32_t kMaxTraceRes = 12;
inline constexpr uint32_t kMaxProbeSlots =
    131072;  // one workgroup per slot, dispatched along x (RADV allows 2^32 - 1 groups; the atlas stays below 16384
             // texels per side: 128 tiles per row)

// Checks the ranges the shaders rely on; returns a message or nullopt.
inline auto validate(const Settings& s) -> std::optional<std::string> {
    if (s.cascades < 1 || s.cascades > kMaxCascades) {
        return "pgi: cascades must be in [1, " + std::to_string(kMaxCascades) + "]";
    }
    if (s.traceRes < 4 || s.traceRes > kMaxTraceRes) {
        return "pgi: rays (trace resolution) must be in [4, " + std::to_string(kMaxTraceRes) + "]";
    }
    for (int i = 0; i < 3; ++i) {
        if (s.grid[i] < 4 || s.grid[i] > 64 || (s.grid[i] % 2) != 0) {
            return "pgi: grid dimensions must be even and in [4, 64]";
        }
    }
    if (static_cast<uint64_t>(s.grid.x) * static_cast<uint64_t>(s.grid.y) * static_cast<uint64_t>(s.grid.z) *
            (s.cascades + (s.world ? 1U : 0U)) >
        kMaxProbeSlots) {
        return "pgi: more than " + std::to_string(kMaxProbeSlots) + " probes (grid x cascades)";
    }
    if (!(s.spacing0 > 0.01F) || !(s.updateFraction > 0.0F) || s.updateFraction > 1.0F ||
        !(s.hysteresis >= 0.0F && s.hysteresis < 1.0F) || !(s.visHysteresis >= 0.0F && s.visHysteresis < 1.0F)) {
        return "pgi: spacing must be > 0.01, fraction in (0, 1], hysteresis values in [0, 1)";
    }
    if (!(s.relocMax >= 0.0F && s.relocMax <= 0.5F) || !(s.relocMinFront >= 0.0F && s.relocMinFront <= 0.45F) ||
        !(s.onBelow >= 0.0F && s.onBelow <= s.offAbove && s.offAbove <= 1.0F)) {
        return "pgi: rmax must be in [0, 0.5], rfront in [0, 0.45], 0 <= onbelow <= offabove <= 1";
    }
    return std::nullopt;
}

inline auto parseTune(std::string_view text, Settings& s) -> std::optional<std::string> {
    Settings out = s;
    while (!text.empty()) {
        const size_t comma = text.find(',');
        const std::string_view item = text.substr(0, comma);
        text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
        if (item.empty()) {
            continue;
        }
        const size_t eq = item.find('=');
        if (eq == std::string_view::npos) {
            return "pgi: expected key=value, got '" + std::string(item) + "'";
        }
        const std::string_view key = item.substr(0, eq);
        const std::string_view val = item.substr(eq + 1);
        float f = 0.0F;
        const auto res = std::from_chars(val.data(), val.data() + val.size(), f);
        if (res.ec != std::errc{} || res.ptr != val.data() + val.size()) {
            return "pgi: bad number '" + std::string(val) + "' for '" + std::string(key) + "'";
        }
        const auto u = static_cast<uint32_t>(std::max(0.0F, f));
        if (key == "gx") {
            out.grid.x = static_cast<int>(f);
        } else if (key == "gy") {
            out.grid.y = static_cast<int>(f);
        } else if (key == "gz") {
            out.grid.z = static_cast<int>(f);
        } else if (key == "cascades") {
            out.cascades = u;
        } else if (key == "world") {
            out.world = f != 0.0F;
        } else if (key == "spacing") {
            out.spacing0 = f;
        } else if (key == "rays") {
            out.traceRes = u;
        } else if (key == "fraction") {
            out.updateFraction = f;
        } else if (key == "hyst") {
            out.hysteresis = f;
        } else if (key == "vhyst") {
            out.visHysteresis = f;
        } else if (key == "nbias") {
            out.normalBias = f;
        } else if (key == "vbias") {
            out.viewBias = f;
        } else if (key == "warm") {
            out.warmUpdates = u;
        } else if (key == "bounce") {
            out.multiBounce = f != 0.0F;
        } else if (key == "maxrad") {
            out.maxRadiance = f;
        } else if (key == "fill") {
            out.ambientFill = f;
        } else if (key == "reloc") {
            out.relocate = f != 0.0F;
        } else if (key == "rmax") {
            out.relocMax = f;
        } else if (key == "rfront") {
            out.relocMinFront = f;
        } else if (key == "offabove") {
            out.offAbove = f;
        } else if (key == "onbelow") {
            out.onBelow = f;
        } else {
            return "pgi: unknown key '" + std::string(key) +
                   "' (gx gy gz cascades world spacing rays fraction hyst vhyst nbias vbias warm bounce maxrad fill "
                   "reloc rmax rfront offabove onbelow)";
        }
    }
    if (auto err = validate(out)) {
        return err;
    }
    s = out;
    return std::nullopt;
}

struct Grid {
    glm::ivec3 dim{16, 8, 16};
    uint32_t cascades = 4;
    float spacing0 = 1.0F;
};

// A probe cell: `lattice` is the absolute lattice coordinate of the cell's minimum corner probe.
struct ProbeCoord {
    uint32_t cascade = 0;
    glm::ivec3 lattice{0};
};

inline auto signNotZero(const glm::vec2& v) -> glm::vec2 {
    return {v.x >= 0.0F ? 1.0F : -1.0F, v.y >= 0.0F ? 1.0F : -1.0F};
}

inline auto octEncode(const glm::vec3& n) -> glm::vec2 {
    const glm::vec3 a = n / (std::abs(n.x) + std::abs(n.y) + std::abs(n.z));
    glm::vec2 p{a.x, a.y};
    if (a.z < 0.0F) {
        p = (glm::vec2{1.0F} - glm::abs(glm::vec2{p.y, p.x})) * signNotZero(p);
    }
    return (p * 0.5F) + glm::vec2{0.5F};
}

inline auto octDecode(const glm::vec2& uv) -> glm::vec3 {
    const glm::vec2 f = (uv * 2.0F) - glm::vec2{1.0F};
    glm::vec3 n{f.x, f.y, 1.0F - std::abs(f.x) - std::abs(f.y)};
    if (n.z < 0.0F) {
        const glm::vec2 xy = (glm::vec2{1.0F} - glm::abs(glm::vec2{n.y, n.x})) * signNotZero(glm::vec2{n.x, n.y});
        n.x = xy.x;
        n.y = xy.y;
    }
    return glm::normalize(n);
}

inline auto cascadeSpacing(const Grid& g, uint32_t cascade) -> float {
    return g.spacing0 * std::exp2(static_cast<float>(cascade));
}

// Lattice coordinate of the window's minimum corner: the window is centred on the camera. The camera's lattice cell
// sits at index dim / 2 - 1 (dim / 2 - 1 cells behind it, dim / 2 ahead; the same layout as Timberdoodle's
// window_base_position), so the camera is within half a cell of the window centre.
inline auto windowBase(const glm::vec3& camera, float spacing, const glm::ivec3& dim) -> glm::ivec3 {
    return glm::ivec3(glm::floor((camera / spacing) - PGI_LATTICE_OFFSET)) - (dim / 2) + 1;
}

inline constexpr float kCascadeBlend =
    PGI_CASCADE_BLEND;  // fraction of an octave of distance the blend to the next cascade takes

// Half extent per axis (world units) a cascade can be sampled out to.
inline auto cascadeSafeRange(const Grid& g, uint32_t cascade) -> glm::vec3 {
    return cascadeSpacing(g, cascade) * (glm::vec3(g.dim / 2) - 2.0F);
}

inline auto smoothstep01(float e0, float e1, float x) -> float {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0F, 1.0F);
    return t * t * (3.0F - (2.0F * t));
}

inline auto selectCascade(const glm::vec3& viewRel, const Grid& g, float blend = kCascadeBlend) -> float {
    const float n =
        glm::length(viewRel / cascadeSafeRange(g, 0));  // distance in units of the cascade 0 safe range (an ellipsoid)
    const float c = std::max(0.0F, std::log2(std::max(n, 1e-6F)) + 1.0F);
    const float fl = std::floor(c);
    return fl + smoothstep01(1.0F - blend, 1.0F, c - fl);
}

struct CascadeWeights {
    uint32_t lower = 0;
    float low = 1.0F;
    float high = 0.0F;
    float ambient = 0.0F;
};

inline auto cascadeWeights(float selected, uint32_t count) -> CascadeWeights {
    CascadeWeights w;
    w.lower = static_cast<uint32_t>(std::floor(selected));
    w.high = selected - static_cast<float>(w.lower);
    w.low = 1.0F - w.high;
    if (w.lower + 1 >= count) {
        w.ambient += w.high;
        w.high = 0.0F;
    }
    if (w.lower >= count) {
        w.ambient += w.low;
        w.low = 0.0F;
    }
    return w;
}

inline auto capSelection(float selected, uint32_t count, bool world) -> float {
    return world && count > 0 ? std::min(selected, static_cast<float>(count - 1)) : selected;
}

struct SceneBounds {
    glm::vec3 min{0.0F};
    glm::vec3 max{0.0F};
};

struct CascadePlan {
    uint32_t followCount = 0;  // camera following cascades (0 .. followCount - 1)
    bool world = false;        // cascade `followCount` is the static scene cascade
    float worldSpacing = 0.0F;
    glm::ivec3 worldBase{0};  // lattice coordinate of the world window's minimum corner (fixed)
    auto total() const -> uint32_t {
        return followCount + (world ? 1U : 0U);
    }
};

inline constexpr float kWorldGuard = 1.0F;

inline auto followCoversScene(const Settings& s, const SceneBounds& b) -> bool {
    const Grid g{.dim = s.grid, .cascades = s.cascades, .spacing0 = s.spacing0};
    return glm::length((b.max - b.min) / cascadeSafeRange(g, s.cascades - 1)) <= 1.0F;
}

inline auto planCascades(const Settings& s, const std::optional<SceneBounds>& bounds) -> CascadePlan {
    CascadePlan plan;
    plan.followCount = s.cascades;
    if (!s.world || !bounds || s.cascades >= kMaxCascades) {
        return plan;
    }
    const glm::vec3 ext = bounds->max - bounds->min;
    if (!(ext.x > 0.0F) || !(ext.y > 0.0F) || !(ext.z > 0.0F) || followCoversScene(s, *bounds)) {
        return plan;
    }
    const Grid g{.dim = s.grid, .cascades = s.cascades, .spacing0 = s.spacing0};
    float spacing = cascadeSpacing(g, s.cascades - 1);
    for (int i = 0; i < 3; ++i) {
        spacing = std::max(spacing, ext[i] / (static_cast<float>(s.grid[i]) - 2.0F - (2.0F * kWorldGuard)));
    }
    plan.world = true;
    plan.worldSpacing = spacing;
    plan.worldBase =
        glm::ivec3(glm::floor((bounds->min / spacing) - PGI_LATTICE_OFFSET)) - static_cast<int>(kWorldGuard);
    return plan;
}

inline auto probeCoordForWorldPos(const glm::vec3& p, const glm::vec3& camera, const Grid& g)
    -> std::optional<ProbeCoord> {
    for (uint32_t c = 0; c < g.cascades; ++c) {
        const float s = cascadeSpacing(g, c);
        const glm::ivec3 base = windowBase(camera, s, g.dim);
        const glm::ivec3 lattice = glm::ivec3(glm::floor((p / s) - PGI_LATTICE_OFFSET));
        const glm::ivec3 cell = lattice - base;
        if (glm::all(glm::greaterThanEqual(cell, glm::ivec3(0))) && glm::all(glm::lessThan(cell, g.dim - 1))) {
            return ProbeCoord{.cascade = c, .lattice = lattice};
        }
    }
    return std::nullopt;
}

inline auto probeWorldPos(const Grid& g, const ProbeCoord& c) -> glm::vec3 {
    return (glm::vec3(c.lattice) + PGI_LATTICE_OFFSET) * cascadeSpacing(g, c.cascade);
}

inline auto posMod(int a, int n) -> int {
    const int r = a % n;
    return r < 0 ? r + n : r;
}

// Storage index of a lattice coordinate (toroidal addressing).
inline auto stableIndex(const glm::ivec3& lattice, const glm::ivec3& dim) -> glm::ivec3 {
    return {posMod(lattice.x, dim.x), posMod(lattice.y, dim.y), posMod(lattice.z, dim.z)};
}

// The lattice coordinate the storage slot `stable` represents while the window starts at `base`.
inline auto expectedLattice(const glm::ivec3& stable, const glm::ivec3& base, const glm::ivec3& dim) -> glm::ivec3 {
    return {base.x + posMod(stable.x - base.x, dim.x), base.y + posMod(stable.y - base.y, dim.y),
            base.z + posMod(stable.z - base.z, dim.z)};
}

// PCG hash (Jarzynski / Olano 2020); the same in pgi.slang.
inline auto pcgHash(uint32_t v) -> uint32_t {
    const uint32_t state = (v * 747796405U) + 2891336453U;
    const uint32_t word = ((state >> ((state >> 28U) + 4U)) ^ state) * 277803737U;
    return (word >> 22U) ^ word;
}

inline auto updatePeriod(float fraction) -> uint32_t {
    return std::max(1U, static_cast<uint32_t>(std::lround(1.0F / std::max(fraction, 1e-4F))));
}

inline auto updateThisFrame(uint32_t probeId, uint32_t frame, float fraction) -> bool {
    const uint32_t period = updatePeriod(fraction);
    return ((pcgHash(probeId) % period) + frame) % period == 0U;
}

struct RelocParams {
    float maxOffset = 0.45F;  // per axis, fraction of the spacing
    float minFront = 0.1F;    // fraction of the spacing
    float offAbove = 0.25F;
    float onBelow = 0.15F;
    float deadband = PGI_RELOC_DEADBAND;     // fraction of the spacing
    float freeSpace = PGI_RELOC_FREE_SPACE;  // a probe whose farthest hit is nearer than this fraction of the spacing
                                             // sees no free space
    float smoothing = PGI_BAD_SMOOTHING;     // weight of the new value in the running average of the bad fraction
};

inline constexpr float kRayFar = 1.0e4F;  // distance recorded for a miss (the trace pass)

struct RayStats {
    uint32_t rays = 0;
    uint32_t backfaces = 0;
    float closestBack = kRayFar * 10.0F;
    glm::vec3 closestBackDir{0.0F, 1.0F, 0.0F};
    float closestFront = kRayFar * 10.0F;
    glm::vec3 closestFrontDir{0.0F, 1.0F, 0.0F};
    float farthestFront = 0.0F;
    glm::vec3 farthestFrontDir{0.0F, 1.0F, 0.0F};
};

inline void accumulateRay(RayStats& st, const glm::vec3& dir, float signedDist) {
    ++st.rays;
    const float d = std::abs(signedDist);
    if (signedDist < 0.0F) {
        ++st.backfaces;
        if (d < st.closestBack) {
            st.closestBack = d;
            st.closestBackDir = dir;
        }
        return;
    }
    if (d < st.closestFront) {
        st.closestFront = d;
        st.closestFrontDir = dir;
    }
    if (d > st.farthestFront) {
        st.farthestFront = d;
        st.farthestFrontDir = dir;
    }
}

inline auto backFraction(const RayStats& st) -> float {
    return st.rays > 0 ? static_cast<float>(st.backfaces) / static_cast<float>(st.rays) : 0.0F;
}

inline auto badFraction(const RayStats& st, float spacing, const RelocParams& p = {}) -> float {
    if (st.rays == 0) {
        return 0.0F;
    }
    if (st.farthestFront < p.freeSpace * spacing) {
        return 1.0F;  // no free space around the probe (also covers all rays being back faces: no front hit at all)
    }
    return backFraction(st);
}

inline auto smoothBad(float previous, float raw, bool fresh, const RelocParams& p = {}) -> float {
    return fresh ? raw : previous + ((raw - previous) * p.smoothing);
}

inline auto classifyOff(bool wasOff, float smoothedBad, bool fresh, const RelocParams& p = {}) -> bool {
    if (fresh) {
        return smoothedBad > p.offAbove;  // a fresh value is the raw one: no hysteresis to apply yet
    }
    return wasOff ? !(smoothedBad < p.onBelow) : smoothedBad > p.offAbove;
}

struct Relocation {
    glm::vec3 offset{0.0F};
    bool moved = false;
};

inline auto relocate(const glm::vec3& offset, const RayStats& st, float spacing, uint32_t movesSoFar,
                     const RelocParams& p = {}) -> Relocation {
    const float maxOff = p.maxOffset * spacing;
    const float minFront = p.minFront * spacing;
    const float dead = p.deadband * spacing;
    if (movesSoFar >= PGI_MAX_RELOC_MOVES || st.rays == 0) {
        return {offset, false};
    }
    glm::vec3 target = offset;
    if (backFraction(st) > p.offAbove && st.closestBack < kRayFar) {
        target = offset + (st.closestBackDir * (st.closestBack + minFront));
    } else if (st.closestFront < minFront) {
        target = offset - (st.closestFrontDir * (minFront - st.closestFront));
    } else {
        const float len = glm::length(offset);
        const float slack = st.closestFront - minFront;
        if (len > 1e-6F && slack > 2.0F * dead) {
            target = offset - (offset / len * std::min(slack, len));
        }
    }
    target = glm::clamp(target, glm::vec3(-maxOff), glm::vec3(maxOff));
    if (glm::length(target - offset) < dead) {
        return {offset, false};
    }
    return {target, true};
}

// The world position of a probe: nominal lattice position + relocation offset.
inline auto probePosition(const ProbeCoord& c, const Grid& g, const glm::vec3& offset) -> glm::vec3 {
    return (glm::vec3(c.lattice) + PGI_LATTICE_OFFSET) * cascadeSpacing(g, c.cascade) + offset;
}

struct ProbeView {
    bool usable = false;
    glm::vec3 position{0.0F};  // actual (relocated) probe position
    float meanDist = 0.0F;     // visibility moments in the direction from the probe to the sample
    float meanSq = 0.0F;
};

inline auto chebyshev(float dist, float meanDist, float meanSq, float varianceFloor = 1e-3F) -> float {
    if (dist <= meanDist) {
        return 1.0F;
    }
    const float variance = std::abs(meanSq - (meanDist * meanDist)) + varianceFloor;
    const float diff = dist - meanDist;
    const float c = variance / (variance + (diff * diff));
    return c * c * c;
}

inline constexpr float kRampBand = 0.5F;
inline constexpr float kRampBandTerminal = 0.15F;

inline auto cascadeConfidence(float validWeight, bool terminal = false) -> float {
    return smoothstep01(0.0F, terminal ? kRampBandTerminal : kRampBand, validWeight);
}

inline auto worldEdgeFade(const glm::vec3& grid, const glm::ivec3& dim) -> float {
    float m = 1.0e9F;
    for (int i = 0; i < 3; ++i) {
        m = std::min(m, std::min(grid[i], static_cast<float>(dim[i] - 1) - grid[i]));
    }
    return smoothstep01(0.0F, kWorldGuard, m);
}

struct Shares {
    std::array<float, kMaxCascades> cascade{};
    float ambient = 0.0F;
};

template <class ConfFn>
inline auto resolveShares(float selected, uint32_t count, ConfFn&& confidence) -> Shares {
    Shares out;
    const auto lower = static_cast<uint32_t>(std::floor(selected));
    const float f = selected - static_cast<float>(lower);
    float carry = 0.0F;
    for (uint32_t k = 0; k < 2; ++k) {
        const uint32_t c = lower + k;
        const float want = (k == 0 ? 1.0F - f : f) + carry;
        carry = 0.0F;
        if (!(want > 0.0F)) {
            continue;
        }
        if (c >= count) {
            out.ambient += want;
            continue;
        }
        const float conf = std::clamp(confidence(c), 0.0F, 1.0F);
        out.cascade[c] += want * conf;
        carry = want * (1.0F - conf);
    }
    out.ambient += carry;
    return out;
}

struct ProbeWeights {
    std::array<float, 8> w{};          // normalised: sums to 1 when any probe is usable, else all 0
    std::array<float, 8> trilinear{};  // the plain trilinear weights (nominal lattice)
    float validWeight = 0.0F;          // trilinear weight of the usable probes
    float sum = 0.0F;                  // unnormalised sum
};

template <class ViewFn>
inline auto probeWeights(const glm::vec3& samplePos, const glm::vec3& surfacePos, const glm::vec3& normal,
                         float spacing, const glm::ivec3& base, ViewFn&& views) -> ProbeWeights {
    ProbeWeights out;
    const glm::vec3 grid = (samplePos / spacing) - PGI_LATTICE_OFFSET - glm::vec3(base);
    const glm::ivec3 i0 = glm::ivec3(glm::floor(grid));
    const glm::vec3 a = grid - glm::vec3(i0);
    for (uint32_t k = 0; k < 8; ++k) {
        const glm::vec3 off{static_cast<float>(k & 1U), static_cast<float>((k >> 1U) & 1U),
                            static_cast<float>((k >> 2U) & 1U)};
        const glm::vec3 w3 = glm::mix(glm::vec3(1.0F) - a, a, off);
        const float tri = w3.x * w3.y * w3.z;
        out.trilinear[k] = tri;
        const ProbeView v = views(k, i0 + glm::ivec3(off), samplePos);
        if (!v.usable) {
            continue;
        }
        out.validWeight += tri;
        const glm::vec3 toProbe = glm::normalize(v.position - surfacePos);
        const float back = (1.0F + glm::dot(normal, toProbe)) * 0.5F;
        float weight = tri * ((back * back) + 0.01F);
        const float dist = std::max(glm::length(samplePos - v.position), 1e-4F);
        weight *= chebyshev(dist, v.meanDist, v.meanSq);
        out.w[k] = std::max(weight, 1e-6F * (tri > 0.0F ? 1.0F : 0.0F));
        out.sum += out.w[k];
    }
    if (out.sum > 0.0F) {
        for (float& w : out.w) {
            w /= out.sum;
        }
    }
    return out;
}

}  // namespace pgi
