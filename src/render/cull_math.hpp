#pragma once
#include <cmath>
#include <cstdint>

#include "shared/cull.inl"
#include "shared/hiz.inl"

#include <algorithm>
#include <bit>
#include <glm/glm.hpp>
#include <vector>

struct NdcAabb {
    float3 min{0.0F};  // xy: NDC (-1..1), z: reverse-Z depth
    float3 max{0.0F};
    bool valid = false;
};

inline auto calculateNdcAabb(const Aabb& box, const float4x4& worldViewProj) -> NdcAabb {
    NdcAabb r;
    r.min = float3{3.4e38F};
    r.max = float3{-3.4e38F};
    r.valid = true;
    for (uint i = 0; i < 8; ++i) {
        const float3 corner{(i & 1U) != 0 ? box.max.x : box.min.x, (i & 2U) != 0 ? box.max.y : box.min.y,
                            (i & 4U) != 0 ? box.max.z : box.min.z};
        const float4 clip = worldViewProj * float4{corner, 1.0F};
        if (clip.w <= 0.0F) {
            r.valid = false;
            return r;
        }
        const float3 ndc = float3{clip.x, clip.y, clip.z} / clip.w;
        r.min = glm::min(r.min, ndc);
        r.max = glm::max(r.max, ndc);
    }
    return r;
}

inline auto isOccluded(const NdcAabb& box, float hizDepth, float bias = HIZ_DEPTH_BIAS) -> bool {
    return box.valid && box.max.z < hizDepth * (1.0F - bias);
}

inline auto unionNdcAabb(const NdcAabb& a, const NdcAabb& b) -> NdcAabb {
    NdcAabb u;
    u.min = glm::min(a.min, b.min);
    u.max = glm::max(a.max, b.max);
    u.valid = a.valid && b.valid;
    return u;
}

inline auto hizDimension(uint32_t renderSize) -> uint32_t {
    return std::min(std::bit_ceil(std::max(1U, (renderSize + 1U) / 2U)), HIZ_MAX_DIMENSION);
}
inline auto hizMipCount(uint2 size) -> uint32_t {
    return static_cast<uint32_t>(std::bit_width(std::max({size.x, size.y, 1U})));
}
inline auto hizMipSize(uint2 size, uint32_t mip) -> uint2 {
    return {std::max(1U, size.x >> mip), std::max(1U, size.y >> mip)};
}

struct PixelRange {
    uint32_t lo = 0;  // first source pixel
    uint32_t hi = 0;  // one past the last
};

inline auto hizBuildRange(uint32_t texel, uint32_t hizDim, uint32_t srcDim) -> PixelRange {
    const uint64_t lo = (static_cast<uint64_t>(texel) * srcDim) / hizDim;
    const uint64_t hi = ((static_cast<uint64_t>(texel) + 1U) * srcDim + hizDim - 1U) / hizDim;
    return {static_cast<uint32_t>(lo), static_cast<uint32_t>(std::min<uint64_t>(hi, srcDim))};
}

inline auto hizMipForExtent(float2 sizeInTexels) -> uint32_t {
    const float e = std::max(sizeInTexels.x, sizeInTexels.y);
    if (!(e > 4.0F)) {
        return 0;  // also NaN
    }
    auto mip = static_cast<uint32_t>(std::ceil(std::log2(e * 0.25F)));
    while (e * std::exp2(-static_cast<float>(mip)) > 4.0F) {  // log2 rounding must never leave the box too big
        ++mip;
    }
    return mip;
}

struct HizQuery {
    bool skip = true;  // nothing to test (invalid box, or rectangle completely off screen): NOT occluded
    uint32_t mip = 0;
    int2 lo{0};  // texel rectangle at `mip`, inclusive
    int2 hi{0};
};

inline auto hizQuery(const NdcAabb& box, uint2 hizSize, uint32_t mipCount) -> HizQuery {
    HizQuery q;
    if (!box.valid || mipCount == 0) {
        return q;
    }
    float2 uvMin = float2{box.min.x, box.min.y} * 0.5F + 0.5F;
    float2 uvMax = float2{box.max.x, box.max.y} * 0.5F + 0.5F;
    if (uvMax.x < 0.0F || uvMax.y < 0.0F || uvMin.x > 1.0F || uvMin.y > 1.0F) {
        return q;
    }
    uvMin = glm::clamp(uvMin, float2{0.0F}, float2{1.0F});
    uvMax = glm::clamp(uvMax, float2{0.0F}, float2{1.0F});
    const float2 size{static_cast<float>(hizSize.x), static_cast<float>(hizSize.y)};
    const float2 texLo = uvMin * size;
    const float2 texHi = uvMax * size;
    q.mip = std::min(hizMipForExtent(texHi - texLo), mipCount - 1U);
    const float scale = 1.0F / static_cast<float>(1U << q.mip);
    const int2 dim = glm::max(int2{1}, int2{hizSize >> q.mip});
    q.lo = glm::clamp(int2{glm::floor(texLo * scale)}, int2{0}, dim - 1);
    q.hi = glm::clamp(int2{glm::floor(texHi * scale)}, int2{0}, dim - 1);
    q.skip = false;
    return q;
}

struct HizLevels {
    uint2 size{0};                         // mip 0
    std::vector<std::vector<float>> mips;  // mips[m]: hizMipSize(size, m).x * .y floats, row major
};

inline auto buildHizReference(const std::vector<float>& depth, uint2 renderSize) -> HizLevels {
    HizLevels r;
    r.size = {hizDimension(renderSize.x), hizDimension(renderSize.y)};
    const uint32_t mipCount = hizMipCount(r.size);
    r.mips.resize(mipCount);
    r.mips[0].assign(static_cast<size_t>(r.size.x) * r.size.y, 3.4e38F);
    const auto window = [](uint32_t t, uint32_t hizDim, uint32_t srcDim) {
        const uint64_t lo = (static_cast<uint64_t>(t) * srcDim) / hizDim;
        const uint64_t hi = ((static_cast<uint64_t>(t) + 1U) * srcDim + hizDim - 1U) / hizDim;
        return PixelRange{static_cast<uint32_t>(lo > 0 ? lo - 1U : 0U),
                          static_cast<uint32_t>(std::min<uint64_t>(hi + 1U, srcDim))};
    };
    const auto overlaps = [](uint32_t p, uint32_t t, uint32_t hizDim, uint32_t srcDim) {
        return (static_cast<uint64_t>(p) + 1U) * hizDim > static_cast<uint64_t>(t) * srcDim &&
               static_cast<uint64_t>(p) * hizDim < (static_cast<uint64_t>(t) + 1U) * srcDim;
    };
    for (uint32_t ty = 0; ty < r.size.y; ++ty) {
        const PixelRange rows = window(ty, r.size.y, renderSize.y);
        for (uint32_t tx = 0; tx < r.size.x; ++tx) {
            const PixelRange cols = window(tx, r.size.x, renderSize.x);
            float d = 3.4e38F;
            for (uint32_t py = rows.lo; py < rows.hi; ++py) {
                if (!overlaps(py, ty, r.size.y, renderSize.y)) {
                    continue;
                }
                for (uint32_t px = cols.lo; px < cols.hi; ++px) {
                    if (overlaps(px, tx, r.size.x, renderSize.x)) {
                        d = std::min(d, depth[(static_cast<size_t>(py) * renderSize.x) + px]);
                    }
                }
            }
            r.mips[0][(static_cast<size_t>(ty) * r.size.x) + tx] = d;
        }
    }
    for (uint32_t m = 1; m < mipCount; ++m) {
        const uint2 dim = hizMipSize(r.size, m);
        const uint2 prev = hizMipSize(r.size, m - 1);
        r.mips[m].assign(static_cast<size_t>(dim.x) * dim.y, 3.4e38F);
        for (uint32_t y = 0; y < dim.y; ++y) {
            for (uint32_t x = 0; x < dim.x; ++x) {
                float d = 3.4e38F;
                for (uint32_t j = 0; j < 2; ++j) {
                    for (uint32_t i = 0; i < 2; ++i) {
                        const uint32_t cx = (2U * x) + i;
                        const uint32_t cy = (2U * y) + j;
                        if (cx < prev.x && cy < prev.y) {
                            d = std::min(d, r.mips[m - 1][(static_cast<size_t>(cy) * prev.x) + cx]);
                        }
                    }
                }
                r.mips[m][(static_cast<size_t>(y) * dim.x) + x] = d;
            }
        }
    }
    return r;
}

inline auto spectralNorm(const glm::mat3& a) -> float {
    const glm::dmat3 m{a};
    const glm::dmat3 b = glm::transpose(m) * m;
    const double p1 = (b[0][1] * b[0][1]) + (b[0][2] * b[0][2]) + (b[1][2] * b[1][2]);
    double eig = 0.0;
    if (p1 <= 1e-300) {
        eig = std::max({b[0][0], b[1][1], b[2][2]});  // diagonal
    } else {
        const double q = (b[0][0] + b[1][1] + b[2][2]) / 3.0;
        const double p2 = ((b[0][0] - q) * (b[0][0] - q)) + ((b[1][1] - q) * (b[1][1] - q)) +
                          ((b[2][2] - q) * (b[2][2] - q)) + (2.0 * p1);
        const double p = std::sqrt(p2 / 6.0);
        const glm::dmat3 bn = (b - (q * glm::dmat3{1.0})) * (1.0 / p);
        const double r = std::clamp(glm::determinant(bn) * 0.5, -1.0, 1.0);
        eig = q + (2.0 * p * std::cos(std::acos(r) / 3.0));  // the largest of the three eigenvalues
    }
    return static_cast<float>(std::sqrt(std::max(eig, 0.0)));
}
