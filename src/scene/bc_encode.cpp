#include "scene/bc_encode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>
#include <format>
#include <fstream>

#include <bc7enc.h>
#include <rgbcx.h>

namespace {

// 8-bit sRGB <-> linear, only used while generating the mip chain (encode time, not runtime).
auto srgbToLinear(std::uint8_t v) -> float {
    const float s = static_cast<float>(v) / 255.0F;
    return s <= 0.04045F ? s / 12.92F : std::pow((s + 0.055F) / 1.055F, 2.4F);
}

auto linearToSrgb(float v) -> std::uint8_t {
    v = std::clamp(v, 0.0F, 1.0F);
    const float s = v <= 0.0031308F ? v * 12.92F : 1.055F * std::pow(v, 1.0F / 2.4F) - 0.055F;
    return static_cast<std::uint8_t>(std::clamp(s * 255.0F + 0.5F, 0.0F, 255.0F));
}

auto mipLevels(std::uint32_t width, std::uint32_t height) -> std::uint32_t {
    std::uint32_t levels = 1;
    while (width > 1 || height > 1) {
        width = std::max(width / 2, 1U);
        height = std::max(height / 2, 1U);
        ++levels;
    }
    return levels;
}

struct Level {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> rgba;
};

// Box filter of the 4 taps around a destination texel. Colours average in linear light when the source
// is sRGB; normals are reconstructed, averaged and renormalised, which is what a straight average of
// encoded tangent-space x/y gets wrong.
auto downsample(const Level& src, bool srgb, bool normal) -> Level {
    Level dst;
    dst.width = std::max(src.width / 2, 1U);
    dst.height = std::max(src.height / 2, 1U);
    dst.rgba.resize(static_cast<std::size_t>(dst.width) * dst.height * 4);

    for (std::uint32_t y = 0; y < dst.height; ++y) {
        for (std::uint32_t x = 0; x < dst.width; ++x) {
            const std::uint32_t x0 = std::min(2 * x, src.width - 1);
            const std::uint32_t x1 = std::min((2 * x) + 1, src.width - 1);
            const std::uint32_t y0 = std::min(2 * y, src.height - 1);
            const std::uint32_t y1 = std::min((2 * y) + 1, src.height - 1);
            const std::uint8_t* p[4]{
                &src.rgba[((static_cast<std::size_t>(y0) * src.width) + x0) * 4],
                &src.rgba[((static_cast<std::size_t>(y0) * src.width) + x1) * 4],
                &src.rgba[((static_cast<std::size_t>(y1) * src.width) + x0) * 4],
                &src.rgba[((static_cast<std::size_t>(y1) * src.width) + x1) * 4],
            };
            std::uint8_t* out = &dst.rgba[((static_cast<std::size_t>(y) * dst.width) + x) * 4];

            if (normal) {
                float n[3]{0.0F, 0.0F, 0.0F};
                for (const std::uint8_t* s : p) {
                    const float nx = (static_cast<float>(s[0]) / 255.0F) * 2.0F - 1.0F;
                    const float ny = (static_cast<float>(s[1]) / 255.0F) * 2.0F - 1.0F;
                    const float nz = std::sqrt(std::max(0.0F, 1.0F - (nx * nx) - (ny * ny)));
                    n[0] += nx;
                    n[1] += ny;
                    n[2] += nz;
                }
                const float len = std::sqrt((n[0] * n[0]) + (n[1] * n[1]) + (n[2] * n[2]));
                if (len > 1.0e-6F) {
                    n[0] /= len;
                    n[1] /= len;
                    n[2] /= len;
                } else {
                    n[0] = 0.0F;
                    n[1] = 0.0F;
                    n[2] = 1.0F;
                }
                out[0] = static_cast<std::uint8_t>(std::clamp((n[0] * 0.5F + 0.5F) * 255.0F + 0.5F, 0.0F, 255.0F));
                out[1] = static_cast<std::uint8_t>(std::clamp((n[1] * 0.5F + 0.5F) * 255.0F + 0.5F, 0.0F, 255.0F));
                out[2] = 255;
                out[3] = 255;
                continue;
            }

            for (int c = 0; c < 4; ++c) {
                if (srgb && c < 3) {
                    const float lin = 0.25F * (srgbToLinear(p[0][c]) + srgbToLinear(p[1][c]) +
                                              srgbToLinear(p[2][c]) + srgbToLinear(p[3][c]));
                    out[c] = linearToSrgb(lin);
                } else {
                    out[c] = static_cast<std::uint8_t>(
                        (static_cast<std::uint32_t>(p[0][c]) + p[1][c] + p[2][c] + p[3][c] + 2U) / 4U);
                }
            }
        }
    }
    return dst;
}

// 4x4 texel block, clamped at the edges so partial blocks repeat the border.
void gatherBlock(const Level& level, std::uint32_t bx, std::uint32_t by, std::uint8_t out[64]) {
    for (std::uint32_t y = 0; y < 4; ++y) {
        for (std::uint32_t x = 0; x < 4; ++x) {
            const std::uint32_t sx = std::min((bx * 4) + x, level.width - 1);
            const std::uint32_t sy = std::min((by * 4) + y, level.height - 1);
            std::memcpy(&out[((y * 4) + x) * 4], &level.rgba[((static_cast<std::size_t>(sy) * level.width) + sx) * 4],
                        4);
        }
    }
}

void initEncoders() {
    static const bool once = [] {
        bc7enc_compress_block_init();
        rgbcx::init();
        return true;
    }();
    (void)once;
}

}  // namespace

auto bcFormatFor(BcUsage usage, bool srgb) -> gfx::Format {
    if (usage == BcUsage::Normal) {
        return gfx::Format::Bc5UnormBlock;
    }
    return srgb ? gfx::Format::Bc7SrgbBlock : gfx::Format::Bc7UnormBlock;
}

auto encodeBc(std::span<const std::uint8_t> rgba, std::uint32_t width, std::uint32_t height, BcUsage usage, bool srgb)
    -> BcImage {
    initEncoders();

    BcImage out;
    out.format = bcFormatFor(usage, srgb);
    out.width = width;
    out.height = height;
    out.mips = mipLevels(width, height);
    out.data.assign(static_cast<std::size_t>(
                        blockChainBytes(out.format, width, height, out.mips)),
                    std::byte{0});

    // init() first: the ..._weights() helpers only set the per-channel weights, leaving m_mode_mask,
    // m_max_partitions and m_uber_level at zero, which makes the encoder try no mode at all.
    bc7enc_compress_block_params params{};
    bc7enc_compress_block_params_init(&params);
    if (srgb) {
        bc7enc_compress_block_params_init_perceptual_weights(&params);
    } else {
        bc7enc_compress_block_params_init_linear_weights(&params);
    }

    const bool normal = usage == BcUsage::Normal;
    Level level;
    level.width = width;
    level.height = height;
    level.rgba.assign(rgba.begin(), rgba.end());

    std::size_t offset = 0;
    for (std::uint32_t mip = 0; mip < out.mips; ++mip) {
        const std::uint32_t blocksX = (level.width + 3) / 4;
        const std::uint32_t blocksY = (level.height + 3) / 4;
        const std::uint32_t blockBytes = blockBytesOf(out.format);
        std::uint8_t block[64]{};
        for (std::uint32_t by = 0; by < blocksY; ++by) {
            for (std::uint32_t bx = 0; bx < blocksX; ++bx) {
                gatherBlock(level, bx, by, block);
                std::byte* dst = out.data.data() + offset;
                if (normal) {
                    rgbcx::encode_bc5(dst, block, 0, 1, 4);
                } else {
                    // The bool result reports "some texel had alpha < 255", not success: a block is
                    // always written, so it must not be treated as an error.
                    (void)bc7enc_compress_block(dst, block, &params);
                }
                offset += blockBytes;
            }
        }
        if (mip + 1 < out.mips) {
            level = downsample(level, srgb, normal);
        }
    }
    return out;
}

namespace {

constexpr std::uint32_t kCacheMagic = 0x58544D42;  // "BMTX"
constexpr std::uint32_t kCacheVersion = 1;

struct CacheHeader {
    std::uint32_t magic = kCacheMagic;
    std::uint32_t version = kCacheVersion;
    std::uint32_t format = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t mips = 0;
    std::uint64_t bytes = 0;
};

auto fnv1a(std::uint64_t hash, const void* data, std::size_t size) -> std::uint64_t {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

auto contentKey(std::span<const std::uint8_t> rgba, std::uint32_t width, std::uint32_t height, BcUsage usage,
                bool srgb) -> std::uint64_t {
    std::uint64_t h = 1469598103934665603ULL;
    const std::uint32_t meta[5]{kCacheVersion, width, height, static_cast<std::uint32_t>(usage), srgb ? 1U : 0U};
    h = fnv1a(h, meta, sizeof(meta));
    return fnv1a(h, rgba.data(), rgba.size());
}

}  // namespace

auto loadBcCached(std::span<const std::uint8_t> rgba, std::uint32_t width, std::uint32_t height, BcUsage usage,
                  bool srgb, const std::filesystem::path& cacheDir) -> std::optional<BcImage> {
    const std::uint64_t key = contentKey(rgba, width, height, usage, srgb);
    const std::filesystem::path file = cacheDir / std::format("{:016x}.bmt", key);

    std::ifstream in(file, std::ios::binary);
    if (!in) {
        return std::nullopt;
    }
    CacheHeader header;
    in.read(reinterpret_cast<char*>(&header), sizeof(header));
    const bool sane = in.good() && header.magic == kCacheMagic && header.version == kCacheVersion &&
                      header.width == width && header.height == height && header.mips >= 1 &&
                      header.format == static_cast<std::uint32_t>(bcFormatFor(usage, srgb));
    if (!sane) {
        return std::nullopt;
    }
    BcImage cached;
    cached.format = static_cast<gfx::Format>(header.format);
    cached.width = header.width;
    cached.height = header.height;
    cached.mips = header.mips;
    cached.data.resize(static_cast<std::size_t>(header.bytes));
    in.read(reinterpret_cast<char*>(cached.data.data()), static_cast<std::streamsize>(header.bytes));
    const bool complete =
        in.gcount() == static_cast<std::streamsize>(header.bytes) &&
        header.bytes == blockChainBytes(cached.format, cached.width, cached.height, cached.mips);
    if (!complete) {
        return std::nullopt;
    }
    return cached;
}

auto encodeBcCached(std::span<const std::uint8_t> rgba, std::uint32_t width, std::uint32_t height, BcUsage usage,
                    bool srgb, const std::filesystem::path& cacheDir, bool allowEncode) -> std::optional<BcImage> {
    if (auto cached = loadBcCached(rgba, width, height, usage, srgb, cacheDir)) {
        return cached;
    }
    if (!allowEncode) {
        return std::nullopt;
    }

    BcImage encoded = encodeBc(rgba, width, height, usage, srgb);

    std::error_code ec;
    std::filesystem::create_directories(cacheDir, ec);
    if (!ec) {
        const CacheHeader header{.format = static_cast<std::uint32_t>(encoded.format),
                                 .width = encoded.width,
                                 .height = encoded.height,
                                 .mips = encoded.mips,
                                 .bytes = encoded.data.size()};
        // Write beside the target and rename: a crash mid-write must never leave a half block blob that
        // a later load would trust.
        const std::filesystem::path tmp = cacheDir / (std::format("{:016x}.bmt.tmp",
                                                                 contentKey(rgba, width, height, usage, srgb)));
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (out) {
                out.write(reinterpret_cast<const char*>(&header), sizeof(header));
                out.write(reinterpret_cast<const char*>(encoded.data.data()),
                          static_cast<std::streamsize>(encoded.data.size()));
                out.flush();
            }
        }
        std::error_code renameEc;
        std::filesystem::rename(tmp, cacheDir / (std::format("{:016x}.bmt",
                                                             contentKey(rgba, width, height, usage, srgb))),
                                renameEc);
        if (renameEc) {
            std::filesystem::remove(tmp, ec);
        }
    }
    return encoded;
}

auto pruneBcCache(const std::filesystem::path& cacheDir, int maxAgeDays) -> std::size_t {
    std::error_code ec;
    if (!std::filesystem::is_directory(cacheDir, ec)) {
        return 0;
    }
    const auto cutoff = std::filesystem::file_time_type::clock::now() - std::chrono::hours(24 * maxAgeDays);
    std::size_t removed = 0;
    for (const auto& entry : std::filesystem::directory_iterator(cacheDir, ec)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (name.size() < 4 || (name.substr(name.size() - 4) != ".bmt" && name.substr(name.size() - 8) != ".bmt.tmp")) {
            continue;
        }
        std::error_code timeEc;
        const auto stamp = std::filesystem::last_write_time(entry.path(), timeEc);
        if (!timeEc && stamp < cutoff) {
            std::error_code removeEc;
            if (std::filesystem::remove(entry.path(), removeEc)) {
                ++removed;
            }
        }
    }
    return removed;
}
