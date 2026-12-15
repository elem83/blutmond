#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

#include "gfx/resources.hpp"

#include <volk.h>

// CPU-side block-compressed texture encoding.
//
// A GPU blit may not touch a block-compressed image, so the whole mip chain is generated and encoded
// here and uploaded level by level (UploadContext::uploadImage2DCompressed). Encoding is slow (tens of
// ms for a 2K albedo at high effort), which is why the result is cached to disk by the caller and only
// produced once per texture.
enum class BcUsage : uint8_t {
    Color,   // BC7, sRGB or linear. Perceptual weight search.
    Normal,  // BC5, two channels; the shader reconstructs Z (see evalSurface's normal path).
};

struct BcImage {
    gfx::Format format = gfx::Format::Undefined;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mips = 0;
    std::vector<std::byte> data;  // every level, tightly packed in mip order (blockChainBytes)
};

// Format encodeBc() picks for a usage; the caller needs it for the cache header.
auto bcFormatFor(BcUsage usage, bool srgb) -> gfx::Format;

// `rgba` is tightly packed RGBA8 (base mip only), width * height * 4 bytes.
auto encodeBc(std::span<const std::uint8_t> rgba, uint32_t width, uint32_t height, BcUsage usage, bool srgb)
    -> BcImage;

// Reads the cached blob for this content, or nullopt when it is not there (or is corrupt). Never
// encodes: this is the only texture-compression entry point the runtime uses, so a load can never stall
// on the encoder.
auto loadBcCached(std::span<const std::uint8_t> rgba, uint32_t width, uint32_t height, BcUsage usage, bool srgb,
                  const std::filesystem::path& cacheDir) -> std::optional<BcImage>;

// Same, but encodes and stores on a miss. `allowEncode` false makes it behave exactly like
// loadBcCached. The offline cook (--bc-cook) is the intended caller of the encoding path; the runtime
// only passes true for local iteration.
auto encodeBcCached(std::span<const std::uint8_t> rgba, uint32_t width, uint32_t height, BcUsage usage, bool srgb,
                    const std::filesystem::path& cacheDir, bool allowEncode) -> std::optional<BcImage>;

// Drops cache files older than `maxAgeDays`. Returns the number removed.
auto pruneBcCache(const std::filesystem::path& cacheDir, int maxAgeDays) -> std::size_t;
