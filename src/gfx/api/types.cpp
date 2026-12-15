#include "gfx/api/types.hpp"

#include <algorithm>
#include <bit>

namespace gfx {

auto mipCount(Extent3D extent) -> uint32_t {
    const uint32_t largest = std::max({extent.width, extent.height, extent.depth, 1U});
    return static_cast<uint32_t>(std::bit_width(largest));
}

auto aspectOf(Format format) -> Aspect {
    switch (format) {
        case Format::D16Unorm:
        case Format::X8D24UnormPack32:
        case Format::D32Sfloat:
            return Aspect::Depth;
        case Format::S8Uint:
            return Aspect::Stencil;
        case Format::D16UnormS8Uint:
        case Format::D24UnormS8Uint:
        case Format::D32SfloatS8Uint:
            return Aspect::Depth | Aspect::Stencil;
        default:
            return Aspect::Color;
    }
}

auto blockBytesOf(Format format) -> uint32_t {
    switch (format) {
        case Format::Bc1RgbUnormBlock:
        case Format::Bc1RgbSrgbBlock:
        case Format::Bc1RgbaUnormBlock:
        case Format::Bc1RgbaSrgbBlock:
        case Format::Bc4UnormBlock:
        case Format::Bc4SnormBlock:
            return 8;
        case Format::Bc2UnormBlock:
        case Format::Bc2SrgbBlock:
        case Format::Bc3UnormBlock:
        case Format::Bc3SrgbBlock:
        case Format::Bc5UnormBlock:
        case Format::Bc5SnormBlock:
        case Format::Bc6hUfloatBlock:
        case Format::Bc6hSfloatBlock:
        case Format::Bc7UnormBlock:
        case Format::Bc7SrgbBlock:
            return 16;
        default:
            return 0;
    }
}

auto isBlockCompressed(Format format) -> bool { return blockBytesOf(format) != 0; }

auto blockMipBytes(Format format, uint32_t width, uint32_t height, uint32_t level) -> uint64_t {
    const uint32_t block = blockBytesOf(format);
    if (block == 0) {
        return 0;
    }
    const uint64_t w = std::max((width >> level), 1U);
    const uint64_t h = std::max((height >> level), 1U);
    return ((w + 3) / 4) * ((h + 3) / 4) * block;
}

auto blockChainBytes(Format format, uint32_t width, uint32_t height, uint32_t mips) -> uint64_t {
    uint64_t total = 0;
    for (uint32_t level = 0; level < mips; ++level) {
        total += blockMipBytes(format, width, height, level);
    }
    return total;
}

auto formatPixelBytes(Format format) -> uint64_t {
    switch (format) {
        case Format::R8Unorm:
        case Format::R8Snorm:
        case Format::R8Uint:
        case Format::R8Sint:
        case Format::R8Srgb:
            return 1;
        case Format::R8G8Unorm:
        case Format::R8G8Snorm:
        case Format::R8G8Uint:
        case Format::R8G8Sint:
        case Format::R8G8Srgb:
        case Format::R16Unorm:
        case Format::R16Snorm:
        case Format::R16Uint:
        case Format::R16Sint:
        case Format::R16Sfloat:
        case Format::D16Unorm:
            return 2;
        case Format::R8G8B8A8Unorm:
        case Format::R8G8B8A8Snorm:
        case Format::R8G8B8A8Uint:
        case Format::R8G8B8A8Sint:
        case Format::R8G8B8A8Srgb:
        case Format::B8G8R8A8Unorm:
        case Format::B8G8R8A8Snorm:
        case Format::B8G8R8A8Uint:
        case Format::B8G8R8A8Sint:
        case Format::B8G8R8A8Srgb:
        case Format::R16G16Unorm:
        case Format::R16G16Snorm:
        case Format::R16G16Uint:
        case Format::R16G16Sint:
        case Format::R16G16Sfloat:
        case Format::R32Uint:
        case Format::R32Sint:
        case Format::R32Sfloat:
        case Format::D24UnormS8Uint:
        case Format::D32Sfloat:
            return 4;
        case Format::R16G16B16A16Unorm:
        case Format::R16G16B16A16Snorm:
        case Format::R16G16B16A16Uint:
        case Format::R16G16B16A16Sint:
        case Format::R16G16B16A16Sfloat:
        case Format::R32G32Uint:
        case Format::R32G32Sint:
        case Format::R32G32Sfloat:
        case Format::D32SfloatS8Uint:
            return 8;
        case Format::R32G32B32A32Uint:
        case Format::R32G32B32A32Sint:
        case Format::R32G32B32A32Sfloat:
            return 16;
        default:
            return 4;
    }
}

}
