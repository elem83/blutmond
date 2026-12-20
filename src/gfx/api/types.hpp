#pragma once

#include <array>
#include <compare>
#include <cstdint>
#include <memory>

namespace gfx {

using DeviceSize = uint64_t;
using DeviceAddress = uint64_t;

inline constexpr DeviceSize kWholeSize = UINT64_MAX;
inline constexpr uint32_t kRemaining = UINT32_MAX;

enum class CullMode : uint8_t {
    None,
    Back,
    Front,
};

struct Extent2D {
    uint32_t width = 0;
    uint32_t height = 0;
    auto operator==(const Extent2D&) const -> bool = default;
};

struct Extent3D {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    auto operator==(const Extent3D&) const -> bool = default;
};

struct Offset2D {
    int32_t x = 0;
    int32_t y = 0;
    auto operator==(const Offset2D&) const -> bool = default;
};

struct Viewport {
    float x = 0.0F;
    float y = 0.0F;
    float width = 0.0F;
    float height = 0.0F;
    float minDepth = 0.0F;
    float maxDepth = 1.0F;
    auto operator==(const Viewport&) const -> bool = default;
};

struct Rect2D {
    Offset2D offset{};
    Extent2D extent{};
    auto operator==(const Rect2D&) const -> bool = default;
};

enum class Format : uint32_t {
    Undefined,
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,
    R8Srgb,
    R8G8Unorm,
    R8G8Snorm,
    R8G8Uint,
    R8G8Sint,
    R8G8Srgb,
    R8G8B8A8Unorm,
    R8G8B8A8Snorm,
    R8G8B8A8Uint,
    R8G8B8A8Sint,
    R8G8B8A8Srgb,
    B8G8R8A8Unorm,
    B8G8R8A8Snorm,
    B8G8R8A8Uint,
    B8G8R8A8Sint,
    B8G8R8A8Srgb,
    R16Unorm,
    R16Snorm,
    R16Uint,
    R16Sint,
    R16Sfloat,
    R16G16Unorm,
    R16G16Snorm,
    R16G16Uint,
    R16G16Sint,
    R16G16Sfloat,
    R16G16B16A16Unorm,
    R16G16B16A16Snorm,
    R16G16B16A16Uint,
    R16G16B16A16Sint,
    R16G16B16A16Sfloat,
    R32Uint,
    R32Sint,
    R32Sfloat,
    R32G32Uint,
    R32G32Sint,
    R32G32Sfloat,
    R32G32B32Sfloat,
    R32G32B32A32Uint,
    R32G32B32A32Sint,
    R32G32B32A32Sfloat,
    B10G11R11UfloatPack32,
    D16Unorm,
    D16UnormS8Uint,
    D24UnormS8Uint,
    D32Sfloat,
    D32SfloatS8Uint,
    X8D24UnormPack32,
    S8Uint,
    Bc1RgbUnormBlock,
    Bc1RgbSrgbBlock,
    Bc1RgbaUnormBlock,
    Bc1RgbaSrgbBlock,
    Bc2UnormBlock,
    Bc2SrgbBlock,
    Bc3UnormBlock,
    Bc3SrgbBlock,
    Bc4UnormBlock,
    Bc4SnormBlock,
    Bc5UnormBlock,
    Bc5SnormBlock,
    Bc6hSfloatBlock,
    Bc6hUfloatBlock,
    Bc7UnormBlock,
    Bc7SrgbBlock,
};

enum class BufferUsage : uint32_t {
    None = 0,
    TransferSrc = 1u << 0,
    TransferDst = 1u << 1,
    Storage = 1u << 2,
    Uniform = 1u << 3,
    Indirect = 1u << 4,
    AccelerationStructureBuildInput = 1u << 5,
    AccelerationStructureStorage = 1u << 6,
};

enum class ImageUsage : uint32_t {
    None = 0,
    Sampled = 1u << 0,
    Storage = 1u << 1,
    ColorAttachment = 1u << 2,
    DepthAttachment = 1u << 3,
    TransferSrc = 1u << 4,
    TransferDst = 1u << 5,
};

enum class Stage : uint32_t {
    None = 0,
    TopOfPipe = 1u << 0,
    Host = 1u << 1,
    Transfer = 1u << 2,
    ComputeShader = 1u << 3,
    VertexShader = 1u << 4,
    MeshShader = 1u << 5,
    FragmentShader = 1u << 6,
    ColorAttachmentOutput = 1u << 7,
    EarlyFragmentTests = 1u << 8,
    LateFragmentTests = 1u << 9,
    DrawIndirect = 1u << 10,
    AccelerationStructureBuild = 1u << 11,
    AllGraphics = 1u << 12,
    AllCommands = 1u << 13,
    AllTransfer = 1u << 14,
};

enum class Access : uint32_t {
    None = 0,
    ShaderRead = 1u << 0,
    ShaderWrite = 1u << 1,
    ShaderSampledRead = 1u << 2,
    ShaderStorageRead = 1u << 3,
    ShaderStorageWrite = 1u << 4,
    TransferRead = 1u << 5,
    TransferWrite = 1u << 6,
    ColorAttachmentRead = 1u << 7,
    ColorAttachmentWrite = 1u << 8,
    DepthStencilAttachmentRead = 1u << 9,
    DepthStencilAttachmentWrite = 1u << 10,
    IndirectCommandRead = 1u << 11,
    AccelerationStructureRead = 1u << 12,
    AccelerationStructureWrite = 1u << 13,
    MemoryRead = 1u << 14,
    MemoryWrite = 1u << 15,
    HostRead = 1u << 16,
    HostWrite = 1u << 17,
    VideoDecodeWrite = 1u << 18,
    VideoEncodeWrite = 1u << 19,
};

enum class ImageState : uint32_t {
    Undefined,
    General,
    ShaderReadOnly,
    ColorAttachment,
    DepthAttachment,
    DepthStencilAttachment,
    TransferDst,
    TransferSrc,
    Present,
};

enum class Aspect : uint32_t {
    None = 0,
    Color = 1u << 0,
    Depth = 1u << 1,
    Stencil = 1u << 2,
};

template <typename Flags>
constexpr auto operator|(Flags lhs, Flags rhs) -> Flags {
    return static_cast<Flags>(static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

template <typename Flags>
constexpr auto operator&(Flags lhs, Flags rhs) -> Flags {
    return static_cast<Flags>(static_cast<uint32_t>(lhs) & static_cast<uint32_t>(rhs));
}

template <typename Flags>
constexpr auto operator~(Flags value) -> Flags {
    return static_cast<Flags>(~static_cast<uint32_t>(value));
}

template <typename Flags>
constexpr auto operator|=(Flags& lhs, Flags rhs) -> Flags& {
    lhs = lhs | rhs;
    return lhs;
}

template <typename Flags>
constexpr auto operator&=(Flags& lhs, Flags rhs) -> Flags& {
    lhs = lhs & rhs;
    return lhs;
}

struct SubresourceRange {
    Aspect aspect = Aspect::Color;
    uint32_t baseMipLevel = 0;
    uint32_t mipLevelCount = kRemaining;
    uint32_t baseArrayLayer = 0;
    uint32_t layerCount = kRemaining;
    auto operator==(const SubresourceRange&) const -> bool = default;
};

inline constexpr SubresourceRange kColorAll{
    .aspect = Aspect::Color,
    .baseMipLevel = 0,
    .mipLevelCount = kRemaining,
    .baseArrayLayer = 0,
    .layerCount = kRemaining,
};

inline constexpr SubresourceRange kDepthAll{
    .aspect = Aspect::Depth,
    .baseMipLevel = 0,
    .mipLevelCount = kRemaining,
    .baseArrayLayer = 0,
    .layerCount = kRemaining,
};

enum class MemKind : uint8_t {
    Device,
    HostSequential,
    Readback,
};

enum class Filter : uint8_t {
    Nearest,
    Linear,
};

enum class MipmapMode : uint8_t {
    Nearest,
    Linear,
};

enum class AddressMode : uint8_t {
    Repeat,
    MirroredRepeat,
    ClampToEdge,
    ClampToBorder,
};

enum class BlendFactor : uint8_t {
    Zero,
    One,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstColor,
    DstAlpha,
};

enum class BlendOp : uint8_t {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
};

enum class ColorComponent : uint32_t {
    None = 0,
    R = 1u << 0,
    G = 1u << 1,
    B = 1u << 2,
    A = 1u << 3,
};

enum class ViewType : uint8_t {
    View1D,
    View2D,
    View3D,
    Cube,
    View1DArray,
    View2DArray,
    CubeArray,
};

struct ImageDesc {
    Format format = Format::Undefined;
    Extent3D extent{};
    uint32_t mips = 1;
    uint32_t layers = 1;
    uint32_t samples = 1;
    ImageUsage usage = ImageUsage::None;
    ViewType viewType = ViewType::View2D;
    bool dedicated = false;
    auto operator==(const ImageDesc&) const -> bool = default;
};

struct ImageView {
    std::shared_ptr<void> impl;
    explicit operator bool() const { return impl != nullptr; }
    auto operator<=>(const ImageView&) const = default;
};

struct Buffer {
    std::shared_ptr<void> impl;
    DeviceAddress addr = 0;
    DeviceSize size = 0;
    void* mapped = nullptr;
    explicit operator bool() const { return impl != nullptr; }
    auto operator<=>(const Buffer&) const = default;
};

struct Image {
    std::shared_ptr<void> impl;
    ImageView view;
    ImageDesc desc;
    explicit operator bool() const { return impl != nullptr; }
    auto operator<=>(const Image&) const = default;

    [[nodiscard]] auto extent() const -> Extent2D { return {.width = desc.extent.width, .height = desc.extent.height}; }
    [[nodiscard]] auto subresourceRange() const -> SubresourceRange {
        return SubresourceRange{
            .aspect = Aspect::Color,
            .baseMipLevel = 0,
            .mipLevelCount = desc.mips,
            .baseArrayLayer = 0,
            .layerCount = desc.layers,
        };
    }
};

struct Pipeline {
    std::shared_ptr<void> impl;
    explicit operator bool() const { return impl != nullptr; }
    auto operator<=>(const Pipeline&) const = default;
};

struct ShaderModule {
    std::shared_ptr<void> impl;
    explicit operator bool() const { return impl != nullptr; }
    auto operator<=>(const ShaderModule&) const = default;
};

struct Sampler {
    std::shared_ptr<void> impl;
    explicit operator bool() const { return impl != nullptr; }
    auto operator<=>(const Sampler&) const = default;
};

struct AccelerationStructure {
    std::shared_ptr<void> impl;
    DeviceAddress addr = 0;
    DeviceSize size = 0;
    explicit operator bool() const { return impl != nullptr; }
    auto operator<=>(const AccelerationStructure&) const = default;
};

struct Fence {
    std::shared_ptr<void> impl;
    explicit operator bool() const { return impl != nullptr; }
    auto operator<=>(const Fence&) const = default;
};

struct TimestampPool {
    std::shared_ptr<void> impl;
    explicit operator bool() const { return impl != nullptr; }
    auto operator<=>(const TimestampPool&) const = default;
};

struct SamplerDesc {
    Filter magFilter = Filter::Linear;
    Filter minFilter = Filter::Linear;
    MipmapMode mipmapMode = MipmapMode::Linear;
    AddressMode addressU = AddressMode::Repeat;
    AddressMode addressV = AddressMode::Repeat;
    AddressMode addressW = AddressMode::Repeat;
    bool anisotropy = false;
    float maxAnisotropy = 1.0F;
    float maxLod = 1000.0F;
    auto operator==(const SamplerDesc&) const -> bool = default;
};

auto mipCount(Extent3D extent) -> uint32_t;
auto aspectOf(Format format) -> Aspect;
auto formatPixelBytes(Format format) -> uint64_t;
auto blockBytesOf(Format format) -> uint32_t;
auto isBlockCompressed(Format format) -> bool;
auto blockMipBytes(Format format, uint32_t width, uint32_t height, uint32_t level) -> uint64_t;
auto blockChainBytes(Format format, uint32_t width, uint32_t height, uint32_t mips) -> uint64_t;

}

using Buffer = gfx::Buffer;
using Image = gfx::Image;
using ImageView = gfx::ImageView;
using ImageDesc = gfx::ImageDesc;
using Pipeline = gfx::Pipeline;
using ShaderModule = gfx::ShaderModule;
using Sampler = gfx::Sampler;
using SamplerDesc = gfx::SamplerDesc;
using AccelerationStructure = gfx::AccelerationStructure;
using TimestampPool = gfx::TimestampPool;
using Fence = gfx::Fence;
using Format = gfx::Format;
using BufferUsage = gfx::BufferUsage;
using ImageUsage = gfx::ImageUsage;
using Stage = gfx::Stage;
using Access = gfx::Access;
using ImageState = gfx::ImageState;
using Aspect = gfx::Aspect;
using SubresourceRange = gfx::SubresourceRange;
using MemKind = gfx::MemKind;
using Extent2D = gfx::Extent2D;
using Extent3D = gfx::Extent3D;
using Offset2D = gfx::Offset2D;
using Rect2D = gfx::Rect2D;
using Viewport = gfx::Viewport;
using Filter = gfx::Filter;
using MipmapMode = gfx::MipmapMode;
using AddressMode = gfx::AddressMode;
using BlendFactor = gfx::BlendFactor;
using BlendOp = gfx::BlendOp;
using ColorComponent = gfx::ColorComponent;
using ViewType = gfx::ViewType;
using DeviceSize = gfx::DeviceSize;
using DeviceAddress = gfx::DeviceAddress;
inline constexpr gfx::SubresourceRange kColorAll = gfx::kColorAll;
inline constexpr gfx::SubresourceRange kDepthAll = gfx::kDepthAll;
inline constexpr gfx::DeviceSize kWholeSize = gfx::kWholeSize;
inline constexpr uint32_t kRemaining = gfx::kRemaining;

using gfx::mipCount;
using gfx::aspectOf;
using gfx::formatPixelBytes;
using gfx::blockBytesOf;
using gfx::isBlockCompressed;
using gfx::blockMipBytes;
using gfx::blockChainBytes;
