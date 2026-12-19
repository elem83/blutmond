#pragma once

#include "gfx/api/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace gfx {

struct Context;

enum class BindPoint : uint8_t {
    Graphics,
    Compute,
};

enum class LoadOp : uint8_t {
    Load,
    Clear,
    DontCare,
};

enum class StoreOp : uint8_t {
    Store,
    DontCare,
};

struct ClearValue {
    std::array<float, 4> colorFloat{};
    std::array<uint32_t, 4> colorUint{};
    bool useUint = false;
    float depth = 0.0F;
    uint32_t stencil = 0;
    bool depthStencil = false;

    static auto fromFloat(std::array<float, 4> value) -> ClearValue {
        return ClearValue{.colorFloat = value};
    }
    static auto fromUint(std::array<uint32_t, 4> value) -> ClearValue {
        return ClearValue{.colorUint = value, .useUint = true};
    }
    static auto fromDepthStencil(float depthValue, uint32_t stencilValue) -> ClearValue {
        return ClearValue{.depth = depthValue, .stencil = stencilValue, .depthStencil = true};
    }
};

struct RenderingAttachment {
    ImageView view;
    ImageState layout = ImageState::ColorAttachment;
    LoadOp loadOp = LoadOp::Load;
    StoreOp storeOp = StoreOp::Store;
    ClearValue clear;
};

struct RenderingDesc {
    Rect2D area{};
    std::array<RenderingAttachment, 4> colorAttachments{};
    uint32_t colorAttachmentCount = 0;
    std::optional<RenderingAttachment> depthAttachment;
    uint32_t layerCount = 1;
};

struct BufferCopy {
    DeviceSize srcOffset = 0;
    DeviceSize dstOffset = 0;
    DeviceSize size = 0;
};

struct BufferImageCopy {
    DeviceSize bufferOffset = 0;
    uint32_t bufferRowLength = 0;
    uint32_t bufferImageHeight = 0;
    Aspect aspect = Aspect::Color;
    uint32_t mipLevel = 0;
    uint32_t baseArrayLayer = 0;
    uint32_t layerCount = 1;
    Extent3D extent{};
};

struct Offset3D {
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
    auto operator==(const Offset3D&) const -> bool = default;
};

struct ImageBlitRegion {
    SubresourceRange srcRange{};
    Offset3D srcOffset{};
    Extent3D srcExtent{};
    SubresourceRange dstRange{};
    Offset3D dstOffset{};
    Extent3D dstExtent{};
};

struct BufferBarrier {
    const Buffer* buffer = nullptr;
    DeviceSize offset = 0;
    DeviceSize size = kWholeSize;
    Stage srcStage = Stage::AllCommands;
    Access srcAccess = Access::None;
    Stage dstStage = Stage::AllCommands;
    Access dstAccess = Access::None;
};

struct ImageBarrier {
    const Image* image = nullptr;
    SubresourceRange range{};
    Stage srcStage = Stage::AllCommands;
    Access srcAccess = Access::None;
    Stage dstStage = Stage::AllCommands;
    Access dstAccess = Access::None;
    ImageState oldState = ImageState::Undefined;
    ImageState newState = ImageState::Undefined;
};

struct MemoryBarrier {
    Stage srcStage = Stage::AllCommands;
    Access srcAccess = Access::None;
    Stage dstStage = Stage::AllCommands;
    Access dstAccess = Access::None;
};

enum class AccelerationStructureType : uint8_t {
    BottomLevel,
    TopLevel,
};

enum class IndexType : uint8_t {
    Uint16,
    Uint32,
};

struct AccelerationStructureGeometry {
    enum class Kind : uint8_t {
        Triangles,
        Instances,
    };
    Kind kind = Kind::Triangles;
    DeviceAddress vertexAddress = 0;
    Format vertexFormat = Format::Undefined;
    uint64_t vertexStride = 0;
    uint32_t vertexCount = 0;
    DeviceAddress indexAddress = 0;
    IndexType indexType = IndexType::Uint32;
    DeviceAddress instanceAddress = 0;
    bool opaque = false;
    bool noDuplicateAnyHit = false;
};

struct AccelerationStructureBuildDesc {
    AccelerationStructure dst;
    AccelerationStructure src;
    DeviceAddress scratch = 0;
    bool update = false;
    bool allowUpdate = false;
    bool preferFastTrace = false;
    bool allowCompaction = false;
    AccelerationStructureGeometry geometry;
    uint32_t primitiveCount = 0;
};

struct AccelerationStructureSizeQuery {
    AccelerationStructureType type = AccelerationStructureType::BottomLevel;
    bool update = false;
    AccelerationStructureGeometry geometry;
    uint32_t primitiveCount = 0;
};

struct AccelerationStructureBuildSizes {
    DeviceSize accelerationStructureSize = 0;
    DeviceSize buildScratchSize = 0;
    DeviceSize updateScratchSize = 0;
};

auto createAccelerationStructure(const Context& ctx, const Buffer& buffer, DeviceSize offset, DeviceSize size,
                                 AccelerationStructureType type) -> AccelerationStructure;
auto accelerationStructureBuildSizes(const Context& ctx, const AccelerationStructureSizeQuery& query)
    -> AccelerationStructureBuildSizes;
auto accelerationStructureScratchAlignment(const Context& ctx) -> uint64_t;
auto createAccelerationStructureSizePool(const Context& ctx, uint32_t count) -> TimestampPool;
auto readAccelerationStructureSizes(const TimestampPool& pool, std::span<uint64_t> values) -> bool;
auto createTimestampPool(const Context& ctx, uint32_t count) -> TimestampPool;
auto destroyTimestampPool(const TimestampPool& pool) -> void;
auto readTimestamps(const TimestampPool& pool, uint32_t first, std::span<uint64_t> values) -> bool;

class CommandEncoder {
   public:
    virtual ~CommandEncoder() = default;
    CommandEncoder(const CommandEncoder&) = delete;
    auto operator=(const CommandEncoder&) -> CommandEncoder& = delete;
    CommandEncoder(CommandEncoder&&) = delete;
    auto operator=(CommandEncoder&&) -> CommandEncoder& = delete;
    CommandEncoder() = default;

    virtual void reset() = 0;
    virtual void begin() = 0;
    virtual void end() = 0;

    virtual void bindPipeline(const Pipeline& pipeline) = 0;
    virtual void bindBindless(BindPoint bindPoint) = 0;
    virtual void pushConstants(std::span<const std::byte> data) = 0;

    virtual void dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) = 0;
    virtual void dispatchIndirect(const Buffer& buffer, DeviceSize offset) = 0;
    virtual void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) = 0;
    virtual void drawIndirect(const Buffer& buffer, DeviceSize offset, uint32_t drawCount, uint32_t stride) = 0;
    virtual void drawMeshTasks(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) = 0;
    virtual void drawMeshTasksIndirect(const Buffer& buffer, DeviceSize offset, uint32_t drawCount, uint32_t stride) = 0;

    virtual void setViewport(const Viewport& viewport) = 0;
    virtual void setScissor(const Rect2D& rect) = 0;
    virtual void beginRendering(const RenderingDesc& desc) = 0;
    virtual void endRendering() = 0;

    virtual void copyBuffer(const Buffer& dst, const Buffer& src, std::span<const BufferCopy> regions) = 0;
    virtual void fillBuffer(const Buffer& buffer, DeviceSize offset, DeviceSize size, uint32_t data) = 0;
    virtual void updateBuffer(const Buffer& buffer, DeviceSize offset, std::span<const std::byte> data) = 0;
    virtual void copyBufferToImage(const Buffer& src, const Image& dst, ImageState dstState,
                                   std::span<const BufferImageCopy> regions) = 0;
    virtual void copyImageToBuffer(const Image& src, ImageState srcState, const Buffer& dst,
                                   std::span<const BufferImageCopy> regions) = 0;
    virtual void blitImage(const Image& src, ImageState srcState, const Image& dst, ImageState dstState,
                           Filter filter, std::span<const ImageBlitRegion> regions) = 0;
    virtual void clearColorImage(const Image& image, ImageState state, const std::array<float, 4>& color,
                                 std::span<const SubresourceRange> ranges) = 0;
    virtual void clearDepthStencilImage(const Image& image, ImageState state, float depth, uint32_t stencil,
                                        std::span<const SubresourceRange> ranges) = 0;

    virtual void buildAccelerationStructures(std::span<const AccelerationStructureBuildDesc> builds) = 0;
    virtual void copyAccelerationStructure(const AccelerationStructure& src, const AccelerationStructure& dst) = 0;
    virtual void writeAccelerationStructureCompactedSizes(std::span<const AccelerationStructure> structures,
                                                          const TimestampPool& pool, uint32_t firstQuery) = 0;

    virtual void resetTimestamps(const TimestampPool& pool, uint32_t first, uint32_t count) = 0;
    virtual void writeTimestamp(const TimestampPool& pool, uint32_t index) = 0;

    virtual void pipelineBarriers(std::span<const BufferBarrier> buffers, std::span<const ImageBarrier> images,
                                  std::span<const MemoryBarrier> memory) = 0;
};

}

using CommandEncoder = gfx::CommandEncoder;
using BindPoint = gfx::BindPoint;
using LoadOp = gfx::LoadOp;
using StoreOp = gfx::StoreOp;
using ClearValue = gfx::ClearValue;
using RenderingAttachment = gfx::RenderingAttachment;
using RenderingDesc = gfx::RenderingDesc;
using BufferCopy = gfx::BufferCopy;
using BufferImageCopy = gfx::BufferImageCopy;
using Offset3D = gfx::Offset3D;
using ImageBlitRegion = gfx::ImageBlitRegion;
using BufferBarrier = gfx::BufferBarrier;
using ImageBarrier = gfx::ImageBarrier;
using MemoryBarrier = gfx::MemoryBarrier;
using AccelerationStructureType = gfx::AccelerationStructureType;
using IndexType = gfx::IndexType;
using AccelerationStructureGeometry = gfx::AccelerationStructureGeometry;
using AccelerationStructureBuildDesc = gfx::AccelerationStructureBuildDesc;
using AccelerationStructureSizeQuery = gfx::AccelerationStructureSizeQuery;
using AccelerationStructureBuildSizes = gfx::AccelerationStructureBuildSizes;
