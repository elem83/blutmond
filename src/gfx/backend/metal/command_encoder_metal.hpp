#pragma once

#include "gfx/api/command_encoder.hpp"
#include "gfx/context.hpp"

#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

class Bindless;

namespace gfx::backend::metal {

struct MetalPipelineImpl {
    id<MTLComputePipelineState> computeState = nil;
    id<MTLRenderPipelineState> renderState = nil;
    id<MTLFunction> argumentFunction = nil;
    id<MTLArgumentEncoder> argumentEncoder = nil;
    std::string layoutKey;
    uint32_t workgroup[3] = {1, 1, 1};
    bool depthWrite = true;
    bool hasDepth = false;
    id<MTLBuffer> argumentBuffers[2] = {nil, nil};
    uint64_t argumentGeneration[2] = {UINT64_MAX, UINT64_MAX};
    id<MTLFunction> vertArgumentFunction = nil;
    id<MTLArgumentEncoder> vertArgumentEncoder = nil;
    std::string vertLayoutKey;
    id<MTLFunction> fragArgumentFunction = nil;
    id<MTLArgumentEncoder> fragArgumentEncoder = nil;
    std::string fragLayoutKey;
    id<MTLBuffer> vertArgumentBuffers[2] = {nil, nil};
    uint64_t vertArgumentGeneration[2] = {UINT64_MAX, UINT64_MAX};
    id<MTLBuffer> fragArgumentBuffers[2] = {nil, nil};
    uint64_t fragArgumentGeneration[2] = {UINT64_MAX, UINT64_MAX};
};

class MetalCommandEncoder final : public CommandEncoder {
   public:
    MetalCommandEncoder(const Context& ctx, Bindless* bindless);
    ~MetalCommandEncoder() override;

    void setBindless(::Bindless* bindless) { bindless_ = bindless; }
    void commitWithCompletion(dispatch_semaphore_t fence);
    void submitFrameWithCompletion(dispatch_semaphore_t fence, id drawable);

    void reset() override;
    void begin() override;
    void end() override;

    void bindPipeline(const Pipeline& pipeline) override;
    void bindBindless(BindPoint bindPoint) override;
    void pushConstants(std::span<const std::byte> data) override;

    void dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) override;
    void dispatchIndirect(const Buffer& buffer, DeviceSize offset) override;
    void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) override;
    void drawIndirect(const Buffer& buffer, DeviceSize offset, uint32_t drawCount, uint32_t stride) override;
    void drawMeshTasks(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) override;
    void drawMeshTasksIndirect(const Buffer& buffer, DeviceSize offset, uint32_t drawCount, uint32_t stride) override;

    void setViewport(const Viewport& viewport) override;
    void setScissor(const Rect2D& rect) override;
    void beginRendering(const RenderingDesc& desc) override;
    void endRendering() override;

    void copyBuffer(const Buffer& dst, const Buffer& src, std::span<const BufferCopy> regions) override;
    void fillBuffer(const Buffer& buffer, DeviceSize offset, DeviceSize size, uint32_t data) override;
    void updateBuffer(const Buffer& buffer, DeviceSize offset, std::span<const std::byte> data) override;
    void copyBufferToImage(const Buffer& src, const Image& dst, ImageState dstState,
                           std::span<const BufferImageCopy> regions) override;
    void copyImageToBuffer(const Image& src, ImageState srcState, const Buffer& dst,
                           std::span<const BufferImageCopy> regions) override;
    void blitImage(const Image& src, ImageState srcState, const Image& dst, ImageState dstState, Filter filter,
                   std::span<const ImageBlitRegion> regions) override;
    void clearColorImage(const Image& image, ImageState state, const std::array<float, 4>& color,
                         std::span<const SubresourceRange> ranges) override;
    void clearDepthStencilImage(const Image& image, ImageState state, float depth, uint32_t stencil,
                                std::span<const SubresourceRange> ranges) override;

    void buildAccelerationStructures(std::span<const AccelerationStructureBuildDesc> builds) override;
    void copyAccelerationStructure(const AccelerationStructure& src, const AccelerationStructure& dst) override;
    void writeAccelerationStructureCompactedSizes(std::span<const AccelerationStructure> structures,
                                                  const TimestampPool& pool, uint32_t firstQuery) override;

    void resetTimestamps(const TimestampPool& pool, uint32_t first, uint32_t count) override;
    void writeTimestamp(const TimestampPool& pool, uint32_t index) override;

    void pipelineBarriers(std::span<const BufferBarrier> buffers, std::span<const ImageBarrier> images,
                          std::span<const MemoryBarrier> memory) override;

   private:
    void ensureCommandBuffer();
    void ensureCompute();
    void ensureRender();
    void endCompute();
    void endRender();
    void endEncoders();
    void applyBindings();
    void commitCurrentAndWait();
    void ensurePushPool();

    const Context* ctx_;
    Bindless* bindless_ = nullptr;
    id<MTL4CommandAllocator> allocator_ = nil;
    id<MTL4CommandBuffer> cmd_ = nil;
    id<MTL4ComputeCommandEncoder> computeEnc_ = nil;
    id<MTL4RenderCommandEncoder> renderEnc_ = nil;
    id<MTL4ArgumentTable> table_ = nil;
    id<MTL4ArgumentTable> tableVert_ = nil;
    id<MTL4ArgumentTable> tableFrag_ = nil;
    id<MTLFence> fence_ = nil;
    bool fenceDirty_ = false;
    id<MTLBuffer> pushPool_ = nil;
    NSUInteger pushPoolUsed_ = 0;
    Pipeline pipeline_;
    MetalPipelineImpl* pipelineImpl_ = nullptr;
    std::vector<std::byte> pushData_;
    bool pushDirtyCompute_ = false;
    bool pushDirtyRender_ = false;
    bool bindlessRequested_ = false;
    bool pendingBarrier_ = false;
    uint32_t argumentParity_ = 0;
};

auto fillArgumentBuffer(const Context& ctx, MetalPipelineImpl& pipeline, Bindless& bindless, uint32_t parity)
    -> id<MTLBuffer>;

auto fillStageArgumentBuffer(const Context& ctx, const std::string& layoutKey, id<MTLFunction> function,
                             id<MTLArgumentEncoder>& encoderSlot, id<MTLBuffer> buffers[2], uint64_t generations[2],
                             Bindless& bindless, uint32_t parity) -> id<MTLBuffer>;

}  // namespace gfx::backend::metal
