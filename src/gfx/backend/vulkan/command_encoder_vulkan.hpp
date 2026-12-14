#pragma once

#include "gfx/api/command_encoder.hpp"
#include "gfx/context.hpp"

#include <volk.h>

class Bindless;

namespace gfx {

namespace backend::vulkan {

class VulkanCommandEncoder final : public CommandEncoder {
   public:
    VulkanCommandEncoder(VkCommandBuffer cmd, const Context& ctx, ::Bindless* bindless);
    ~VulkanCommandEncoder() override = default;

    void setBindless(::Bindless* bindless) { bindless_ = bindless; }
    [[nodiscard]] auto cmd() const -> VkCommandBuffer { return cmd_; }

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

    void setViewport(float x, float y, float width, float height, float minDepth, float maxDepth) override;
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
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    const Context* ctx_ = nullptr;
    ::Bindless* bindless_ = nullptr;
};

struct TimestampPoolImpl {
    VkDevice device = VK_NULL_HANDLE;
    VkQueryPool pool = VK_NULL_HANDLE;
};

auto vkTimestampPool(const TimestampPool& pool) -> VkQueryPool;

}
}
