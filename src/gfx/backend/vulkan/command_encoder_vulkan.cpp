#include "gfx/backend/vulkan/command_encoder_vulkan.hpp"

#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/mapping.hpp"
#include "gfx/bindless.hpp"
#include "vkwrapper.hpp"

#include <algorithm>
#include <vector>

using vkw::chk;

namespace gfx::backend::vulkan {

namespace {

auto vkBindPoint(BindPoint bindPoint) -> VkPipelineBindPoint {
    return bindPoint == BindPoint::Compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS;
}

auto vkLoadOp(LoadOp op) -> VkAttachmentLoadOp {
    switch (op) {
        case LoadOp::Clear: return VK_ATTACHMENT_LOAD_OP_CLEAR;
        case LoadOp::DontCare: return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        case LoadOp::Load: return VK_ATTACHMENT_LOAD_OP_LOAD;
    }
    return VK_ATTACHMENT_LOAD_OP_LOAD;
}

auto vkStoreOp(StoreOp op) -> VkAttachmentStoreOp {
    return op == StoreOp::DontCare ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
}

auto vkClearValue(const ClearValue& clear) -> VkClearValue {
    VkClearValue out{};
    if (clear.depthStencil) {
        out.depthStencil = {.depth = clear.depth, .stencil = clear.stencil};
    } else if (clear.useUint) {
        out.color = {.uint32 = {clear.colorUint[0], clear.colorUint[1], clear.colorUint[2], clear.colorUint[3]}};
    } else {
        out.color = {.float32 = {clear.colorFloat[0], clear.colorFloat[1], clear.colorFloat[2], clear.colorFloat[3]}};
    }
    return out;
}

auto vkGeometry(const AccelerationStructureGeometry& geometry) -> VkAccelerationStructureGeometryKHR {
    VkAccelerationStructureGeometryKHR out{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
    };
    if (geometry.kind == AccelerationStructureGeometry::Kind::Instances) {
        out.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        out.geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                                  .arrayOfPointers = VK_FALSE,
                                  .data = {.deviceAddress = geometry.instanceAddress}};
        return out;
    }
    out.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    out.geometry.triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                              .vertexFormat = toVkFormat(geometry.vertexFormat),
                              .vertexData = {.deviceAddress = geometry.vertexAddress},
                              .vertexStride = geometry.vertexStride,
                              .maxVertex = geometry.vertexCount - 1,
                              .indexType = geometry.indexType == IndexType::Uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32,
                              .indexData = {.deviceAddress = geometry.indexAddress}};
    VkGeometryFlagsKHR flags = 0;
    if (geometry.opaque) {
        flags |= VK_GEOMETRY_OPAQUE_BIT_KHR;
    }
    if (geometry.noDuplicateAnyHit) {
        flags |= VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
    }
    out.flags = flags;
    return out;
}

auto vkBuildInfo(const AccelerationStructureBuildDesc& desc, const VkAccelerationStructureGeometryKHR* geometry) -> VkAccelerationStructureBuildGeometryInfoKHR {
    VkBuildAccelerationStructureFlagsKHR flags = 0;
    if (desc.preferFastTrace) {
        flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    }
    if (desc.update || desc.allowUpdate) {
        flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    }
    if (desc.allowCompaction) {
        flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    }
    const bool topLevel = desc.geometry.kind == AccelerationStructureGeometry::Kind::Instances;
    return VkAccelerationStructureBuildGeometryInfoKHR{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = topLevel ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        .flags = flags,
        .mode = desc.update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .srcAccelerationStructure = vkAccelerationStructure(desc.src),
        .dstAccelerationStructure = vkAccelerationStructure(desc.dst),
        .geometryCount = 1,
        .pGeometries = geometry,
        .scratchData = {.deviceAddress = desc.scratch},
    };
}

}

VulkanCommandEncoder::VulkanCommandEncoder(VkCommandBuffer cmd, const Context& ctx, ::Bindless* bindless)
    : cmd_(cmd), ctx_(&ctx), bindless_(bindless) {}

void VulkanCommandEncoder::reset() {
    chk(vkResetCommandBuffer(cmd_, 0));
}

void VulkanCommandEncoder::begin() {
    const VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    chk(vkBeginCommandBuffer(cmd_, &beginInfo));
}

void VulkanCommandEncoder::end() {
    chk(vkEndCommandBuffer(cmd_));
}

void VulkanCommandEncoder::bindPipeline(const Pipeline& pipeline) {
    vkCmdBindPipeline(cmd_, pipelineIsCompute(pipeline) ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS,
                      vkPipeline(pipeline));
}

void VulkanCommandEncoder::bindBindless(BindPoint bindPoint) {
    const VkDescriptorSet set = reinterpret_cast<VkDescriptorSet>(vkBindlessSet(*bindless_));
    const VkPipelineLayout layout = reinterpret_cast<VkPipelineLayout>(vkBindlessLayout(*bindless_));
    vkCmdBindDescriptorSets(cmd_, vkBindPoint(bindPoint), layout, 0, 1, &set, 0, nullptr);
}

void VulkanCommandEncoder::pushConstants(std::span<const std::byte> data) {
    const VkPipelineLayout layout = reinterpret_cast<VkPipelineLayout>(vkBindlessLayout(*bindless_));
    vkCmdPushConstants(cmd_, layout, VK_SHADER_STAGE_ALL, 0, static_cast<uint32_t>(data.size()), data.data());
}

void VulkanCommandEncoder::dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) {
    vkCmdDispatch(cmd_, groupsX, groupsY, groupsZ);
}

void VulkanCommandEncoder::dispatchIndirect(const Buffer& buffer, DeviceSize offset) {
    vkCmdDispatchIndirect(cmd_, vkBuffer(buffer), static_cast<VkDeviceSize>(offset));
}

void VulkanCommandEncoder::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                                uint32_t firstInstance) {
    vkCmdDraw(cmd_, vertexCount, instanceCount, firstVertex, firstInstance);
}

void VulkanCommandEncoder::drawIndirect(const Buffer& buffer, DeviceSize offset, uint32_t drawCount, uint32_t stride) {
    vkCmdDrawIndirect(cmd_, vkBuffer(buffer), offset, drawCount, stride);
}

void VulkanCommandEncoder::drawMeshTasks(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) {
    vkCmdDrawMeshTasksEXT(cmd_, groupsX, groupsY, groupsZ);
}

void VulkanCommandEncoder::drawMeshTasksIndirect(const Buffer& buffer, DeviceSize offset, uint32_t drawCount,
                                                 uint32_t stride) {
    vkCmdDrawMeshTasksIndirectEXT(cmd_, vkBuffer(buffer), offset, drawCount, stride);
}

void VulkanCommandEncoder::setViewport(const Viewport& viewport) {
    const VkViewport vkViewport{.x = viewport.x,
                                .y = viewport.y,
                                .width = viewport.width,
                                .height = viewport.height,
                                .minDepth = viewport.minDepth,
                                .maxDepth = viewport.maxDepth};
    vkCmdSetViewport(cmd_, 0, 1, &vkViewport);
}

void VulkanCommandEncoder::setScissor(const Rect2D& rect) {
    const VkRect2D scissor{
        .offset = {.x = rect.offset.x, .y = rect.offset.y},
        .extent = {.width = rect.extent.width, .height = rect.extent.height},
    };
    vkCmdSetScissor(cmd_, 0, 1, &scissor);
}

void VulkanCommandEncoder::beginRendering(const RenderingDesc& desc) {
    std::array<VkRenderingAttachmentInfo, 4> colorAttachments{};
    for (uint32_t i = 0; i < desc.colorAttachmentCount; ++i) {
        const RenderingAttachment& attachment = desc.colorAttachments[i];
        colorAttachments[i] = VkRenderingAttachmentInfo{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = vkImageView(attachment.view),
            .imageLayout = toVkImageState(attachment.layout),
            .loadOp = vkLoadOp(attachment.loadOp),
            .storeOp = vkStoreOp(attachment.storeOp),
            .clearValue = vkClearValue(attachment.clear),
        };
    }
    VkRenderingAttachmentInfo depthAttachment{};
    const VkRenderingInfo info{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {.offset = {.x = desc.area.offset.x, .y = desc.area.offset.y},
                       .extent = {.width = desc.area.extent.width, .height = desc.area.extent.height}},
        .layerCount = desc.layerCount,
        .colorAttachmentCount = desc.colorAttachmentCount,
        .pColorAttachments = colorAttachments.data(),
        .pDepthAttachment = desc.depthAttachment.has_value() ? &depthAttachment : nullptr,
    };
    if (desc.depthAttachment.has_value()) {
        const RenderingAttachment& attachment = *desc.depthAttachment;
        depthAttachment = VkRenderingAttachmentInfo{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = vkImageView(attachment.view),
            .imageLayout = toVkImageState(attachment.layout),
            .loadOp = vkLoadOp(attachment.loadOp),
            .storeOp = vkStoreOp(attachment.storeOp),
            .clearValue = vkClearValue(attachment.clear),
        };
    }
    vkCmdBeginRendering(cmd_, &info);
}

void VulkanCommandEncoder::endRendering() {
    vkCmdEndRendering(cmd_);
}

void VulkanCommandEncoder::copyBuffer(const Buffer& dst, const Buffer& src, std::span<const BufferCopy> regions) {
    std::vector<VkBufferCopy> vkRegions;
    vkRegions.reserve(regions.size());
    for (const BufferCopy& region : regions) {
        vkRegions.push_back(VkBufferCopy{.srcOffset = region.srcOffset, .dstOffset = region.dstOffset, .size = region.size});
    }
    vkCmdCopyBuffer(cmd_, vkBuffer(src), vkBuffer(dst), static_cast<uint32_t>(vkRegions.size()), vkRegions.data());
}

void VulkanCommandEncoder::fillBuffer(const Buffer& buffer, DeviceSize offset, DeviceSize size, uint32_t data) {
    vkCmdFillBuffer(cmd_, vkBuffer(buffer), offset, size, data);
}

void VulkanCommandEncoder::updateBuffer(const Buffer& buffer, DeviceSize offset, std::span<const std::byte> data) {
    vkCmdUpdateBuffer(cmd_, vkBuffer(buffer), offset, static_cast<VkDeviceSize>(data.size()), data.data());
}

namespace {

auto vkBufferImageCopies(std::span<const BufferImageCopy> regions) -> std::vector<VkBufferImageCopy> {
    std::vector<VkBufferImageCopy> out;
    out.reserve(regions.size());
    for (const BufferImageCopy& region : regions) {
        out.push_back(VkBufferImageCopy{
            .bufferOffset = region.bufferOffset,
            .bufferRowLength = region.bufferRowLength,
            .bufferImageHeight = region.bufferImageHeight,
            .imageSubresource = {.aspectMask = toVkAspect(region.aspect),
                                 .mipLevel = region.mipLevel,
                                 .baseArrayLayer = region.baseArrayLayer,
                                 .layerCount = region.layerCount},
            .imageOffset = {.x = 0, .y = 0, .z = 0},
            .imageExtent = {.width = region.extent.width, .height = region.extent.height, .depth = region.extent.depth},
        });
    }
    return out;
}

}

void VulkanCommandEncoder::copyBufferToImage(const Buffer& src, const Image& dst, ImageState dstState,
                                             std::span<const BufferImageCopy> regions) {
    const std::vector<VkBufferImageCopy> vkRegions = vkBufferImageCopies(regions);
    vkCmdCopyBufferToImage(cmd_, vkBuffer(src), vkImage(dst), toVkImageState(dstState),
                           static_cast<uint32_t>(vkRegions.size()), vkRegions.data());
}

void VulkanCommandEncoder::copyImageToBuffer(const Image& src, ImageState srcState, const Buffer& dst,
                                             std::span<const BufferImageCopy> regions) {
    const std::vector<VkBufferImageCopy> vkRegions = vkBufferImageCopies(regions);
    vkCmdCopyImageToBuffer(cmd_, vkImage(src), toVkImageState(srcState), vkBuffer(dst),
                           static_cast<uint32_t>(vkRegions.size()), vkRegions.data());
}

void VulkanCommandEncoder::blitImage(const Image& src, ImageState srcState, const Image& dst, ImageState dstState,
                                     Filter filter, std::span<const ImageBlitRegion> regions) {
    std::vector<VkImageBlit2> vkRegions;
    vkRegions.reserve(regions.size());
    for (const ImageBlitRegion& region : regions) {
        const VkImageSubresourceRange srcRange = toVkSubresourceRange(region.srcRange);
        const VkImageSubresourceRange dstRange = toVkSubresourceRange(region.dstRange);
        vkRegions.push_back(VkImageBlit2{
            .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
            .srcSubresource = {.aspectMask = srcRange.aspectMask,
                               .mipLevel = srcRange.baseMipLevel,
                               .baseArrayLayer = srcRange.baseArrayLayer,
                               .layerCount = srcRange.layerCount},
            .srcOffsets = {{region.srcOffset.x, region.srcOffset.y, region.srcOffset.z},
                           {region.srcOffset.x + static_cast<int32_t>(region.srcExtent.width),
                            region.srcOffset.y + static_cast<int32_t>(region.srcExtent.height),
                            region.srcOffset.z + static_cast<int32_t>(region.srcExtent.depth)}},
            .dstSubresource = {.aspectMask = dstRange.aspectMask,
                               .mipLevel = dstRange.baseMipLevel,
                               .baseArrayLayer = dstRange.baseArrayLayer,
                               .layerCount = dstRange.layerCount},
            .dstOffsets = {{region.dstOffset.x, region.dstOffset.y, region.dstOffset.z},
                           {region.dstOffset.x + static_cast<int32_t>(region.dstExtent.width),
                            region.dstOffset.y + static_cast<int32_t>(region.dstExtent.height),
                            region.dstOffset.z + static_cast<int32_t>(region.dstExtent.depth)}},
        });
    }
    const VkBlitImageInfo2 info{
        .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
        .srcImage = vkImage(src),
        .srcImageLayout = toVkImageState(srcState),
        .dstImage = vkImage(dst),
        .dstImageLayout = toVkImageState(dstState),
        .regionCount = static_cast<uint32_t>(vkRegions.size()),
        .pRegions = vkRegions.data(),
        .filter = toVkFilter(filter),
    };
    vkCmdBlitImage2(cmd_, &info);
}

void VulkanCommandEncoder::clearColorImage(const Image& image, ImageState state, const std::array<float, 4>& color,
                                           std::span<const SubresourceRange> ranges) {
    std::vector<VkImageSubresourceRange> vkRanges;
    vkRanges.reserve(ranges.size());
    for (const SubresourceRange& range : ranges) {
        vkRanges.push_back(toVkSubresourceRange(range));
    }
    const VkClearColorValue clear{.float32 = {color[0], color[1], color[2], color[3]}};
    vkCmdClearColorImage(cmd_, vkImage(image), toVkImageState(state), &clear, static_cast<uint32_t>(vkRanges.size()),
                         vkRanges.data());
}

void VulkanCommandEncoder::clearDepthStencilImage(const Image& image, ImageState state, float depth, uint32_t stencil,
                                                  std::span<const SubresourceRange> ranges) {
    std::vector<VkImageSubresourceRange> vkRanges;
    vkRanges.reserve(ranges.size());
    for (const SubresourceRange& range : ranges) {
        vkRanges.push_back(toVkSubresourceRange(range));
    }
    const VkClearDepthStencilValue clear{.depth = depth, .stencil = stencil};
    vkCmdClearDepthStencilImage(cmd_, vkImage(image), toVkImageState(state), &clear,
                                static_cast<uint32_t>(vkRanges.size()), vkRanges.data());
}

void VulkanCommandEncoder::buildAccelerationStructures(std::span<const AccelerationStructureBuildDesc> builds) {
    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePtrs;
    geometries.reserve(builds.size());
    infos.reserve(builds.size());
    ranges.reserve(builds.size());
    rangePtrs.reserve(builds.size());
    for (const AccelerationStructureBuildDesc& desc : builds) {
        geometries.push_back(vkGeometry(desc.geometry));
    }
    for (size_t i = 0; i < builds.size(); ++i) {
        infos.push_back(vkBuildInfo(builds[i], &geometries[i]));
        ranges.push_back(VkAccelerationStructureBuildRangeInfoKHR{.primitiveCount = builds[i].primitiveCount});
    }
    for (const auto& range : ranges) {
        rangePtrs.push_back(&range);
    }
    vkCmdBuildAccelerationStructuresKHR(cmd_, static_cast<uint32_t>(infos.size()), infos.data(), rangePtrs.data());
}

void VulkanCommandEncoder::copyAccelerationStructure(const AccelerationStructure& src, const AccelerationStructure& dst) {
    const VkCopyAccelerationStructureInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
        .src = vkAccelerationStructure(src),
        .dst = vkAccelerationStructure(dst),
        .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR,
    };
    vkCmdCopyAccelerationStructureKHR(cmd_, &info);
}

void VulkanCommandEncoder::writeAccelerationStructureCompactedSizes(std::span<const AccelerationStructure> structures,
                                                                    const TimestampPool& pool, uint32_t firstQuery) {
    std::vector<VkAccelerationStructureKHR> handles;
    handles.reserve(structures.size());
    for (const AccelerationStructure& structure : structures) {
        handles.push_back(vkAccelerationStructure(structure));
    }
    vkCmdWriteAccelerationStructuresPropertiesKHR(cmd_, static_cast<uint32_t>(handles.size()), handles.data(),
                                                  VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                                  vkTimestampPool(pool), firstQuery);
}

void VulkanCommandEncoder::resetTimestamps(const TimestampPool& pool, uint32_t first, uint32_t count) {
    vkCmdResetQueryPool(cmd_, vkTimestampPool(pool), first, count);
}

void VulkanCommandEncoder::writeTimestamp(const TimestampPool& pool, uint32_t index) {
    vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, vkTimestampPool(pool), index);
}

void VulkanCommandEncoder::pipelineBarriers(std::span<const BufferBarrier> buffers,
                                            std::span<const ImageBarrier> images, std::span<const MemoryBarrier> memory) {
    std::vector<VkBufferMemoryBarrier2> vkBuffers;
    vkBuffers.reserve(buffers.size());
    for (const BufferBarrier& barrier : buffers) {
        vkBuffers.push_back(VkBufferMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = toVkStage(barrier.srcStage),
            .srcAccessMask = toVkAccess(barrier.srcAccess),
            .dstStageMask = toVkStage(barrier.dstStage),
            .dstAccessMask = toVkAccess(barrier.dstAccess),
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = vkBuffer(*barrier.buffer),
            .offset = barrier.offset,
            .size = barrier.size,
        });
    }
    std::vector<VkImageMemoryBarrier2> vkImages;
    vkImages.reserve(images.size());
    for (const ImageBarrier& barrier : images) {
        vkImages.push_back(VkImageMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = toVkStage(barrier.srcStage),
            .srcAccessMask = toVkAccess(barrier.srcAccess),
            .dstStageMask = toVkStage(barrier.dstStage),
            .dstAccessMask = toVkAccess(barrier.dstAccess),
            .oldLayout = toVkImageState(barrier.oldState),
            .newLayout = toVkImageState(barrier.newState),
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = vkImage(*barrier.image),
            .subresourceRange = toVkSubresourceRange(barrier.range),
        });
    }
    std::vector<VkMemoryBarrier2> vkMemory;
    vkMemory.reserve(memory.size());
    for (const MemoryBarrier& barrier : memory) {
        vkMemory.push_back(VkMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = toVkStage(barrier.srcStage),
            .srcAccessMask = toVkAccess(barrier.srcAccess),
            .dstStageMask = toVkStage(barrier.dstStage),
            .dstAccessMask = toVkAccess(barrier.dstAccess),
        });
    }
    const VkDependencyInfo dep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = static_cast<uint32_t>(vkMemory.size()),
        .pMemoryBarriers = vkMemory.data(),
        .bufferMemoryBarrierCount = static_cast<uint32_t>(vkBuffers.size()),
        .pBufferMemoryBarriers = vkBuffers.data(),
        .imageMemoryBarrierCount = static_cast<uint32_t>(vkImages.size()),
        .pImageMemoryBarriers = vkImages.data(),
    };
    vkCmdPipelineBarrier2(cmd_, &dep);
}

auto vkTimestampPool(const TimestampPool& pool) -> VkQueryPool {
    return pool.impl ? std::static_pointer_cast<TimestampPoolImpl>(pool.impl)->pool : VK_NULL_HANDLE;
}

}

namespace gfx {

auto createAccelerationStructure(const Context& ctx, const Buffer& buffer, DeviceSize offset, DeviceSize size,
                                 AccelerationStructureType type) -> AccelerationStructure {
    const VkAccelerationStructureCreateInfoKHR ci{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = backend::vulkan::vkBuffer(buffer),
        .offset = offset,
        .size = size,
        .type = type == AccelerationStructureType::TopLevel ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                                                             : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
    };
    const VkDevice device = vkDevice(ctx);
    vkw::AccelerationStructure as = vkw::create<vkw::AccelerationStructure>(device, ci, vkCreateAccelerationStructureKHR);
    const VkAccelerationStructureDeviceAddressInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .accelerationStructure = as.get(),
    };
    const DeviceAddress addr = vkGetAccelerationStructureDeviceAddressKHR(device, &info);
    return backend::vulkan::makeAccelerationStructureHandle(std::move(as), addr, size);
}

auto accelerationStructureBuildSizes(const Context& ctx, const AccelerationStructureSizeQuery& query)
    -> AccelerationStructureBuildSizes {
    const AccelerationStructureGeometry geometry = query.geometry;
    const VkAccelerationStructureGeometryKHR vkGeometryInstance = backend::vulkan::vkGeometry(geometry);
    const AccelerationStructureBuildDesc desc{
        .update = query.update,
        .preferFastTrace = true,
        .geometry = geometry,
        .primitiveCount = query.primitiveCount,
    };
    const VkAccelerationStructureBuildGeometryInfoKHR info =
        backend::vulkan::vkBuildInfo(desc, &vkGeometryInstance);
    VkAccelerationStructureBuildSizesInfoKHR sizes{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
    };
    const uint32_t primitiveCount = query.primitiveCount;
    vkGetAccelerationStructureBuildSizesKHR(vkDevice(ctx), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &info, &primitiveCount, &sizes);
    return AccelerationStructureBuildSizes{
        .accelerationStructureSize = sizes.accelerationStructureSize,
        .buildScratchSize = sizes.buildScratchSize,
        .updateScratchSize = sizes.updateScratchSize,
    };
}

auto createTimestampPool(const Context& ctx, uint32_t count) -> TimestampPool {
    const VkQueryPoolCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = count,
    };
    const VkDevice device = vkDevice(ctx);
    VkQueryPool pool = VK_NULL_HANDLE;
    vkw::chk(vkCreateQueryPool(device, &ci, nullptr, &pool));
    auto impl = std::make_shared<backend::vulkan::TimestampPoolImpl>();
    impl->device = device;
    impl->pool = pool;
    return TimestampPool{.impl = impl};
}

auto destroyTimestampPool(const TimestampPool& pool) -> void {
    if (!pool.impl) {
        return;
    }
    const auto& impl = std::static_pointer_cast<backend::vulkan::TimestampPoolImpl>(pool.impl);
    if (impl->pool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(impl->device, impl->pool, nullptr);
    }
}

auto readTimestamps(const TimestampPool& pool, uint32_t first, std::span<uint64_t> values) -> bool {
    if (!pool.impl) {
        return false;
    }
    const auto& impl = std::static_pointer_cast<backend::vulkan::TimestampPoolImpl>(pool.impl);
    const VkResult result = vkGetQueryPoolResults(impl->device, impl->pool, first, static_cast<uint32_t>(values.size()),
                                                  values.size() * sizeof(uint64_t), values.data(), sizeof(uint64_t),
                                                  VK_QUERY_RESULT_64_BIT);
    return result == VK_SUCCESS;
}

auto accelerationStructureScratchAlignment(const Context& ctx) -> uint64_t {
    return std::max<uint64_t>(1, vulkanImpl(ctx).asProps.minAccelerationStructureScratchOffsetAlignment);
}

auto createAccelerationStructureSizePool(const Context& ctx, uint32_t count) -> TimestampPool {
    const VkQueryPoolCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        .queryCount = count,
    };
    const VkDevice device = vkDevice(ctx);
    VkQueryPool pool = VK_NULL_HANDLE;
    vkw::chk(vkCreateQueryPool(device, &ci, nullptr, &pool));
    auto impl = std::make_shared<backend::vulkan::TimestampPoolImpl>();
    impl->device = device;
    impl->pool = pool;
    return TimestampPool{.impl = impl};
}

auto readAccelerationStructureSizes(const TimestampPool& pool, std::span<uint64_t> values) -> bool {
    if (!pool.impl) {
        return false;
    }
    const auto& impl = std::static_pointer_cast<backend::vulkan::TimestampPoolImpl>(pool.impl);
    const VkResult result = vkGetQueryPoolResults(impl->device, impl->pool, 0, static_cast<uint32_t>(values.size()),
                                                  values.size() * sizeof(uint64_t), values.data(), sizeof(uint64_t),
                                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    return result == VK_SUCCESS;
}

}
