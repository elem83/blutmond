#include "gfx/resources.hpp"

#include <cstring>

#include "gfx/barrier.hpp"

#include <algorithm>
#include <bit>

using vkw::chk;

auto createBuffer(const Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage, MemKind kind) -> Buffer {
    const VkBufferCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    };
    VmaAllocationCreateInfo alloc{.usage = VMA_MEMORY_USAGE_AUTO};
    switch (kind) {
        case MemKind::Device:
            alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            break;
        case MemKind::HostSequential:
            alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            break;
        case MemKind::Readback:
            alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            break;
    }
    VkBuffer raw = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VmaAllocationInfo info{};
    chk(vmaCreateBuffer(ctx.vma.get(), &ci, &alloc, &raw, &allocation, &info));

    Buffer out;
    out.buf = vkw::VmaBuffer{raw, allocation, ctx.vma.get()};
    out.size = size;
    out.mapped = info.pMappedData;
    const VkBufferDeviceAddressInfo addrInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = raw};
    out.addr = vkGetBufferDeviceAddress(ctx.device.get(), &addrInfo);
    return out;
}

void flushBuffer(const Context& ctx, const Buffer& buffer, VkDeviceSize offset, VkDeviceSize size) {
    chk(vmaFlushAllocation(ctx.vma.get(), buffer.buf.allocation(), offset, size));
}

void invalidateBuffer(const Context& ctx, const Buffer& buffer, VkDeviceSize offset, VkDeviceSize size) {
    chk(vmaInvalidateAllocation(ctx.vma.get(), buffer.buf.allocation(), offset, size));
}

auto blockBytesOf(VkFormat format) -> uint32_t {
    switch (format) {
        case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
        case VK_FORMAT_BC4_SNORM_BLOCK:
            return 8;
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
        case VK_FORMAT_BC5_SNORM_BLOCK:
        case VK_FORMAT_BC6H_UFLOAT_BLOCK:
        case VK_FORMAT_BC6H_SFLOAT_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK:
        case VK_FORMAT_BC7_SRGB_BLOCK:
            return 16;
        default:
            return 0;
    }
}

auto isBlockCompressed(VkFormat format) -> bool {
    return blockBytesOf(format) != 0;
}

auto blockMipBytes(VkFormat format, uint32_t width, uint32_t height, uint32_t level) -> uint64_t {
    const uint32_t block = blockBytesOf(format);
    if (block == 0) {
        return 0;
    }
    const uint64_t w = std::max((width >> level), 1U);
    const uint64_t h = std::max((height >> level), 1U);
    return ((w + 3) / 4) * ((h + 3) / 4) * block;
}

auto blockChainBytes(VkFormat format, uint32_t width, uint32_t height, uint32_t mips) -> uint64_t {
    uint64_t total = 0;
    for (uint32_t level = 0; level < mips; ++level) {
        total += blockMipBytes(format, width, height, level);
    }
    return total;
}

auto formatPixelBytes(VkFormat format) -> uint64_t {
    switch (format) {
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_SNORM:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SRGB:
            return 1;
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8_SRGB:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_D16_UNORM:
            return 2;
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SNORM:
        case VK_FORMAT_B8G8R8A8_UINT:
        case VK_FORMAT_B8G8R8A8_SINT:
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT:
            return 4;
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return 8;
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            return 16;
        default:
            return 4;
    }
}

auto aspectOf(VkFormat format) -> VkImageAspectFlags {
    switch (format) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D32_SFLOAT:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
        case VK_FORMAT_S8_UINT:
            return VK_IMAGE_ASPECT_STENCIL_BIT;
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

auto mipCount(VkExtent3D extent) -> uint32_t {
    const uint32_t largest = std::max({extent.width, extent.height, extent.depth, 1U});
    return static_cast<uint32_t>(std::bit_width(largest));
}

auto Image::subresourceRange() const -> VkImageSubresourceRange {
    return {.aspectMask = aspectOf(desc.format),
            .baseMipLevel = 0,
            .levelCount = desc.mips,
            .baseArrayLayer = 0,
            .layerCount = desc.layers};
}

auto createImage(const Context& ctx, const ImageDesc& requested) -> Image {
    ImageDesc desc = requested;
    if (desc.mips > 1) {
        desc.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    const bool is3d = desc.viewType == VK_IMAGE_VIEW_TYPE_3D;
    const VkImageCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = desc.flags,
        .imageType = is3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
        .format = desc.format,
        .extent = desc.extent,
        .mipLevels = desc.mips,
        .arrayLayers = desc.layers,
        .samples = desc.samples,
        .tiling = desc.tiling,
        .usage = desc.usage,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    // Render targets and storage images get their own allocation (the driver may compress them).
    const bool dedicated =
        (desc.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_STORAGE_BIT)) != 0;
    const VmaAllocationCreateInfo alloc{
        .flags = dedicated ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT : VmaAllocationCreateFlags{0},
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };

    Image out;
    out.desc = desc;
    out.img = vkw::createVmaImage(ctx.vma.get(), ci, alloc);
    out.view = createImageView(ctx, out.img.get(), desc);
    return out;
}

auto createImageView(const Context& ctx, VkImage image, const ImageDesc& desc) -> vkw::ImageView {
    // Views of combined depth/stencil formats must pick one aspect: depth.
    VkImageAspectFlags viewAspect = aspectOf(desc.format);
    if ((viewAspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0) {
        viewAspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    const VkImageViewCreateInfo viewCI{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image,
        .viewType = desc.viewType,
        .format = desc.format,
        .subresourceRange = {.aspectMask = viewAspect,
                             .baseMipLevel = 0,
                             .levelCount = desc.mips,
                             .baseArrayLayer = 0,
                             .layerCount = desc.layers},
    };
    return vkw::create<vkw::ImageView>(ctx.device.get(), viewCI, vkCreateImageView);
}

ScreenImage::ScreenImage(const Context& ctx, const ImageDesc& desc, VkExtent2D extent) : ctx_(&ctx) {
    image_.desc = desc;
    resize(extent);
}

ScreenImage::ScreenImage(const ImageDesc& desc, const VkExtent2D extent) : ctx_(nullptr) {
    image_.desc = desc;
    image_.desc.extent = {.width = extent.width, .height = extent.height, .depth = 1};
}

void ScreenImage::resize(VkExtent2D extent) {
    ImageDesc desc = image_.desc;
    desc.extent = {.width = extent.width, .height = extent.height, .depth = 1};
    image_ = Image{};  // release the old image before allocating the new one
    image_ = createImage(*ctx_, desc);
}

void generateMips(VkCommandBuffer cmd, const Image& image) {
    const ImageDesc& d = image.desc;
    const VkImageAspectFlags aspect = aspectOf(d.format);
    auto levelRange = [&](uint32_t level) {
        return VkImageSubresourceRange{
            .aspectMask = aspect, .baseMipLevel = level, .levelCount = 1, .baseArrayLayer = 0, .layerCount = d.layers};
    };
    auto dim = [](uint32_t v, uint32_t level) { return static_cast<int32_t>(std::max(v >> level, 1U)); };

    for (uint32_t level = 1; level < d.mips; ++level) {
        // Level-1 was just written (copy or previous blit): make it a blit source.
        imageBarrier(cmd, image.handle(), levelRange(level - 1), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT);

        const VkImageBlit2 region{
            .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
            .srcSubresource = {.aspectMask = aspect,
                               .mipLevel = level - 1,
                               .baseArrayLayer = 0,
                               .layerCount = d.layers},
            .srcOffsets = {{.x = 0, .y = 0, .z = 0},
                           {.x = dim(d.extent.width, level - 1),
                            .y = dim(d.extent.height, level - 1),
                            .z = dim(d.extent.depth, level - 1)}},
            .dstSubresource = {.aspectMask = aspect, .mipLevel = level, .baseArrayLayer = 0, .layerCount = d.layers},
            .dstOffsets = {{.x = 0, .y = 0, .z = 0},
                           {.x = dim(d.extent.width, level),
                            .y = dim(d.extent.height, level),
                            .z = dim(d.extent.depth, level)}},
        };
        const VkBlitImageInfo2 blit{
            .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
            .srcImage = image.handle(),
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = image.handle(),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &region,
            .filter = VK_FILTER_LINEAR,
        };
        vkCmdBlitImage2(cmd, &blit);

        imageBarrier(cmd, image.handle(), levelRange(level - 1), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, 0,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    }
    // The last level was only ever written.
    imageBarrier(cmd, image.handle(), levelRange(d.mips - 1), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
}

namespace {
constexpr VkDeviceSize kStagingAlignment = 16;

auto alignUp(VkDeviceSize v, VkDeviceSize a) -> VkDeviceSize {
    return (v + a - 1) / a * a;
}
}  // namespace

UploadContext::UploadContext(const Context& ctx, VkDeviceSize initialStagingBytes) : ctx_(&ctx) {
    const VkDevice device = ctx.device.get();
    const VkCommandPoolCreateInfo poolCI{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx.queueFamily,
    };
    pool_ = vkw::create<vkw::CommandPool>(device, poolCI, vkCreateCommandPool);
    const VkCommandBufferAllocateInfo allocInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool_.get(),
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    chk(vkAllocateCommandBuffers(device, &allocInfo, &cmd_));
    const VkFenceCreateInfo fenceCI{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fence_ = vkw::create<vkw::Fence>(device, fenceCI, vkCreateFence);
    staging_ = createBuffer(ctx, std::max(initialStagingBytes, kStagingAlignment), 0, MemKind::HostSequential);
}

auto UploadContext::cmd() -> VkCommandBuffer {
    if (!recording_) {
        chk(vkResetCommandBuffer(cmd_, 0));
        const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                             .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        chk(vkBeginCommandBuffer(cmd_, &begin));
        recording_ = true;
    }
    return cmd_;
}

void UploadContext::flush() {
    if (!recording_) {
        used_ = 0;
        return;
    }
    chk(vkEndCommandBuffer(cmd_));
    recording_ = false;

    const VkCommandBufferSubmitInfo cmdInfo{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                                            .commandBuffer = cmd_};
    const VkSubmitInfo2 submit{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cmdInfo};
    const VkDevice device = ctx_->device.get();
    const VkFence fence = fence_.get();
    chk(vkQueueSubmit2(ctx_->queue, 1, &submit, fence));
    chk(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    chk(vkResetFences(device, 1, &fence));
    used_ = 0;
}

auto UploadContext::stage(std::span<const std::byte> data) -> Region {
    const VkDeviceSize size = data.size();
    VkDeviceSize offset = alignUp(used_, kStagingAlignment);
    if (offset + size > staging_.size) {
        flush();  // everything staged so far has been recorded by contract, so the buffer is free again
        offset = 0;
        if (size > staging_.size) {
            staging_ = Buffer{};  // old buffer is idle after flush()
            staging_ = createBuffer(*ctx_, std::bit_ceil(size), 0, MemKind::HostSequential);
        }
    }
    if (size != 0) {
        std::memcpy(static_cast<std::byte*>(staging_.mapped) + offset, data.data(), size);
        flushBuffer(*ctx_, staging_, offset, size);
    }
    used_ = offset + size;
    return {.buffer = staging_.handle(), .offset = offset, .size = size};
}

void UploadContext::uploadBuffer(const Buffer& dst, VkDeviceSize dstOffset, std::span<const std::byte> data) {
    const Region src = stage(data);
    const VkCommandBuffer c = cmd();
    const VkBufferCopy copy{.srcOffset = src.offset, .dstOffset = dstOffset, .size = src.size};
    vkCmdCopyBuffer(c, src.buffer, dst.handle(), 1, &copy);
    const VkBufferMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = dst.handle(),
        .offset = dstOffset,
        .size = src.size,
    };
    const VkDependencyInfo dep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(c, &dep);
}

void UploadContext::uploadImage2D(const Image& dst, std::span<const std::byte> data) {
    chk(dst.desc.layers == 1);
    const Region src = stage(data);
    const VkCommandBuffer c = cmd();
    const VkImageAspectFlags aspect = aspectOf(dst.desc.format);
    imageBarrier(c, dst.handle(), dst.subresourceRange(), VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                 VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,  // copy now, blits (generateMips) later
                 VK_ACCESS_2_TRANSFER_WRITE_BIT);
    const VkBufferImageCopy region{
        .bufferOffset = src.offset,
        .imageSubresource = {.aspectMask = aspect, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
        .imageExtent = dst.desc.extent,
    };
    vkCmdCopyBufferToImage(c, src.buffer, dst.handle(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    if (dst.desc.mips > 1) {
        generateMips(c, dst);
    } else {
        imageBarrier(c, dst.handle(), dst.subresourceRange(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    }
}

void UploadContext::uploadImage2DCompressed(const Image& dst, std::span<const std::byte> data) {
    const VkFormat format = dst.desc.format;
    chk(dst.desc.layers == 1);
    chk(isBlockCompressed(format));
    const uint64_t expected = blockChainBytes(format, dst.desc.extent.width, dst.desc.extent.height, dst.desc.mips);
    chk(data.size() == expected);  // a short blob would upload garbage for the tail mips

    const Region src = stage(data);
    const VkCommandBuffer c = cmd();
    imageBarrier(c, dst.handle(), dst.subresourceRange(), VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                 VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    std::vector<VkBufferImageCopy> regions;
    regions.reserve(dst.desc.mips);
    uint64_t offset = 0;
    for (uint32_t level = 0; level < dst.desc.mips; ++level) {
        regions.push_back(VkBufferImageCopy{
            .bufferOffset = src.offset + offset,
            .imageSubresource =
                {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = level, .baseArrayLayer = 0, .layerCount = 1},
            .imageExtent = {.width = std::max(dst.desc.extent.width >> level, 1U),
                            .height = std::max(dst.desc.extent.height >> level, 1U),
                            .depth = 1},
        });
        offset += blockMipBytes(format, dst.desc.extent.width, dst.desc.extent.height, level);
    }
    vkCmdCopyBufferToImage(c, src.buffer, dst.handle(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           static_cast<uint32_t>(regions.size()), regions.data());

    imageBarrier(c, dst.handle(), dst.subresourceRange(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
}
