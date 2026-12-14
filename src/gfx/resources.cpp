#include "gfx/resources.hpp"

#include <cstring>

#include "gfx/backend/vulkan/command_encoder_vulkan.hpp"
#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/mapping.hpp"
#include "gfx/barrier.hpp"
#include "vkwrapper.hpp"

#include <algorithm>
#include <bit>
#include <vector>
#include <volk.h>

using vkw::chk;

namespace gfx {

auto createBuffer(const Context& ctx, DeviceSize size, BufferUsage usage, MemKind kind) -> Buffer {
    const VkBufferCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = backend::vulkan::toVkBufferUsage(usage) | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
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
    const VulkanContextImpl& raw = vulkanImpl(ctx);
    VkBuffer rawBuffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VmaAllocationInfo info{};
    chk(vmaCreateBuffer(raw.vma.get(), &ci, &alloc, &rawBuffer, &allocation, &info));

    Buffer out = backend::vulkan::makeBufferHandle(vkw::VmaBuffer{rawBuffer, allocation, raw.vma.get()});
    out.size = size;
    out.mapped = info.pMappedData;
    const VkBufferDeviceAddressInfo addrInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = rawBuffer};
    out.addr = vkGetBufferDeviceAddress(raw.device.get(), &addrInfo);
    return out;
}

void flushBuffer(const Context& ctx, const Buffer& buffer, DeviceSize offset, DeviceSize size) {
    const VulkanContextImpl& raw = vulkanImpl(ctx);
    const auto& impl = std::static_pointer_cast<backend::vulkan::BufferImpl>(buffer.impl);
    chk(vmaFlushAllocation(raw.vma.get(), impl->buf.allocation(), offset, size));
}

void invalidateBuffer(const Context& ctx, const Buffer& buffer, DeviceSize offset, DeviceSize size) {
    const VulkanContextImpl& raw = vulkanImpl(ctx);
    const auto& impl = std::static_pointer_cast<backend::vulkan::BufferImpl>(buffer.impl);
    chk(vmaInvalidateAllocation(raw.vma.get(), impl->buf.allocation(), offset, size));
}

auto createImage(const Context& ctx, const ImageDesc& requested) -> Image {
    ImageDesc desc = requested;
    if (desc.mips > 1) {
        desc.usage |= ImageUsage::TransferSrc | ImageUsage::TransferDst;
    }
    const bool is3d = desc.viewType == ViewType::View3D;
    const VkImageCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = is3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
        .format = backend::vulkan::toVkFormat(desc.format),
        .extent = {.width = desc.extent.width, .height = desc.extent.height, .depth = desc.extent.depth},
        .mipLevels = desc.mips,
        .arrayLayers = desc.layers,
        .samples = backend::vulkan::toVkSampleCount(desc.samples),
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = backend::vulkan::toVkImageUsage(desc.usage),
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const bool dedicated =
        (desc.usage & (ImageUsage::ColorAttachment | ImageUsage::DepthAttachment | ImageUsage::Storage)) != ImageUsage::None;
    const VmaAllocationCreateInfo alloc{
        .flags = dedicated ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT : VmaAllocationCreateFlags{0},
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };

    const VulkanContextImpl& raw = vulkanImpl(ctx);
    Image out = backend::vulkan::makeImageHandle(vkw::createVmaImage(raw.vma.get(), ci, alloc));
    out.desc = desc;
    out.view = createImageView(ctx, out, desc);
    return out;
}

auto createImageViewRange(const Context& ctx, const Image& image, const ImageDesc& desc, uint32_t baseMip,
                          uint32_t mipCount) -> ImageView {
    Aspect viewAspect = aspectOf(desc.format);
    if ((viewAspect & Aspect::Depth) != Aspect::None) {
        viewAspect = Aspect::Depth;
    }
    const VkImageViewCreateInfo viewCI{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = backend::vulkan::vkImage(image),
        .viewType = backend::vulkan::toVkViewType(desc.viewType),
        .format = backend::vulkan::toVkFormat(desc.format),
        .subresourceRange = {.aspectMask = backend::vulkan::toVkAspect(viewAspect),
                             .baseMipLevel = baseMip,
                             .levelCount = mipCount,
                             .baseArrayLayer = 0,
                             .layerCount = desc.layers},
    };
    return backend::vulkan::makeImageViewHandle(
        vkw::create<vkw::ImageView>(vulkanImpl(ctx).device.get(), viewCI, vkCreateImageView));
}

auto createImageView(const Context& ctx, const Image& image, const ImageDesc& desc) -> ImageView {
    Aspect viewAspect = aspectOf(desc.format);
    if ((viewAspect & Aspect::Depth) != Aspect::None) {
        viewAspect = Aspect::Depth;
    }
    const VkImageViewCreateInfo viewCI{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = backend::vulkan::vkImage(image),
        .viewType = backend::vulkan::toVkViewType(desc.viewType),
        .format = backend::vulkan::toVkFormat(desc.format),
        .subresourceRange = {.aspectMask = backend::vulkan::toVkAspect(viewAspect),
                             .baseMipLevel = 0,
                             .levelCount = desc.mips,
                             .baseArrayLayer = 0,
                             .layerCount = desc.layers},
    };
    return backend::vulkan::makeImageViewHandle(
        vkw::create<vkw::ImageView>(vulkanImpl(ctx).device.get(), viewCI, vkCreateImageView));
}

auto createSampler(const Context& ctx, const SamplerDesc& desc) -> Sampler {
    const VkSamplerCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = backend::vulkan::toVkFilter(desc.magFilter),
        .minFilter = backend::vulkan::toVkFilter(desc.minFilter),
        .mipmapMode = backend::vulkan::toVkMipmapMode(desc.mipmapMode),
        .addressModeU = backend::vulkan::toVkAddressMode(desc.addressU),
        .addressModeV = backend::vulkan::toVkAddressMode(desc.addressV),
        .addressModeW = backend::vulkan::toVkAddressMode(desc.addressW),
        .anisotropyEnable = desc.anisotropy ? VK_TRUE : VK_FALSE,
        .maxAnisotropy = desc.maxAnisotropy,
        .maxLod = desc.maxLod,
    };
    return backend::vulkan::makeSamplerHandle(
        vkw::create<vkw::Sampler>(vulkanImpl(ctx).device.get(), ci, vkCreateSampler));
}

ScreenImage::ScreenImage(const Context& ctx, const ImageDesc& desc, Extent2D extent) : ctx_(&ctx) {
    image_.desc = desc;
    resize(extent);
}

ScreenImage::ScreenImage(const ImageDesc& desc, Extent2D extent) : ctx_(nullptr) {
    image_.desc = desc;
    image_.desc.extent = {.width = extent.width, .height = extent.height, .depth = 1};
}

void ScreenImage::resize(Extent2D extent) {
    ImageDesc desc = image_.desc;
    desc.extent = {.width = extent.width, .height = extent.height, .depth = 1};
    image_ = Image{};
    image_ = createImage(*ctx_, desc);
}

namespace {

void generateMips(VkCommandBuffer cmd, const Image& image) {
    const ImageDesc& d = image.desc;
    const VkImageAspectFlags aspect = backend::vulkan::toVkAspect(aspectOf(d.format));
    const VkImage vkImage = backend::vulkan::vkImage(image);
    auto levelRange = [&](uint32_t level) {
        return VkImageSubresourceRange{
            .aspectMask = aspect, .baseMipLevel = level, .levelCount = 1, .baseArrayLayer = 0, .layerCount = d.layers};
    };
    auto dim = [](uint32_t v, uint32_t level) { return static_cast<int32_t>(std::max(v >> level, 1U)); };

    for (uint32_t level = 1; level < d.mips; ++level) {
        imageBarrier(cmd, vkImage, levelRange(level - 1), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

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
            .srcImage = vkImage,
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = vkImage,
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &region,
            .filter = VK_FILTER_LINEAR,
        };
        vkCmdBlitImage2(cmd, &blit);

        imageBarrier(cmd, vkImage, levelRange(level - 1), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, 0,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    }
    imageBarrier(cmd, vkImage, levelRange(d.mips - 1), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
}

constexpr DeviceSize kStagingAlignment = 16;

auto alignUp(DeviceSize v, DeviceSize a) -> DeviceSize {
    return (v + a - 1) / a * a;
}

}

struct UploadContext::Impl {
    vkw::CommandPool pool;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkw::Fence fence;
    Buffer staging;
    DeviceSize used = 0;
    bool recording = false;
    std::unique_ptr<backend::vulkan::VulkanCommandEncoder> encoderImpl;
};

UploadContext::UploadContext(const Context& ctx, DeviceSize initialStagingBytes) : impl_(std::make_unique<Impl>()), ctx_(&ctx) {
    const VulkanContextImpl& raw = vulkanImpl(ctx);
    const VkDevice device = raw.device.get();
    const VkCommandPoolCreateInfo poolCI{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = raw.queueFamily,
    };
    impl_->pool = vkw::create<vkw::CommandPool>(device, poolCI, vkCreateCommandPool);
    const VkCommandBufferAllocateInfo allocInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = impl_->pool.get(),
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    chk(vkAllocateCommandBuffers(device, &allocInfo, &impl_->cmd));
    const VkFenceCreateInfo fenceCI{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    impl_->fence = vkw::create<vkw::Fence>(device, fenceCI, vkCreateFence);
    impl_->staging = createBuffer(ctx, std::max(initialStagingBytes, kStagingAlignment), BufferUsage::None, MemKind::HostSequential);
    impl_->encoderImpl = std::make_unique<backend::vulkan::VulkanCommandEncoder>(impl_->cmd, ctx, nullptr);
}

UploadContext::~UploadContext() = default;

auto UploadContext::encoder() -> CommandEncoder& {
    if (!impl_->recording) {
        chk(vkResetCommandBuffer(impl_->cmd, 0));
        const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                             .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        chk(vkBeginCommandBuffer(impl_->cmd, &begin));
        impl_->recording = true;
    }
    return *impl_->encoderImpl;
}

void UploadContext::flush() {
    if (!impl_->recording) {
        impl_->used = 0;
        return;
    }
    chk(vkEndCommandBuffer(impl_->cmd));
    impl_->recording = false;

    const VkCommandBufferSubmitInfo cmdInfo{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                                            .commandBuffer = impl_->cmd};
    const VkSubmitInfo2 submit{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cmdInfo};
    const VulkanContextImpl& raw = vulkanImpl(*ctx_);
    const VkDevice device = raw.device.get();
    const VkFence fence = impl_->fence.get();
    chk(vkQueueSubmit2(raw.queue, 1, &submit, fence));
    chk(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    chk(vkResetFences(device, 1, &fence));
    impl_->used = 0;
}

auto UploadContext::stage(std::span<const std::byte> data) -> Region {
    const DeviceSize size = data.size();
    DeviceSize offset = alignUp(impl_->used, kStagingAlignment);
    if (offset + size > impl_->staging.size) {
        flush();
        offset = 0;
        if (size > impl_->staging.size) {
            impl_->staging = Buffer{};
            impl_->staging = createBuffer(*ctx_, std::bit_ceil(size), BufferUsage::None, MemKind::HostSequential);
        }
    }
    if (size != 0) {
        std::memcpy(static_cast<std::byte*>(impl_->staging.mapped) + offset, data.data(), size);
        flushBuffer(*ctx_, impl_->staging, offset, size);
    }
    impl_->used = offset + size;
    return {.buffer = impl_->staging, .offset = offset, .size = size};
}

void UploadContext::uploadBuffer(const Buffer& dst, DeviceSize dstOffset, std::span<const std::byte> data) {
    const Region src = stage(data);
    const VkCommandBuffer c = static_cast<backend::vulkan::VulkanCommandEncoder&>(encoder()).cmd();
    const VkBufferCopy copy{.srcOffset = src.offset, .dstOffset = dstOffset, .size = src.size};
    vkCmdCopyBuffer(c, backend::vulkan::vkBuffer(src.buffer), backend::vulkan::vkBuffer(dst), 1, &copy);
    const VkBufferMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = backend::vulkan::vkBuffer(dst),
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
    const VkCommandBuffer c = static_cast<backend::vulkan::VulkanCommandEncoder&>(encoder()).cmd();
    const VkImageAspectFlags aspect = backend::vulkan::toVkAspect(aspectOf(dst.desc.format));
    const VkImage vkDst = backend::vulkan::vkImage(dst);
    imageBarrier(c, vkDst, backend::vulkan::toVkSubresourceRange(dst.subresourceRange()), VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT);
    const VkBufferImageCopy region{
        .bufferOffset = src.offset,
        .imageSubresource = {.aspectMask = aspect, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
        .imageExtent = {.width = dst.desc.extent.width, .height = dst.desc.extent.height, .depth = dst.desc.extent.depth},
    };
    vkCmdCopyBufferToImage(c, backend::vulkan::vkBuffer(src.buffer), vkDst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    if (dst.desc.mips > 1) {
        generateMips(c, dst);
    } else {
        imageBarrier(c, vkDst, backend::vulkan::toVkSubresourceRange(dst.subresourceRange()),
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    }
}

void UploadContext::uploadImage2DCompressed(const Image& dst, std::span<const std::byte> data) {
    const Format format = dst.desc.format;
    chk(dst.desc.layers == 1);
    chk(isBlockCompressed(format));
    const uint64_t expected = blockChainBytes(format, dst.desc.extent.width, dst.desc.extent.height, dst.desc.mips);
    chk(data.size() == expected);

    const Region src = stage(data);
    const VkCommandBuffer c = static_cast<backend::vulkan::VulkanCommandEncoder&>(encoder()).cmd();
    const VkImage vkDst = backend::vulkan::vkImage(dst);
    imageBarrier(c, vkDst, backend::vulkan::toVkSubresourceRange(dst.subresourceRange()), VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT);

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
    vkCmdCopyBufferToImage(c, backend::vulkan::vkBuffer(src.buffer), vkDst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           static_cast<uint32_t>(regions.size()), regions.data());

    imageBarrier(c, vkDst, backend::vulkan::toVkSubresourceRange(dst.subresourceRange()),
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
}

}
