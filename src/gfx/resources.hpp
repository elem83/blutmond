#pragma once

#include <cstddef>
#include <cstdint>

#include "gfx/context.hpp"
#include "gfx/swapchain.hpp"
#include "vkwrapper.hpp"

#include <span>
#include <volk.h>

enum class MemKind {
    Device,          // device-local, not mapped
    HostSequential,  // host-visible + persistently mapped, sequential writes (staging, per-frame uploads)
    Readback,        // host-visible + persistently mapped, random access reads (screenshots, queries)
};

struct Buffer {
    vkw::VmaBuffer buf;
    VkDeviceAddress addr = 0;
    VkDeviceSize size = 0;
    void* mapped = nullptr;  // null for MemKind::Device

    auto handle() const -> VkBuffer {
        return buf.get();
    }
};

// Always adds SHADER_DEVICE_ADDRESS | TRANSFER_DST | TRANSFER_SRC to `usage`.
auto createBuffer(const Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage, MemKind kind) -> Buffer;

void flushBuffer(const Context& ctx, const Buffer& buffer, VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);
void invalidateBuffer(const Context& ctx, const Buffer& buffer, VkDeviceSize offset = 0,
                      VkDeviceSize size = VK_WHOLE_SIZE);

struct ImageDesc {
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent3D extent{};
    uint32_t mips = 1;
    uint32_t layers = 1;  // 6 for cube views
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageTiling tiling = VK_IMAGE_TILING_OPTIMAL;
    VkImageUsageFlags usage = 0;
    VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D;
    VkImageCreateFlags flags = 0;
};

struct Image {
    vkw::VmaImage img;
    vkw::ImageView view;  // covers all mips and layers
    ImageDesc desc;

    auto handle() const -> VkImage {
        return img.get();
    }
    auto subresourceRange() const -> VkImageSubresourceRange;
};

auto createImage(const Context& ctx, const ImageDesc& desc) -> Image;

// Full-mip/layer view of `image`. Combined depth/stencil formats use the depth aspect.
auto createImageView(const Context& ctx, VkImage image, const ImageDesc& desc) -> vkw::ImageView;

// Full mip chain length for an extent.
auto mipCount(VkExtent3D extent) -> uint32_t;
// Aspect of a format (depth / stencil / colour).
auto aspectOf(VkFormat format) -> VkImageAspectFlags;

// Bytes per pixel of a format (the estimate used for the transient byte accounting).
auto formatPixelBytes(VkFormat format) -> uint64_t;

auto blockBytesOf(VkFormat format) -> uint32_t;
auto isBlockCompressed(VkFormat format) -> bool;
auto blockMipBytes(VkFormat format, uint32_t width, uint32_t height, uint32_t level) -> uint64_t;
auto blockChainBytes(VkFormat format, uint32_t width, uint32_t height, uint32_t mips) -> uint64_t;

class ScreenImage final : public ScreenResources {
   public:
    // desc.extent is ignored (the width/height come from `extent`; depth is forced to 1).
    ScreenImage(const Context& ctx, const ImageDesc& desc, VkExtent2D extent);
    // Declare mode: records the target description but owns no Vulkan image.
    ScreenImage(const ImageDesc& desc, VkExtent2D extent);

    void resize(VkExtent2D extent) override;

    auto image() const -> const Image& {
        return image_;
    }
    auto handle() const -> VkImage {
        return image_.handle();
    }
    auto view() const -> VkImageView {
        return image_.view.get();
    }
    auto extent() const -> VkExtent2D {
        return {.width = image_.desc.extent.width, .height = image_.desc.extent.height};
    }

   private:
    const Context* ctx_;
    Image image_;
};

// Postcondition: all mips/layers in SHADER_READ_ONLY_OPTIMAL.
void generateMips(VkCommandBuffer cmd, const Image& image);

class UploadContext {
   public:
    struct Region {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
    };

    explicit UploadContext(const Context& ctx, VkDeviceSize initialStagingBytes = VkDeviceSize{16} << 20U);

    auto stage(std::span<const std::byte> data) -> Region;

    // The pending command buffer (begun on first use). Everything recorded is executed by flush().
    auto cmd() -> VkCommandBuffer;

    void uploadBuffer(const Buffer& dst, VkDeviceSize dstOffset, std::span<const std::byte> data);

    void uploadImage2D(const Image& dst, std::span<const std::byte> data);

    void uploadImage2DCompressed(const Image& dst, std::span<const std::byte> data);

    // Runs fn(VkCommandBuffer) on the pending command buffer and flush()es (blocking).
    template <typename Fn>
    void immediateSubmit(Fn&& fn) {
        fn(cmd());
        flush();
    }

    void flush();

   private:
    const Context* ctx_;
    vkw::CommandPool pool_;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;  // allocated from pool_, freed with it
    vkw::Fence fence_;
    Buffer staging_;
    VkDeviceSize used_ = 0;
    bool recording_ = false;
};
