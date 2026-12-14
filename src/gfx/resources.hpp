#pragma once

#include <cstddef>
#include <cstdint>

#include "gfx/api/command_encoder.hpp"
#include "gfx/api/types.hpp"
#include "gfx/context.hpp"
#include "gfx/swapchain.hpp"

#include <span>

namespace gfx {

auto createBuffer(const Context& ctx, DeviceSize size, BufferUsage usage, MemKind kind) -> Buffer;
void flushBuffer(const Context& ctx, const Buffer& buffer, DeviceSize offset = 0, DeviceSize size = kWholeSize);
void invalidateBuffer(const Context& ctx, const Buffer& buffer, DeviceSize offset = 0, DeviceSize size = kWholeSize);

auto createImage(const Context& ctx, const ImageDesc& desc) -> Image;
auto createImageView(const Context& ctx, const Image& image, const ImageDesc& desc) -> ImageView;
auto createImageViewRange(const Context& ctx, const Image& image, const ImageDesc& desc, uint32_t baseMip,
                          uint32_t mipCount) -> ImageView;
auto createSampler(const Context& ctx, const SamplerDesc& desc) -> Sampler;

class ScreenImage final : public ScreenResources {
   public:
    ScreenImage(const Context& ctx, const ImageDesc& desc, Extent2D extent);
    ScreenImage(const ImageDesc& desc, Extent2D extent);

    void resize(Extent2D extent) override;

    [[nodiscard]] auto image() const -> const Image& { return image_; }
    [[nodiscard]] auto view() const -> const ImageView& { return image_.view; }
    [[nodiscard]] auto extent() const -> Extent2D {
        return {.width = image_.desc.extent.width, .height = image_.desc.extent.height};
    }

   private:
    const Context* ctx_;
    Image image_;
};

class UploadContext {
   public:
    struct Region {
        Buffer buffer;
        DeviceSize offset = 0;
        DeviceSize size = 0;
    };

    explicit UploadContext(const Context& ctx, DeviceSize initialStagingBytes = DeviceSize{16} << 20U);
    ~UploadContext();
    UploadContext(const UploadContext&) = delete;
    auto operator=(const UploadContext&) -> UploadContext& = delete;
    UploadContext(UploadContext&&) = delete;
    auto operator=(UploadContext&&) -> UploadContext& = delete;

    auto stage(std::span<const std::byte> data) -> Region;
    auto encoder() -> CommandEncoder&;

    void uploadBuffer(const Buffer& dst, DeviceSize dstOffset, std::span<const std::byte> data);
    void uploadImage2D(const Image& dst, std::span<const std::byte> data);
    void uploadImage2DCompressed(const Image& dst, std::span<const std::byte> data);

    template <typename Fn>
    void immediateSubmit(Fn&& fn) {
        fn(encoder());
        flush();
    }

    void flush();

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const Context* ctx_;
};

}

using Buffer = gfx::Buffer;
using Image = gfx::Image;
using ImageDesc = gfx::ImageDesc;
using MemKind = gfx::MemKind;
using ScreenImage = gfx::ScreenImage;
using UploadContext = gfx::UploadContext;

using gfx::createBuffer;
using gfx::createImage;
using gfx::createImageView;
using gfx::createImageViewRange;
using gfx::createSampler;
using gfx::flushBuffer;
using gfx::invalidateBuffer;
