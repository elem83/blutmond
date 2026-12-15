#include "gfx/backend/metal/command_encoder_metal.hpp"
#include "gfx/backend/metal/mapping.hpp"
#include "gfx/resources.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <print>

namespace gfx {
namespace {

using namespace backend::metal;

auto alignUp(uint64_t value, uint64_t alignment) -> uint64_t {
    return (value + alignment - 1) / alignment * alignment;
}

auto textureTypeFor(const ImageDesc& desc) -> MTLTextureType {
    switch (desc.viewType) {
        case ViewType::View1D: return MTLTextureType1D;
        case ViewType::View1DArray: return MTLTextureType1DArray;
        case ViewType::View2D:
            if (desc.samples > 1) {
                return MTLTextureType2DMultisample;
            }
            return desc.layers > 1 ? MTLTextureType2DArray : MTLTextureType2D;
        case ViewType::View2DArray: return MTLTextureType2DArray;
        case ViewType::View3D: return MTLTextureType3D;
        case ViewType::Cube: return MTLTextureTypeCube;
        case ViewType::CubeArray: return MTLTextureTypeCubeArray;
    }
    return MTLTextureType2D;
}

auto usageFor(const ImageDesc& desc) -> MTLTextureUsage {
    MTLTextureUsage usage = MTLTextureUsageUnknown;
    if ((desc.usage & ImageUsage::Sampled) != ImageUsage::None) {
        usage |= MTLTextureUsageShaderRead;
    }
    if ((desc.usage & ImageUsage::Storage) != ImageUsage::None) {
        usage |= MTLTextureUsageShaderWrite;
    }
    if ((desc.usage & (ImageUsage::ColorAttachment | ImageUsage::DepthAttachment)) != ImageUsage::None) {
        usage |= MTLTextureUsageRenderTarget;
    }
    if (usage == MTLTextureUsageUnknown) {
        usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    }
    return usage;
}

auto mirrorMode(AddressMode mode) -> MTLSamplerAddressMode {
    switch (mode) {
        case AddressMode::Repeat: return MTLSamplerAddressModeRepeat;
        case AddressMode::MirroredRepeat: return MTLSamplerAddressModeMirrorRepeat;
        case AddressMode::ClampToEdge: return MTLSamplerAddressModeClampToEdge;
        case AddressMode::ClampToBorder: return MTLSamplerAddressModeClampToBorderColor;
    }
    return MTLSamplerAddressModeClampToEdge;
}

constexpr uint64_t kStagingAlignment = 256;

}  // namespace

auto createBuffer(const Context& ctx, DeviceSize size, BufferUsage usage, MemKind kind) -> Buffer {
    (void)usage;
    id<MTLDevice> device = mtDevice(ctx);
    const NSUInteger length = static_cast<NSUInteger>(std::max<DeviceSize>(size, 16));
    MTLResourceOptions storageMode = MTLResourceStorageModePrivate;
    if (kind == MemKind::HostSequential || kind == MemKind::Readback) {
        storageMode = MTLResourceStorageModeShared;
    }
    id<MTLBuffer> buffer = [device newBufferWithLength:length options:storageMode];
    if (buffer == nil) {
        std::println(stderr, "metal: failed to allocate buffer of {} bytes", length);
        std::exit(1);
    }
    registerResident(ctx, buffer);
    Buffer out = makeBufferHandle(MetalBufferImpl{.buffer = buffer});
    out.size = size;
    return out;
}

void flushBuffer(const Context& ctx, const Buffer& buffer, DeviceSize offset, DeviceSize size) {
    (void)ctx;
    (void)mtBuffer(buffer);
    (void)offset;
    (void)size;
}

void invalidateBuffer(const Context& ctx, const Buffer& buffer, DeviceSize offset, DeviceSize size) {
    (void)ctx;
    (void)buffer;
    (void)offset;
    (void)size;
}

auto createImage(const Context& ctx, const ImageDesc& desc) -> Image {
    id<MTLDevice> device = mtDevice(ctx);
    MTLTextureDescriptor* td = [MTLTextureDescriptor new];
    td.pixelFormat = toMTLPixelFormat(desc.format);
    td.width = desc.extent.width;
    td.height = desc.extent.height;
    td.depth = std::max(1U, desc.extent.depth);
    td.mipmapLevelCount = std::max(1U, desc.mips);
    td.arrayLength = desc.layers;
    td.sampleCount = std::max(1U, desc.samples);
    td.textureType = textureTypeFor(desc);
    td.usage = usageFor(desc);
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> texture = [device newTextureWithDescriptor:td];
    if (texture == nil) {
        std::println(stderr, "metal: failed to allocate texture {}x{} fmt {}", desc.extent.width, desc.extent.height,
                     static_cast<uint32_t>(desc.format));
        std::exit(1);
    }
    registerResident(ctx, texture);
    return makeImageHandle(MetalImageImpl{.texture = texture}, desc);
}

auto createImageView(const Context& ctx, const Image& image, const ImageDesc& desc) -> ImageView {
    return createImageViewRange(ctx, image, desc, 0, desc.mips);
}

auto createImageViewRange(const Context& ctx, const Image& image, const ImageDesc& desc, uint32_t baseMip,
                         uint32_t mipCount) -> ImageView {
    (void)ctx;
    id<MTLTexture> base = mtTexture(image);
    if (base == nil) {
        return {};
    }
    const MTLPixelFormat format = toMTLPixelFormat(desc.format);
    id<MTLTexture> view = [base newTextureViewWithPixelFormat:format == MTLPixelFormatInvalid ? base.pixelFormat : format
                                                       textureType:textureTypeFor(desc)
                                                         levels:NSMakeRange(baseMip, std::max(1U, mipCount))
                                                          slices:NSMakeRange(0, std::max(1U, desc.layers))];
    if (view == nil) {
        std::println(stderr, "metal: failed to create texture view");
        std::exit(1);
    }
    registerResident(ctx, view);
    return makeViewHandle(MetalViewImpl{.texture = view});
}

auto createSampler(const Context& ctx, const SamplerDesc& desc) -> Sampler {
    id<MTLDevice> device = mtDevice(ctx);
    MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
    sd.minFilter = desc.magFilter == Filter::Nearest ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
    sd.magFilter = desc.magFilter == Filter::Nearest ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
    sd.mipFilter = desc.mipmapMode == MipmapMode::Nearest ? MTLSamplerMipFilterNearest : MTLSamplerMipFilterLinear;
    sd.sAddressMode = mirrorMode(desc.addressU);
    sd.tAddressMode = mirrorMode(desc.addressV);
    sd.rAddressMode = mirrorMode(desc.addressW);
    sd.maxAnisotropy = desc.anisotropy ? static_cast<NSUInteger>(std::max(1.0F, desc.maxAnisotropy)) : 1;
    sd.lodMinClamp = 0.0F;
    sd.lodMaxClamp = desc.maxLod;
    sd.supportArgumentBuffers = YES;
    id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:sd];
    if (sampler == nil) {
        std::println(stderr, "metal: failed to create sampler");
        std::exit(1);
    }
    return makeSamplerHandle(MetalSamplerImpl{.sampler = sampler});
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

struct UploadContext::Impl {
    Buffer staging;
    DeviceSize used = 0;
    std::unique_ptr<backend::metal::MetalCommandEncoder> encoder;
    bool recording = false;
};

UploadContext::UploadContext(const Context& ctx, DeviceSize initialStagingBytes) : impl_(std::make_unique<Impl>()), ctx_(&ctx) {
    impl_->staging = createBuffer(ctx, std::max<DeviceSize>(initialStagingBytes, 16), BufferUsage::None, MemKind::HostSequential);
    impl_->encoder = std::make_unique<backend::metal::MetalCommandEncoder>(ctx, nullptr);
}

UploadContext::~UploadContext() = default;

auto UploadContext::stage(std::span<const std::byte> data) -> Region {
    const DeviceSize size = data.size();
    DeviceSize offset = alignUp(impl_->used, kStagingAlignment);
    if (offset + size > impl_->staging.size) {
        flush();
        offset = 0;
        if (size > impl_->staging.size) {
            impl_->staging = createBuffer(*ctx_, std::bit_ceil(std::max<DeviceSize>(size, 16)), BufferUsage::None,
                                          MemKind::HostSequential);
        }
    }
    if (!data.empty()) {
        std::memcpy(static_cast<std::byte*>(impl_->staging.mapped) + offset, data.data(), data.size());
    }
    impl_->used = offset + size;
    return {.buffer = impl_->staging, .offset = offset, .size = size};
}

auto UploadContext::encoder() -> CommandEncoder& {
    if (!impl_->recording) {
        impl_->encoder->reset();
        impl_->encoder->begin();
        impl_->recording = true;
    }
    return *impl_->encoder;
}

void UploadContext::flush() {
    if (!impl_->recording) {
        impl_->used = 0;
        return;
    }
    impl_->recording = false;
    impl_->encoder->end();
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    impl_->encoder->commitWithCompletion(done);
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    dispatch_release(done);
    impl_->used = 0;
}

void UploadContext::uploadBuffer(const Buffer& dst, DeviceSize dstOffset, std::span<const std::byte> data) {
    if (data.empty()) {
        return;
    }
    const Region region = stage(data);
    encoder().copyBuffer(dst, region.buffer, std::array{gfx::BufferCopy{.srcOffset = region.offset, .dstOffset = dstOffset, .size = region.size}});
}

void UploadContext::uploadImage2D(const Image& dst, std::span<const std::byte> data) {
    const Region region = stage(data);
    const uint32_t width = dst.desc.extent.width;
    const uint32_t height = dst.desc.extent.height;
    encoder().copyBufferToImage(region.buffer, dst, ImageState::TransferDst,
                                std::array{gfx::BufferImageCopy{.bufferOffset = region.offset,
                                                      .extent = {.width = width, .height = height, .depth = 1}}});
}

void UploadContext::uploadImage2DCompressed(const Image& dst, std::span<const std::byte> data) {
    uploadImage2D(dst, data);
}

}  // namespace gfx
