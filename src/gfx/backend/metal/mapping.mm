#include "gfx/backend/metal/mapping.hpp"

#include <cassert>
#include <mutex>
#include <print>
#include <vector>

namespace gfx::backend::metal {

auto metalImpl(const Context& ctx) -> MetalContextImpl& {
    assert(ctx.impl != nullptr && "null Metal context");
    return *static_cast<MetalContextImpl*>(ctx.impl.get());
}

auto mtDevice(const Context& ctx) -> id<MTLDevice> {
    return metalImpl(ctx).device;
}

void registerResident(const Context& ctx, id object) {
    if (object == nil) {
        return;
    }
    auto& impl = metalImpl(ctx);
    if (impl.residency == nil) {
        return;
    }
    std::lock_guard lock(impl.residencyMutex);
    if ([impl.residency containsAllocation:object]) {
        return;
    }
    [impl.residency addAllocation:object];
    [impl.residency commit];
}

namespace {

id<MTLResidencySet> gResidencySet = nil;
std::mutex gPendingMutex;
std::vector<void*> gPendingRemovals;

void enqueueRemoval(void* p) {
    if (gResidencySet == nil) {
        return;
    }
    std::lock_guard lock(gPendingMutex);
    CFRetain(p);
    gPendingRemovals.push_back(p);
}

auto retainObjResident(id object) -> std::shared_ptr<void> {
    if (object == nil) {
        return nullptr;
    }
    return std::shared_ptr<void>(const_cast<void*>(CFBridgingRetain(object)), [](void* p) {
        enqueueRemoval(p);
        CFRelease(p);
    });
}

}  // namespace

void setResidencySet(id<MTLResidencySet> set) {
    gResidencySet = set;
}

void enqueueResidencyRemoval(id object) {
    if (object != nil) {
        enqueueRemoval(const_cast<void*>((__bridge void*)object));
    }
}

void drainResidencyRemovals() {
    std::vector<void*> pending;
    {
        std::lock_guard lock(gPendingMutex);
        pending.swap(gPendingRemovals);
    }
    if (pending.empty()) {
        return;
    }
    if (gResidencySet != nil) {
        for (void* p : pending) {
            id object = (__bridge id)p;
            if ([gResidencySet containsAllocation:object]) {
                [gResidencySet removeAllocation:object];
            }
        }
        [gResidencySet commit];
    }
    for (void* p : pending) {
        CFRelease(p);
    }
}

auto retainObj(id object) -> std::shared_ptr<void> {
    if (object == nil) {
        return nullptr;
    }
    return std::shared_ptr<void>(const_cast<void*>(CFBridgingRetain(object)), [](void* p) { CFRelease(p); });
}

auto mtBuffer(const Buffer& buffer) -> id<MTLBuffer> {
    if (!buffer.impl) {
        return nil;
    }
    return bridgeObj<id<MTLBuffer>>(buffer.impl);
}

auto mtTexture(const Image& image) -> id<MTLTexture> {
    if (!image.impl) {
        return nil;
    }
    return bridgeObj<id<MTLTexture>>(image.impl);
}

auto mtViewTexture(const ImageView& view) -> id<MTLTexture> {
    if (!view.impl) {
        return nil;
    }
    return bridgeObj<id<MTLTexture>>(view.impl);
}

auto mtSampler(const Sampler& sampler) -> id<MTLSamplerState> {
    if (!sampler.impl) {
        return nil;
    }
    return bridgeObj<id<MTLSamplerState>>(sampler.impl);
}

auto makeBufferHandle(MetalBufferImpl impl) -> Buffer {
    Buffer out;
    out.impl = retainObjResident(impl.buffer);
    out.size = impl.buffer != nil ? [impl.buffer length] : 0;
    if (impl.buffer != nil && [impl.buffer storageMode] == MTLStorageModeShared) {
        out.mapped = [impl.buffer contents];
    }
    if (impl.buffer != nil && [impl.buffer respondsToSelector:@selector(gpuAddress)]) {
        out.addr = [impl.buffer gpuAddress];
    }
    return out;
}

auto makeImageHandle(MetalImageImpl impl, const ImageDesc& desc) -> Image {
    Image out;
    out.impl = retainObjResident(impl.texture);
    out.desc = desc;
    out.view.impl = retainObjResident(impl.texture);
    return out;
}

auto makeViewHandle(MetalViewImpl impl) -> ImageView {
    ImageView out;
    out.impl = retainObjResident(impl.texture);
    return out;
}

auto makeSamplerHandle(MetalSamplerImpl impl) -> Sampler {
    Sampler out;
    out.impl = retainObj(impl.sampler);
    return out;
}

auto toMTLPixelFormat(const Format format) -> MTLPixelFormat {
    switch (format) {
        case Format::Undefined: return MTLPixelFormatInvalid;
        case Format::R8Unorm: return MTLPixelFormatR8Unorm;
        case Format::R8Snorm: return MTLPixelFormatR8Snorm;
        case Format::R8Uint: return MTLPixelFormatR8Uint;
        case Format::R8Sint: return MTLPixelFormatR8Sint;
        case Format::R8G8Unorm: return MTLPixelFormatRG8Unorm;
        case Format::R8G8Snorm: return MTLPixelFormatRG8Snorm;
        case Format::R8G8Uint: return MTLPixelFormatRG8Uint;
        case Format::R8G8Sint: return MTLPixelFormatRG8Sint;
        case Format::R8G8B8A8Unorm: return MTLPixelFormatRGBA8Unorm;
        case Format::R8G8B8A8Snorm: return MTLPixelFormatRGBA8Snorm;
        case Format::R8G8B8A8Uint: return MTLPixelFormatRGBA8Uint;
        case Format::R8G8B8A8Sint: return MTLPixelFormatRGBA8Sint;
        case Format::R8G8B8A8Srgb: return MTLPixelFormatRGBA8Unorm_sRGB;
        case Format::B8G8R8A8Unorm: return MTLPixelFormatBGRA8Unorm;
        case Format::B8G8R8A8Snorm: return MTLPixelFormatInvalid;
        case Format::B8G8R8A8Uint: return MTLPixelFormatInvalid;
        case Format::B8G8R8A8Sint: return MTLPixelFormatInvalid;
        case Format::B8G8R8A8Srgb: return MTLPixelFormatBGRA8Unorm_sRGB;
        case Format::R16Unorm: return MTLPixelFormatR16Unorm;
        case Format::R16Snorm: return MTLPixelFormatR16Snorm;
        case Format::R16Uint: return MTLPixelFormatR16Uint;
        case Format::R16Sint: return MTLPixelFormatR16Sint;
        case Format::R16Sfloat: return MTLPixelFormatR16Float;
        case Format::R16G16Unorm: return MTLPixelFormatRG16Unorm;
        case Format::R16G16Snorm: return MTLPixelFormatRG16Snorm;
        case Format::R16G16Uint: return MTLPixelFormatRG16Uint;
        case Format::R16G16Sint: return MTLPixelFormatRG16Sint;
        case Format::R16G16Sfloat: return MTLPixelFormatRG16Float;
        case Format::R16G16B16A16Unorm: return MTLPixelFormatRGBA16Unorm;
        case Format::R16G16B16A16Snorm: return MTLPixelFormatRGBA16Snorm;
        case Format::R16G16B16A16Uint: return MTLPixelFormatRGBA16Uint;
        case Format::R16G16B16A16Sint: return MTLPixelFormatRGBA16Sint;
        case Format::R16G16B16A16Sfloat: return MTLPixelFormatRGBA16Float;
        case Format::R32Uint: return MTLPixelFormatR32Uint;
        case Format::R32Sint: return MTLPixelFormatR32Sint;
        case Format::R32Sfloat: return MTLPixelFormatR32Float;
        case Format::R32G32Uint: return MTLPixelFormatRG32Uint;
        case Format::R32G32Sint: return MTLPixelFormatRG32Sint;
        case Format::R32G32Sfloat: return MTLPixelFormatRG32Float;
        case Format::R32G32B32Sfloat: return MTLPixelFormatRGB32Float;
        case Format::R32G32B32A32Uint: return MTLPixelFormatRGBA32Uint;
        case Format::R32G32B32A32Sint: return MTLPixelFormatRGBA32Sint;
        case Format::R32G32B32A32Sfloat: return MTLPixelFormatRGBA32Float;
        case Format::B10G11R11UfloatPack32: return MTLPixelFormatInvalid;
        case Format::D16Unorm: return MTLPixelFormatDepth16Unorm;
        case Format::D32Sfloat: return MTLPixelFormatDepth32Float;
        case Format::D32SfloatS8Uint: return MTLPixelFormatDepth32Float_Stencil8;
        case Format::D24UnormS8Uint: return MTLPixelFormatDepth24Unorm_Stencil8;
        case Format::X8D24UnormPack32: return MTLPixelFormatDepth24Unorm_Stencil8;
        case Format::S8Uint: return MTLPixelFormatStencil8;
        case Format::Bc1RgbUnormBlock: return MTLPixelFormatInvalid;
        case Format::Bc1RgbSrgbBlock: return MTLPixelFormatInvalid;
        case Format::Bc1RgbaUnormBlock: return MTLPixelFormatInvalid;
        case Format::Bc1RgbaSrgbBlock: return MTLPixelFormatInvalid;
        case Format::Bc2UnormBlock: return MTLPixelFormatInvalid;
        case Format::Bc2SrgbBlock: return MTLPixelFormatInvalid;
        case Format::Bc3UnormBlock: return MTLPixelFormatInvalid;
        case Format::Bc3SrgbBlock: return MTLPixelFormatInvalid;
        case Format::Bc4UnormBlock: return MTLPixelFormatBC4_RUnorm;
        case Format::Bc4SnormBlock: return MTLPixelFormatBC4_RSnorm;
        case Format::Bc5UnormBlock: return MTLPixelFormatBC5_RGUnorm;
        case Format::Bc5SnormBlock: return MTLPixelFormatBC5_RGSnorm;
        case Format::Bc6hSfloatBlock: return MTLPixelFormatBC6H_RGBFloat;
        case Format::Bc7UnormBlock: return MTLPixelFormatBC7_RGBAUnorm;
        case Format::Bc7SrgbBlock: return MTLPixelFormatBC7_RGBAUnorm_sRGB;
        default:
            std::println(stderr, "metal: no MTLPixelFormat mapping for Format {}", static_cast<uint32_t>(format));
            return MTLPixelFormatInvalid;
    }
}

auto makeAdoptedMetal(void* device, void* queue) -> std::shared_ptr<void> {
    auto adopted = std::make_shared<MetalAdopted>();
    adopted->device = (__bridge id<MTLDevice>)device;
    adopted->queue = queue != nullptr ? (__bridge id<MTLCommandQueue>)queue : nil;
    return adopted;
}

}  // namespace gfx::backend::metal
