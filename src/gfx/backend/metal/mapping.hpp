#pragma once

#include "gfx/api/types.hpp"
#include "gfx/context.hpp"

#import <Metal/Metal.h>

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace gfx::backend::metal {

struct MetalContextImpl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTL4CommandQueue> queue4 = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTLResidencySet> residency = nil;
    std::mutex libraryMutex;
    std::mutex residencyMutex;
    std::mutex compilerMutex;
    std::unordered_map<std::string, id<MTLLibrary>> libraries;
};

struct MetalBufferImpl {
    id<MTLBuffer> buffer = nil;
};

struct MetalImageImpl {
    id<MTLTexture> texture = nil;
};

struct MetalViewImpl {
    id<MTLTexture> texture = nil;
};

struct MetalSamplerImpl {
    id<MTLSamplerState> sampler = nil;
};

struct MetalFenceImpl {
    dispatch_semaphore_t semaphore = nullptr;
};

struct MetalAdopted {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
};

struct MetalTimestampPoolImpl {
    uint32_t count = 0;
    std::vector<uint64_t> values;
};

auto metalImpl(const Context& ctx) -> MetalContextImpl&;
auto mtDevice(const Context& ctx) -> id<MTLDevice>;
auto toMTLPixelFormat(Format format) -> MTLPixelFormat;
auto retainObj(id object) -> std::shared_ptr<void>;

template <typename T>
auto bridgeObj(const std::shared_ptr<void>& ptr) -> T {
    return (__bridge T)ptr.get();
}

auto mtBuffer(const Buffer& buffer) -> id<MTLBuffer>;
auto mtTexture(const Image& image) -> id<MTLTexture>;
auto mtViewTexture(const ImageView& view) -> id<MTLTexture>;
auto mtSampler(const Sampler& sampler) -> id<MTLSamplerState>;

void registerResident(const Context& ctx, id object);
void setResidencySet(id<MTLResidencySet> set);
void enqueueResidencyRemoval(id object);
void drainResidencyRemovals();

auto makeBufferHandle(MetalBufferImpl impl) -> Buffer;
auto makeImageHandle(MetalImageImpl impl, const ImageDesc& desc) -> Image;
auto makeViewHandle(MetalViewImpl impl) -> ImageView;
auto makeSamplerHandle(MetalSamplerImpl impl) -> Sampler;

auto makeAdoptedMetal(void* device, void* queue) -> std::shared_ptr<void>;

}
