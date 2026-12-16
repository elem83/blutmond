#include "gfx/backend/metal/mapping.hpp"
#include "gfx/context.hpp"

#include <dispatch/dispatch.h>
#include <print>

namespace gfx {
namespace {

auto metalCaps() -> Caps {
    Caps caps;
    caps.samplerAnisotropy = true;
    caps.scalarBlockLayout = true;
    caps.runtimeDescriptorArray = true;
    caps.descriptorBindingPartiallyBound = true;
    caps.descriptorBindingSampledImageUpdateAfterBind = true;
    caps.descriptorBindingStorageImageUpdateAfterBind = true;
    caps.descriptorBindingStorageBufferUpdateAfterBind = true;
    caps.descriptorBindingUpdateUnusedWhilePending = true;
    caps.fragmentStoresAndAtomics = true;
    caps.shaderSampledImageArrayNonUniformIndexing = true;
    caps.shaderStorageImageArrayNonUniformIndexing = true;
    caps.shaderStorageBufferArrayNonUniformIndexing = true;
    caps.dynamicRendering = true;
    caps.synchronization2 = true;
    caps.subgroupSizeControl = true;
    caps.computeFullSubgroups = true;
    caps.minSubgroupSize = 32;
    caps.maxSubgroupSize = 32;
    caps.requiredSubgroupSizeStages = Stage::ComputeShader;
    caps.shaderDemoteToHelperInvocation = true;
    caps.csmShadow = true;
    return caps;
}

auto signalSemaphore(dispatch_semaphore_t semaphore) -> void {
    dispatch_semaphore_signal(semaphore);
}

}  // namespace

auto createContext(const ContextConfig& config, GLFWwindow* windowOrNull) -> Context {
    (void)windowOrNull;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> adoptedQueue = nil;
    if (config.adopted != nullptr) {
        const auto adopted = std::static_pointer_cast<backend::metal::MetalAdopted>(config.adopted);
        device = adopted->device;
        adoptedQueue = adopted->queue;
    } else {
        device = MTLCreateSystemDefaultDevice();
    }
    if (device == nil) {
        std::println(stderr, "metal: no Metal device available");
        std::exit(1);
    }
    auto impl = std::make_unique<backend::metal::MetalContextImpl>();
    impl->device = device;
    impl->queue = adoptedQueue != nil ? adoptedQueue : [device newCommandQueue];
    if (impl->queue == nil) {
        std::println(stderr, "metal: failed to create command queue");
        std::exit(1);
    }
    impl->queue4 = [device newMTL4CommandQueue];
    impl->compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:nil];
    impl->residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
    if (impl->queue4 == nil || impl->compiler == nil || impl->residency == nil) {
        std::println(stderr, "metal: failed to create MTL4 queue/compiler/residency");
        std::exit(1);
    }
    [impl->queue4 addResidencySet:impl->residency];
    backend::metal::setResidencySet(impl->residency);
    Context ctx;
    ctx.impl = std::shared_ptr<void>(impl.release(), [](void* p) { delete static_cast<backend::metal::MetalContextImpl*>(p); });
    ctx.features = metalCaps();
    if (config.disableRayTracing) {
        ctx.features.rayQuery = false;
        ctx.features.accelerationStructure = false;
    }
    ctx.headless = config.headless;
    return ctx;
}

auto missingFeatures(const Caps& features) -> std::vector<std::string> {
    const Caps required = allRequiredFeatures();
    std::vector<std::string> missing;
    auto check = [&](bool have, bool need, const char* name) {
        if (need && !have) {
            missing.emplace_back(name);
        }
    };
    check(features.samplerAnisotropy, required.samplerAnisotropy, "samplerAnisotropy");
    check(features.scalarBlockLayout, required.scalarBlockLayout, "scalarBlockLayout");
    check(features.runtimeDescriptorArray, required.runtimeDescriptorArray, "runtimeDescriptorArray");
    check(features.descriptorBindingPartiallyBound, required.descriptorBindingPartiallyBound,
          "descriptorBindingPartiallyBound");
    check(features.descriptorBindingSampledImageUpdateAfterBind,
          required.descriptorBindingSampledImageUpdateAfterBind, "descriptorBindingSampledImageUpdateAfterBind");
    check(features.descriptorBindingStorageImageUpdateAfterBind,
          required.descriptorBindingStorageImageUpdateAfterBind, "descriptorBindingStorageImageUpdateAfterBind");
    check(features.shaderSampledImageArrayNonUniformIndexing, required.shaderSampledImageArrayNonUniformIndexing,
          "shaderSampledImageArrayNonUniformIndexing");
    check(features.shaderStorageImageArrayNonUniformIndexing, required.shaderStorageImageArrayNonUniformIndexing,
          "shaderStorageImageArrayNonUniformIndexing");
    check(features.shaderStorageBufferArrayNonUniformIndexing, required.shaderStorageBufferArrayNonUniformIndexing,
          "shaderStorageBufferArrayNonUniformIndexing");
    check(features.dynamicRendering, required.dynamicRendering, "dynamicRendering");
    check(features.subgroupSizeControl, required.subgroupSizeControl, "subgroupSizeControl");
    if (required.subgroupSizeControl && features.subgroupSizeControl &&
        (features.minSubgroupSize > 32 || features.maxSubgroupSize < 32)) {
        missing.emplace_back("subgroupSize32");
    }
    return missing;
}

auto allRequiredFeatures() -> Caps {
    Caps caps;
    caps.samplerAnisotropy = true;
    caps.scalarBlockLayout = true;
    caps.runtimeDescriptorArray = true;
    caps.descriptorBindingPartiallyBound = true;
    caps.descriptorBindingSampledImageUpdateAfterBind = true;
    caps.descriptorBindingStorageImageUpdateAfterBind = true;
    caps.shaderSampledImageArrayNonUniformIndexing = true;
    caps.shaderStorageImageArrayNonUniformIndexing = true;
    caps.shaderStorageBufferArrayNonUniformIndexing = true;
    caps.dynamicRendering = true;
    caps.subgroupSizeControl = true;
    return caps;
}

namespace {

auto waitMTL4Idle(backend::metal::MetalContextImpl& impl, bool blocking) -> bool {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    id<MTL4CommandAllocator> allocator = [impl.device newCommandAllocator];
    id<MTL4CommandBuffer> buffer = [impl.device newCommandBuffer];
    [buffer beginCommandBufferWithAllocator:allocator];
    [buffer endCommandBuffer];
    MTL4CommitOptions* opts = [MTL4CommitOptions new];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback>) { signalSemaphore(done); }];
    id<MTL4CommandBuffer> buffers[1] = {buffer};
    [impl.queue4 commit:buffers count:1 options:opts];
    long rc = 1;
    if (blocking) {
        rc = dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    } else {
        for (int i = 0; i < 50 && rc != 0; ++i) {
            rc = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_MSEC));
        }
    }
    dispatch_release(done);
    return rc == 0;
}

}  // namespace

void waitIdle(const Context& ctx) {
    auto& impl = backend::metal::metalImpl(ctx);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    id<MTLCommandBuffer> buffer = [impl.queue commandBuffer];
    [buffer addCompletedHandler:^(id<MTLCommandBuffer>) { signalSemaphore(done); }];
    [buffer commit];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    dispatch_release(done);
    waitMTL4Idle(impl, true);
    backend::metal::drainResidencyRemovals();
}

auto tryWaitIdle(const Context& ctx) -> bool {
    auto& impl = backend::metal::metalImpl(ctx);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    id<MTLCommandBuffer> buffer = [impl.queue commandBuffer];
    [buffer addCompletedHandler:^(id<MTLCommandBuffer>) { signalSemaphore(done); }];
    [buffer commit];
    long rc = 1;
    for (int i = 0; i < 50 && rc != 0; ++i) {
        rc = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_MSEC));
    }
    dispatch_release(done);
    if (rc != 0) {
        return false;
    }
    return waitMTL4Idle(impl, false);
}

auto maxSamplerAnisotropy(const Context& ctx) -> float {
    (void)ctx;
    return 16.0F;
}

auto timestampPeriod(const Context& ctx) -> float {
    (void)ctx;
    return 1.0F;
}

auto formatSupportsStorageSampled(const Context& ctx, Format format) -> bool {
    (void)ctx;
    if (format == Format::B10G11R11UfloatPack32) {
        return false;
    }
    return backend::metal::toMTLPixelFormat(format) != MTLPixelFormatInvalid;
}

auto meshShaderLimits(const Context& ctx) -> MeshShaderLimits {
    (void)ctx;
    return {};
}

}  // namespace gfx
