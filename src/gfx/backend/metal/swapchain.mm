#include "gfx/backend/metal/command_encoder_metal.hpp"
#include "gfx/backend/metal/mapping.hpp"
#include "gfx/api/presenter.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include <GLFW/glfw3.h>
#if __APPLE__
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3native.h>
#undef GLFW_EXPOSE_NATIVE_COCOA
#endif

#include <algorithm>
#include <array>
#include <print>

namespace gfx {
namespace {

using namespace backend::metal;

struct FrameSlotImpl {
    std::unique_ptr<MetalCommandEncoder> encoder;
    dispatch_semaphore_t semaphore = nullptr;

    FrameSlotImpl() { resetSemaphore(); }
    ~FrameSlotImpl() {
        if (semaphore != nullptr) {
            dispatch_release(semaphore);
        }
    }
    FrameSlotImpl(const FrameSlotImpl&) = delete;
    auto operator=(const FrameSlotImpl&) -> FrameSlotImpl& = delete;

    void resetSemaphore() {
        if (semaphore != nullptr) {
            dispatch_release(semaphore);
        }
        semaphore = dispatch_semaphore_create(0);
        dispatch_semaphore_signal(semaphore);
    }
};

auto fenceSlot(const Fence& fence) -> FrameSlotImpl* {
    return static_cast<FrameSlotImpl*>(fence.impl.get());
}

}  // namespace

struct FrameRing::Impl {
    std::array<std::shared_ptr<FrameSlotImpl>, kFramesInFlight> slots;
    Bindless* bindless = nullptr;
};

FrameRing::FrameRing(const Context& ctx) : impl_(std::make_unique<Impl>()) {
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        auto slot = std::make_shared<FrameSlotImpl>();
        slot->encoder = std::make_unique<MetalCommandEncoder>(ctx, nullptr);
        impl_->slots[i] = slot;
    }
}

FrameRing::~FrameRing() = default;

void FrameRing::setBindless(Bindless* bindless) {
    impl_->bindless = bindless;
    for (auto& slot : impl_->slots) {
        slot->encoder->setBindless(bindless);
    }
}

auto FrameRing::current() const -> Frame {
    const auto& slot = impl_->slots[index_];
    Frame frame;
    frame.encoder = slot->encoder.get();
    frame.fence.impl = slot;
    return frame;
}

auto FrameRing::index() const -> uint32_t {
    return index_;
}

void FrameRing::advance() {
    index_ = (index_ + 1) % kFramesInFlight;
}

struct Swapchain::Impl {
    const Context* ctx = nullptr;
    CAMetalLayer* layer = nil;
    id<CAMetalDrawable> drawable = nil;
    uint32_t currentIndex = 0;
    uint32_t nextIndex = 0;
    Extent2D extent{};
    Format format = Format::B8G8R8A8Srgb;
    bool needsRecreate = false;
    std::vector<Image> images;
};

Swapchain::Swapchain(const Context& ctx, GLFWwindow* windowOrNull, uint32_t w, uint32_t h)
    : impl_(std::make_unique<Impl>()) {
    impl_->ctx = &ctx;
    if (windowOrNull != nullptr) {
#if __APPLE__
        NSWindow* window = glfwGetCocoaWindow(windowOrNull);
        if (window != nil) {
            CAMetalLayer* layer = [CAMetalLayer layer];
            layer.device = backend::metal::mtDevice(ctx);
            layer.pixelFormat = MTLPixelFormatBGRA8Unorm_sRGB;
            layer.framebufferOnly = YES;
            [window.contentView setLayer:layer];
            impl_->layer = layer;
        }
#endif
    }
    build(w, h);
}

Swapchain::~Swapchain() = default;

void Swapchain::build(uint32_t w, uint32_t h) {
    impl_->extent = {.width = std::max(1U, w), .height = std::max(1U, h)};
    impl_->nextIndex = 0;
    impl_->needsRecreate = false;
    if (impl_->layer != nil) {
        impl_->layer.drawableSize = CGSizeMake(impl_->extent.width, impl_->extent.height);
    }
    impl_->images.clear();
    for (uint32_t i = 0; i < 2; ++i) {
        if (impl_->layer != nil) {
            Image image;
            image.desc = {.format = impl_->format,
                          .extent = {.width = impl_->extent.width, .height = impl_->extent.height, .depth = 1},
                          .usage = gfx::ImageUsage::ColorAttachment | gfx::ImageUsage::Sampled};
            impl_->images.push_back(std::move(image));
        } else {
            impl_->images.push_back(createImage(*impl_->ctx,
                                                {.format = impl_->format,
                                                 .extent = {.width = impl_->extent.width, .height = impl_->extent.height, .depth = 1},
                                                 .usage = gfx::ImageUsage::ColorAttachment | gfx::ImageUsage::TransferSrc}));
        }
    }
}

void Swapchain::recreate(uint32_t w, uint32_t h) {
    build(w, h);
}

auto Swapchain::extent() const -> Extent2D {
    return impl_->extent;
}

auto Swapchain::format() const -> Format {
    return impl_->format;
}

auto Swapchain::images() const -> std::span<const Image> {
    return impl_->images;
}

void waitFence(const Fence& fence) {
    FrameSlotImpl* slot = fenceSlot(fence);
    if (slot != nullptr && slot->semaphore != nullptr) {
        dispatch_semaphore_wait(slot->semaphore, DISPATCH_TIME_FOREVER);
    }
}

void resetFence(const Fence& fence) {
    FrameSlotImpl* slot = fenceSlot(fence);
    if (slot != nullptr) {
        slot->resetSemaphore();
    }
}

auto acquireSwapchainImage(Swapchain& swapchain, const Frame& frame) -> SwapchainAcquired {
    (void)frame;
    Swapchain::Impl& impl = *swapchain.impl_;
    SwapchainAcquired acquired;
    if (impl.layer != nil) {
        impl.drawable = [impl.layer nextDrawable];
        if (impl.drawable == nil) {
            acquired.outOfDate = true;
            return acquired;
        }
        const uint32_t index = impl.nextIndex % static_cast<uint32_t>(impl.images.size());
        impl.nextIndex = (index + 1) % static_cast<uint32_t>(impl.images.size());
        impl.currentIndex = index;
        Image& image = impl.images[index];
        registerResident(*impl.ctx, [impl.drawable texture]);
        image.impl = backend::metal::retainObj([impl.drawable texture]);
        image.view.impl = image.impl;
        acquired.index = index;
        return acquired;
    }
    const uint32_t index = impl.nextIndex;
    impl.nextIndex = (index + 1) % static_cast<uint32_t>(impl.images.size());
    impl.currentIndex = index;
    acquired.index = index;
    return acquired;
}

void submitFrame(const Context& ctx, Swapchain* swapchainOrNull, const Frame& frame, uint32_t imageIndex) {
    (void)ctx;
    (void)imageIndex;
    auto* encoder = static_cast<backend::metal::MetalCommandEncoder*>(frame.encoder);
    if (encoder == nullptr) {
        return;
    }
    encoder->end();
    FrameSlotImpl* slot = fenceSlot(frame.fence);
    id drawable = swapchainOrNull != nullptr ? swapchainOrNull->impl_->drawable : nil;
    encoder->submitFrameWithCompletion(slot != nullptr ? slot->semaphore : nullptr, drawable);
}

auto presentFrame(const Context& ctx, Swapchain& swapchain, uint32_t imageIndex) -> PresentResult {
    (void)ctx;
    (void)imageIndex;
    if (swapchain.impl_->needsRecreate) {
        return PresentResult::OutOfDate;
    }
    swapchain.impl_->drawable = nil;
    return PresentResult::Presented;
}

}  // namespace gfx
