#pragma once
// Owns the window, context and swapchain, and resizes registered swapchain-sized resources.
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "vkwrapper.hpp"

#include <memory>
#include <optional>
#include <vector>
#include <volk.h>

struct GLFWwindow;
struct RenderSettings;

class Device {
   public:
    explicit Device(const RenderSettings& settings);
    Device(const RenderSettings& settings, const std::optional<ContextConfig>& adopt);
    ~Device();
    Device(const Device&) = delete;
    auto operator=(const Device&) -> Device& = delete;
    Device(Device&&) = delete;
    auto operator=(Device&&) -> Device& = delete;

    auto context() -> Context& {
        return ctx_;
    }
    auto context() const -> const Context& {
        return ctx_;
    }
    auto swapchain() -> Swapchain& {
        return *swapchain_;
    }
    auto swapchain() const -> const Swapchain& {
        return *swapchain_;
    }
    auto hasSwapchain() const -> bool {
        return swapchain_ != nullptr;
    }
    auto extent() const -> gfx::Extent2D {
        return swapchain_ ? swapchain_->extent() : headlessExtent_;
    }
    auto frames() -> FrameRing& {
        return frames_;
    }
    auto upload() -> UploadContext& {
        return upload_;
    }
    auto bindless() -> Bindless& {
        return bindless_;
    }
    auto window() -> GLFWwindow* {
        return window_.get();
    }
    auto window() const -> GLFWwindow* {
        return window_.get();
    }
    auto headless() const -> bool {
        return ctx_.headless;
    }

    void waitIdle();

    auto shouldClose() const -> bool;
    void pollEvents();

    void registerScreenResources(ScreenResources* resources);
    void requestResize(gfx::Extent2D extent);
    auto onResize() -> bool;  // false if the window closed while waiting

    auto framebufferResized() const -> bool {
        return framebufferResized_;
    }
    void clearFramebufferResized() {
        framebufferResized_ = false;
    }
    auto swapchainOutOfDate() const -> bool {
        return swapchainOutOfDate_;
    }
    void markSwapchainOutOfDate() {
        swapchainOutOfDate_ = true;
    }

   private:
    std::unique_ptr<vkw::GlfwGuard> glfw_;  // null when headless
    vkw::Window window_;                    // null when headless
    Context ctx_;
    std::unique_ptr<Swapchain> swapchain_;  // null on an adopted context: the host presents
    FrameRing frames_;
    UploadContext upload_;
    Bindless bindless_;
    gfx::Extent2D headlessExtent_{};
    std::vector<ScreenResources*> screenResources_;
    bool framebufferResized_ = false;
    bool swapchainOutOfDate_ = false;

    friend struct DeviceGlfwCallbacks;
};
