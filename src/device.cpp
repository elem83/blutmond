#include "device.hpp"

#include "settings.hpp"

#include <GLFW/glfw3.h>
#include <algorithm>
#include <print>

using vkw::chk;

namespace {

constexpr uint32_t kDefaultWidth = 1280;
constexpr uint32_t kDefaultHeight = 720;

auto initGlfw(const RenderSettings& settings) -> std::unique_ptr<vkw::GlfwGuard> {
#if !defined(__APPLE__)
    if (settings.headless) {
        return nullptr;
    }
#else
    (void)settings;
#endif
    if (glfwInit() == GLFW_FALSE) {
        std::println(stderr, "GLFW initialization failed");
        std::exit(1);
    }
    return std::make_unique<vkw::GlfwGuard>();
}

auto createWindow(const RenderSettings& settings) -> vkw::Window {
    if (settings.headless) {
#if defined(__APPLE__)
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_ICONIFIED, GLFW_TRUE);
        vkw::Window window{glfwCreateWindow(static_cast<int>(kDefaultWidth), static_cast<int>(kDefaultHeight),
                                            "blutmond", nullptr, nullptr)};
        if (!window) {
            std::println(stderr, "Window creation failed");
            std::exit(1);
        }
        return window;
#else
        return {};
#endif
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    const int width = settings.size ? static_cast<int>((*settings.size)[0]) : static_cast<int>(kDefaultWidth);
    const int height = settings.size ? static_cast<int>((*settings.size)[1]) : static_cast<int>(kDefaultHeight);
    vkw::Window window{glfwCreateWindow(width, height, "blutmond", nullptr, nullptr)};
    if (!window) {
        std::println(stderr, "Window creation failed");
        std::exit(1);
    }
    glfwSetInputMode(window.get(), GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    return window;
}

auto initialSize(GLFWwindow* window, const RenderSettings& settings) -> gfx::Extent2D {
    if (window == nullptr) {
        return settings.size ? gfx::Extent2D{.width = (*settings.size)[0], .height = (*settings.size)[1]}
                             : gfx::Extent2D{.width = kDefaultWidth, .height = kDefaultHeight};
    }
    int w = 0;
    int h = 0;
    glfwGetFramebufferSize(window, &w, &h);
    return {.width = static_cast<uint32_t>(std::max(w, 1)), .height = static_cast<uint32_t>(std::max(h, 1))};
}

}  // namespace

struct DeviceGlfwCallbacks {
    static void framebufferSize(GLFWwindow* w, int /*width*/, int /*height*/) {
        static_cast<Device*>(glfwGetWindowUserPointer(w))->framebufferResized_ = true;
    }
};

Device::Device(const RenderSettings& settings) : Device(settings, std::nullopt) {}

Device::Device(const RenderSettings& settings, const std::optional<ContextConfig>& adopt)
    : glfw_(adopt ? nullptr : initGlfw(settings)),
      window_(adopt ? vkw::Window{} : createWindow(settings)),
      ctx_(adopt ? createContext(*adopt, nullptr)
                 : createContext({.validationStrict = settings.validationStrict,
                                   .headless = settings.headless,
                                   .needSwapchain = true,
                                   .disableRayTracing = settings.noRt},
                                  window_.get())),
      swapchain_(adopt ? nullptr
                       : std::make_unique<Swapchain>(ctx_, window_.get(), initialSize(window_.get(), settings).width,
                                                     initialSize(window_.get(), settings).height)),
      frames_(ctx_),
      upload_(ctx_),
      bindless_(ctx_, upload_) {
    frames_.setBindless(&bindless_);
    headlessExtent_ = initialSize(nullptr, settings);
    if (window_) {
        glfwSetWindowUserPointer(window_.get(), this);
        glfwSetFramebufferSizeCallback(window_.get(), &DeviceGlfwCallbacks::framebufferSize);
    }
}

Device::~Device() {
    if (ctx_) {
        waitIdle();
        bindless_.flushRetired();
    }
}

void Device::waitIdle() {
    if (ctx_) {
        gfx::waitIdle(ctx_);
    }
}

auto Device::shouldClose() const -> bool {
    return window_ && glfwWindowShouldClose(window_.get()) != GLFW_FALSE;
}

void Device::pollEvents() {
    if (window_) {
        glfwPollEvents();
    }
}

void Device::registerScreenResources(ScreenResources* resources) {
    screenResources_.push_back(resources);
}

void Device::requestResize(gfx::Extent2D extent) {
    if (window_) {
        // extent is in framebuffer pixels; glfwSetWindowSize takes window (screen) coordinates.
        int windowW = 0, windowH = 0, fbW = 0, fbH = 0;
        glfwGetWindowSize(window_.get(), &windowW, &windowH);
        glfwGetFramebufferSize(window_.get(), &fbW, &fbH);
        const double scaleX = (fbW > 0 && windowW > 0) ? static_cast<double>(windowW) / fbW : 1.0;
        const double scaleY = (fbH > 0 && windowH > 0) ? static_cast<double>(windowH) / fbH : 1.0;
        glfwSetWindowSize(window_.get(), static_cast<int>(extent.width * scaleX),
                          static_cast<int>(extent.height * scaleY));
        return;
    }
    headlessExtent_ = extent;
    framebufferResized_ = true;
}

auto Device::onResize() -> bool {
    if (!swapchain_) {
        framebufferResized_ = false;
        swapchainOutOfDate_ = false;
        return true;
    }
    if (window_) {
        int w = 0;
        int h = 0;
        glfwGetFramebufferSize(window_.get(), &w, &h);
        while ((w == 0 || h == 0) && glfwWindowShouldClose(window_.get()) == GLFW_FALSE) {
            glfwWaitEvents();  // minimized: nothing to render to
            glfwGetFramebufferSize(window_.get(), &w, &h);
        }
        if (w == 0 || h == 0) {
            return false;  // window closed while paused
        }
        waitIdle();
        swapchain_->recreate(static_cast<uint32_t>(w), static_cast<uint32_t>(h));
    } else {
        waitIdle();
        swapchain_->recreate(headlessExtent_.width, headlessExtent_.height);
    }
    bindless_.flushRetired();  // device is idle (waited above)
    for (ScreenResources* r : screenResources_) {
        r->resize(swapchain_->extent());
    }
    framebufferResized_ = false;
    swapchainOutOfDate_ = false;
    return true;
}
