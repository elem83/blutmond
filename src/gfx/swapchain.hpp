#pragma once

#include <cstdint>

#include "gfx/context.hpp"
#include "vkwrapper.hpp"

#include <array>
#include <vector>
#include <volk.h>

struct GLFWwindow;

struct ScreenResources {
    ScreenResources() = default;
    ScreenResources(const ScreenResources&) = delete;
    auto operator=(const ScreenResources&) -> ScreenResources& = delete;
    ScreenResources(ScreenResources&&) = delete;
    auto operator=(ScreenResources&&) -> ScreenResources& = delete;
    virtual ~ScreenResources() = default;
    virtual void resize(VkExtent2D extent) = 0;
};

// One frame in flight. Handles are owned by FrameRing.
struct Frame {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;  // created signaled; signaled again when this frame's submit completes
};

constexpr uint32_t kFramesInFlight = 2;

class FrameRing {
   public:
    explicit FrameRing(const Context& ctx);

    // Hands out frames round-robin.
    auto current() const -> Frame {
        return view_[index_];
    }
    auto index() const -> uint32_t {
        return index_;
    }
    void advance() {
        index_ = (index_ + 1) % kFramesInFlight;
    }

   private:
    struct Slot {
        vkw::CommandPool pool;
        vkw::CommandBuffer cmd;
        vkw::Semaphore imageAvailable;
        vkw::Fence fence;
    };
    std::array<Slot, kFramesInFlight> slots_;
    std::array<Frame, kFramesInFlight> view_{};
    uint32_t index_ = 0;
};

class Swapchain {
   public:
    struct Acquired {
        VkResult result = VK_SUCCESS;  // SUCCESS / SUBOPTIMAL (image usable) or OUT_OF_DATE (nothing acquired)
        uint32_t index = 0;
    };

    Swapchain(const Context& ctx, GLFWwindow* windowOrNull, uint32_t w, uint32_t h);

    // Caller must have waited for the device to be idle.
    void recreate(uint32_t w, uint32_t h);

    auto acquire(VkSemaphore imageAvailable) -> Acquired;
    auto present(VkQueue queue, uint32_t index) -> VkResult;

    auto extent() const -> VkExtent2D {
        return extent_;
    }
    auto format() const -> VkFormat {
        return format_;
    }
    auto images() const -> const std::vector<VkImage>& {
        return images_;
    }
    auto renderFinished(uint32_t index) const -> VkSemaphore {
        return renderFinished_[index].get();
    }

   private:
    void build(uint32_t w, uint32_t h);

    const Context* ctx_;
    vkw::Surface surface_;
    vkw::Swapchain swapchain_;
    VkExtent2D extent_{};
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR colorSpace_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    std::vector<VkImage> images_;
    std::vector<vkw::Semaphore> renderFinished_;  // one per swapchain image; present waits on these
};
