#include "gfx/swapchain.hpp"

#include <GLFW/glfw3.h>
#include <algorithm>

using vkw::chk;

FrameRing::FrameRing(const Context& ctx) {
    const VkDevice device = ctx.device.get();
    const VkCommandPoolCreateInfo poolCI{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx.queueFamily,
    };
    const VkSemaphoreCreateInfo semCI{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    const VkFenceCreateInfo fenceCI{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                                    .flags = VK_FENCE_CREATE_SIGNALED_BIT};
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        Slot& slot = slots_[i];
        slot.pool = vkw::create<vkw::CommandPool>(device, poolCI, vkCreateCommandPool);
        const VkCommandBufferAllocateInfo allocInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = slot.pool.get(),
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        chk(vkAllocateCommandBuffers(device, &allocInfo, &cmd));
        slot.cmd = vkw::CommandBuffer{cmd, vkw::CommandBufferDeleter{.device = device, .pool = slot.pool.get()}};
        slot.imageAvailable = vkw::create<vkw::Semaphore>(device, semCI, vkCreateSemaphore);
        slot.fence = vkw::create<vkw::Fence>(device, fenceCI, vkCreateFence);
        view_[i] = Frame{.cmd = cmd, .imageAvailable = slot.imageAvailable.get(), .fence = slot.fence.get()};
    }
}

Swapchain::Swapchain(const Context& ctx, GLFWwindow* windowOrNull, uint32_t w, uint32_t h) : ctx_(&ctx) {
    VkSurfaceKHR raw = VK_NULL_HANDLE;
    if (windowOrNull != nullptr) {
        chk(glfwCreateWindowSurface(ctx.instance.get(), windowOrNull, nullptr, &raw));
    } else {
        const VkHeadlessSurfaceCreateInfoEXT ci{.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
        chk(vkCreateHeadlessSurfaceEXT(ctx.instance.get(), &ci, nullptr, &raw));
    }
    surface_ = vkw::Surface{raw, vkw::SurfaceDeleter{ctx.instance.get()}};

    uint32_t count = 0;
    chk(vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.phys, surface_.get(), &count, nullptr));
    std::vector<VkSurfaceFormatKHR> formats(count);
    chk(vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.phys, surface_.get(), &count, formats.data()));
    chk(!formats.empty());

    constexpr std::array<VkFormat, 2> kPreferred{VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    VkSurfaceFormatKHR picked = formats[0];
    bool found = false;
    for (VkFormat want : kPreferred) {
        for (const auto& f : formats) {
            if (f.format == want && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                picked = f;
                found = true;
                break;
            }
        }
        if (found) {
            break;
        }
    }
    format_ = picked.format;
    colorSpace_ = picked.colorSpace;

    build(w, h);
}

void Swapchain::recreate(uint32_t w, uint32_t h) {
    images_.clear();
    renderFinished_.clear();
    build(w, h);
}

void Swapchain::build(uint32_t w, uint32_t h) {
    VkSurfaceCapabilitiesKHR caps{};
    chk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx_->phys, surface_.get(), &caps));

    constexpr VkImageUsageFlags kUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    chk((caps.supportedUsageFlags & kUsage) == kUsage);

    extent_ = caps.currentExtent;
    if (caps.currentExtent.width == 0xFFFFFFFFU) {
        extent_ = {.width = std::clamp(w, caps.minImageExtent.width, caps.maxImageExtent.width),
                   .height = std::clamp(h, caps.minImageExtent.height, caps.maxImageExtent.height)};
    }

    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0) {
        imageCount = std::min(imageCount, caps.maxImageCount);
    }

    const VkSwapchainCreateInfoKHR ci{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = surface_.get(),
        .minImageCount = imageCount,
        .imageFormat = format_,
        .imageColorSpace = colorSpace_,
        .imageExtent = extent_,
        .imageArrayLayers = 1,
        .imageUsage = kUsage,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
        .oldSwapchain = swapchain_.get(),
    };
    swapchain_ = vkw::create<vkw::Swapchain>(ctx_->device.get(), ci, vkCreateSwapchainKHR);

    uint32_t count = 0;
    chk(vkGetSwapchainImagesKHR(ctx_->device.get(), swapchain_.get(), &count, nullptr));
    images_.resize(count);
    chk(vkGetSwapchainImagesKHR(ctx_->device.get(), swapchain_.get(), &count, images_.data()));

    const VkSemaphoreCreateInfo semCI{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    renderFinished_.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        renderFinished_.push_back(vkw::create<vkw::Semaphore>(ctx_->device.get(), semCI, vkCreateSemaphore));
    }
}

auto Swapchain::acquire(VkSemaphore imageAvailable) -> Acquired {
    Acquired out;
    out.result = vkAcquireNextImageKHR(ctx_->device.get(), swapchain_.get(), UINT64_MAX, imageAvailable, VK_NULL_HANDLE,
                                       &out.index);
    if (out.result != VK_SUCCESS && out.result != VK_SUBOPTIMAL_KHR && out.result != VK_ERROR_OUT_OF_DATE_KHR) {
        chk(out.result);
    }
    return out;
}

auto Swapchain::present(VkQueue queue, uint32_t index) -> VkResult {
    const VkSemaphore wait = renderFinished_[index].get();
    const VkSwapchainKHR sc = swapchain_.get();
    const VkPresentInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &wait,
        .swapchainCount = 1,
        .pSwapchains = &sc,
        .pImageIndices = &index,
    };
    const VkResult r = vkQueuePresentKHR(queue, &info);
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR && r != VK_ERROR_OUT_OF_DATE_KHR) {
        chk(r);
    }
    return r;
}
