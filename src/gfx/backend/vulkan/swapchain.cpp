#include "gfx/swapchain.hpp"

#include "gfx/api/presenter.hpp"
#include "gfx/backend/vulkan/command_encoder_vulkan.hpp"
#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/mapping.hpp"
#include "gfx/bindless.hpp"
#include "vkwrapper.hpp"

#include <GLFW/glfw3.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <string_view>

using vkw::chk;

namespace gfx {

namespace {

struct FrameSlotImpl {
    VkDevice device = VK_NULL_HANDLE;
    vkw::CommandPool pool;
    vkw::CommandBuffer cmd;
    vkw::Semaphore imageAvailable;
    vkw::Fence fence;
    std::unique_ptr<backend::vulkan::VulkanCommandEncoder> encoder;
};

auto frameSlot(const Fence& fence) -> FrameSlotImpl& {
    return *std::static_pointer_cast<FrameSlotImpl>(fence.impl);
}

}

struct FrameRing::Impl {
    std::array<std::shared_ptr<FrameSlotImpl>, kFramesInFlight> slots;
    Bindless* bindless = nullptr;
};

FrameRing::FrameRing(const Context& ctx) : impl_(std::make_unique<Impl>()) {
    const VulkanContextImpl& raw = vulkanImpl(ctx);
    const VkDevice device = raw.device.get();
    const VkCommandPoolCreateInfo poolCI{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = raw.queueFamily,
    };
    const VkSemaphoreCreateInfo semCI{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    const VkFenceCreateInfo fenceCI{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                                    .flags = VK_FENCE_CREATE_SIGNALED_BIT};
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        auto slot = std::make_shared<FrameSlotImpl>();
        slot->device = device;
        slot->pool = vkw::create<vkw::CommandPool>(device, poolCI, vkCreateCommandPool);
        const VkCommandBufferAllocateInfo allocInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = slot->pool.get(),
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        chk(vkAllocateCommandBuffers(device, &allocInfo, &cmd));
        slot->cmd = vkw::CommandBuffer{cmd, vkw::CommandBufferDeleter{.device = device, .pool = slot->pool.get()}};
        slot->imageAvailable = vkw::create<vkw::Semaphore>(device, semCI, vkCreateSemaphore);
        slot->fence = vkw::create<vkw::Fence>(device, fenceCI, vkCreateFence);
        slot->encoder = std::make_unique<backend::vulkan::VulkanCommandEncoder>(cmd, ctx, nullptr);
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
    return Frame{.encoder = slot->encoder.get(), .fence = Fence{.impl = slot}};
}

auto FrameRing::index() const -> uint32_t {
    return index_;
}

void FrameRing::advance() {
    index_ = (index_ + 1) % kFramesInFlight;
}

struct Swapchain::Impl {
    const Context* ctx = nullptr;
    const VulkanContextImpl* raw = nullptr;
    vkw::Surface surface;
    vkw::Swapchain swapchain;
    Extent2D extent{};
    Format format = Format::Undefined;
    VkColorSpaceKHR colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    std::vector<Image> images;
    std::vector<vkw::Semaphore> renderFinished;
};

Swapchain::Swapchain(const Context& ctx, GLFWwindow* windowOrNull, uint32_t w, uint32_t h)
    : impl_(std::make_unique<Impl>()) {
    impl_->ctx = &ctx;
    impl_->raw = &vulkanImpl(ctx);
    const VulkanContextImpl& raw = *impl_->raw;
    VkSurfaceKHR surfaceRaw = VK_NULL_HANDLE;
    if (windowOrNull != nullptr) {
        chk(glfwCreateWindowSurface(raw.instance.get(), windowOrNull, nullptr, &surfaceRaw));
    } else {
        const VkHeadlessSurfaceCreateInfoEXT ci{.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
        chk(vkCreateHeadlessSurfaceEXT(raw.instance.get(), &ci, nullptr, &surfaceRaw));
    }
    impl_->surface = vkw::Surface{surfaceRaw, vkw::SurfaceDeleter{raw.instance.get()}};

    uint32_t formatCount = 0;
    chk(vkGetPhysicalDeviceSurfaceFormatsKHR(raw.phys, impl_->surface.get(), &formatCount, nullptr));
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    chk(vkGetPhysicalDeviceSurfaceFormatsKHR(raw.phys, impl_->surface.get(), &formatCount, formats.data()));
    chk(!formats.empty());

    constexpr std::array<VkFormat, 2> kPreferred{VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    VkSurfaceFormatKHR picked = formats[0];
    bool found = false;
    for (VkFormat want : kPreferred) {
        for (const auto& candidate : formats) {
            if (candidate.format == want && candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                picked = candidate;
                found = true;
                break;
            }
        }
        if (found) {
            break;
        }
    }
    impl_->format = backend::vulkan::fromVkFormat(picked.format);
    impl_->colorSpace = picked.colorSpace;

    build(w, h);
}

Swapchain::~Swapchain() = default;

void Swapchain::build(uint32_t w, uint32_t h) {
    Impl& impl = *impl_;
    const VulkanContextImpl& raw = *impl.raw;
    VkSurfaceCapabilitiesKHR caps{};
    chk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(raw.phys, impl.surface.get(), &caps));

    constexpr VkImageUsageFlags kUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    chk((caps.supportedUsageFlags & kUsage) == kUsage);

    impl.extent = {.width = caps.currentExtent.width, .height = caps.currentExtent.height};
    if (caps.currentExtent.width == 0xFFFFFFFFU) {
        impl.extent = {.width = std::clamp(w, caps.minImageExtent.width, caps.maxImageExtent.width),
                       .height = std::clamp(h, caps.minImageExtent.height, caps.maxImageExtent.height)};
    }

    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0) {
        imageCount = std::min(imageCount, caps.maxImageCount);
    }

    uint32_t presentModeCount = 0;
    chk(vkGetPhysicalDeviceSurfacePresentModesKHR(raw.phys, impl.surface.get(), &presentModeCount, nullptr));
    std::vector<VkPresentModeKHR> presentModes(presentModeCount);
    chk(vkGetPhysicalDeviceSurfacePresentModesKHR(raw.phys, impl.surface.get(), &presentModeCount,
                                                 presentModes.data()));
    auto supportsPresentMode = [&](const VkPresentModeKHR mode) {
        return std::find(presentModes.begin(), presentModes.end(), mode) != presentModes.end();
    };
    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
    if (const char* env = std::getenv("BLUTMOND_PRESENT_MODE"); env != nullptr) {
        const std::string_view requested{env};
        if (requested == "immediate") {
            presentMode = supportsPresentMode(VK_PRESENT_MODE_IMMEDIATE_KHR) ? VK_PRESENT_MODE_IMMEDIATE_KHR
                                                                              : VK_PRESENT_MODE_FIFO_KHR;
        } else if (requested == "mailbox") {
            presentMode = supportsPresentMode(VK_PRESENT_MODE_MAILBOX_KHR) ? VK_PRESENT_MODE_MAILBOX_KHR
                                                                            : VK_PRESENT_MODE_FIFO_KHR;
        } else if (requested == "fifo" || requested == "vsync") {
            presentMode = VK_PRESENT_MODE_FIFO_KHR;
        } else if (requested == "relaxed") {
            presentMode = supportsPresentMode(VK_PRESENT_MODE_FIFO_RELAXED_KHR) ? VK_PRESENT_MODE_FIFO_RELAXED_KHR
                                                                                 : VK_PRESENT_MODE_FIFO_KHR;
        }
    }
    const VkSwapchainCreateInfoKHR ci{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = impl.surface.get(),
        .minImageCount = imageCount,
        .imageFormat = backend::vulkan::toVkFormat(impl.format),
        .imageColorSpace = impl.colorSpace,
        .imageExtent = {.width = impl.extent.width, .height = impl.extent.height},
        .imageArrayLayers = 1,
        .imageUsage = kUsage,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = presentMode,
        .clipped = VK_TRUE,
        .oldSwapchain = impl.swapchain.get(),
    };
    impl.swapchain = vkw::create<vkw::Swapchain>(raw.device.get(), ci, vkCreateSwapchainKHR);

    uint32_t count = 0;
    chk(vkGetSwapchainImagesKHR(raw.device.get(), impl.swapchain.get(), &count, nullptr));
    std::vector<VkImage> vkImages(count);
    chk(vkGetSwapchainImagesKHR(raw.device.get(), impl.swapchain.get(), &count, vkImages.data()));

    impl.images.clear();
    impl.images.reserve(count);
    for (VkImage vkImage : vkImages) {
        Image image = backend::vulkan::makeRawImageHandle(vkImage);
        image.desc = ImageDesc{
            .format = impl.format,
            .extent = {.width = impl.extent.width, .height = impl.extent.height, .depth = 1},
            .mips = 1,
            .layers = 1,
            .samples = 1,
            .usage = ImageUsage::ColorAttachment | ImageUsage::TransferDst,
            .viewType = ViewType::View2D,
        };
        image.view = backend::vulkan::makeImageViewHandle(vkw::create<vkw::ImageView>(
            raw.device.get(),
            VkImageViewCreateInfo{
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = vkImage,
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = backend::vulkan::toVkFormat(impl.format),
                .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1},
            },
            vkCreateImageView));
        impl.images.push_back(std::move(image));
    }

    const VkSemaphoreCreateInfo semCI{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    impl.renderFinished.clear();
    impl.renderFinished.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        impl.renderFinished.push_back(vkw::create<vkw::Semaphore>(raw.device.get(), semCI, vkCreateSemaphore));
    }
}

void Swapchain::recreate(uint32_t w, uint32_t h) {
    impl_->images.clear();
    impl_->renderFinished.clear();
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
    FrameSlotImpl& slot = frameSlot(fence);
    const VkFence vkFence = slot.fence.get();
    chk(vkWaitForFences(slot.device, 1, &vkFence, VK_TRUE, UINT64_MAX));
}

void resetFence(const Fence& fence) {
    FrameSlotImpl& slot = frameSlot(fence);
    const VkFence vkFence = slot.fence.get();
    chk(vkResetFences(slot.device, 1, &vkFence));
}

auto acquireSwapchainImage(Swapchain& swapchain, const Frame& frame) -> SwapchainAcquired {
    Swapchain::Impl& impl = *swapchain.impl_;
    FrameSlotImpl& slot = frameSlot(frame.fence);
    SwapchainAcquired out;
    const VkResult result = vkAcquireNextImageKHR(impl.raw->device.get(), impl.swapchain.get(), UINT64_MAX,
                                                  slot.imageAvailable.get(), VK_NULL_HANDLE, &out.index);
    out.outOfDate = result == VK_ERROR_OUT_OF_DATE_KHR;
    out.suboptimal = result == VK_SUBOPTIMAL_KHR;
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR && result != VK_ERROR_OUT_OF_DATE_KHR) {
        chk(result);
    }
    return out;
}

void submitFrame(const Context& ctx, Swapchain* swapchainOrNull, const Frame& frame, uint32_t imageIndex) {
    FrameSlotImpl& slot = frameSlot(frame.fence);
    auto* encoder = static_cast<backend::vulkan::VulkanCommandEncoder*>(frame.encoder);
    const VkCommandBuffer cmd = encoder->cmd();
    VkSemaphoreSubmitInfo wait{};
    VkSemaphoreSubmitInfo signal{};
    const VkCommandBufferSubmitInfo cmdInfo{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
    const VkSubmitInfo2 submit{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = swapchainOrNull != nullptr ? 1u : 0u,
        .pWaitSemaphoreInfos = swapchainOrNull != nullptr ? &wait : nullptr,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &cmdInfo,
        .signalSemaphoreInfoCount = swapchainOrNull != nullptr ? 1u : 0u,
        .pSignalSemaphoreInfos = swapchainOrNull != nullptr ? &signal : nullptr,
    };
    if (swapchainOrNull != nullptr) {
        wait = VkSemaphoreSubmitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = slot.imageAvailable.get(),
            .stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        };
        signal = VkSemaphoreSubmitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = swapchainOrNull->impl_->renderFinished[imageIndex].get(),
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        };
    }
    chk(vkQueueSubmit2(vkQueue(ctx), 1, &submit, slot.fence.get()));
}

auto presentFrame(const Context& ctx, Swapchain& swapchain, uint32_t imageIndex) -> PresentResult {
    Swapchain::Impl& impl = *swapchain.impl_;
    const VkSemaphore wait = impl.renderFinished[imageIndex].get();
    const VkSwapchainKHR sc = impl.swapchain.get();
    const VkPresentInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &wait,
        .swapchainCount = 1,
        .pSwapchains = &sc,
        .pImageIndices = &imageIndex,
    };
    const VkResult result = vkQueuePresentKHR(vkQueue(ctx), &info);
    if (result == VK_ERROR_OUT_OF_DATE_KHR) {
        return PresentResult::OutOfDate;
    }
    if (result == VK_SUBOPTIMAL_KHR) {
        return PresentResult::Suboptimal;
    }
    chk(result);
    return PresentResult::Presented;
}

}
