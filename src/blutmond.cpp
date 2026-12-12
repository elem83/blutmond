#include "blutmond.hpp"

#include <cstring>

#include <algorithm>
#include <print>
#include <stb_image_write.h>

using vkw::chk;

namespace {

constexpr VkPipelineStageFlags2 kAcquireWaitStage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;

}  // namespace

namespace blutmond {

auto defaultSettings() -> Settings {
    return defaultRenderSettings();
}

auto makeDeviceSettings(const Config& config) -> Settings {
    Settings settings = defaultRenderSettings();
    settings.headless = config.window == nullptr;
    settings.validationStrict = config.validationLayers;
    settings.noRt = config.disableRayTracing;
    // device only reads Settings::size when it creates the offscreen (headless) swapchain.
    settings.size = std::array<uint32_t, 2>{config.extent.width, config.extent.height};
    return settings;
}

auto envFor(Device& device) -> RendererEnv {
    return RendererEnv{
        .context = &device.context(),
        .bindless = &device.bindless(),
        .upload = &device.upload(),
        .window = device.window(),
        .swapchainImages = device.hasSwapchain() ? static_cast<uint32_t>(device.swapchain().images().size()) : 2U,
        .registerScreen =
            [](void* user, ScreenResources* resources) {
                static_cast<Device*>(user)->registerScreenResources(resources);
            },
        .user = &device,
    };
}

void registerView(Device& device, Renderer& renderer, View& view) {
    device.registerScreenResources(&view.ldr());
    renderer.registerScreenResources(view);
}

void resizeView(View& view, const std::span<ScreenResources*> resources, const VkExtent2D extent) {
    view.ldr().resize(extent);
    for (ScreenResources* resource : resources) {
        if (resource != nullptr && resource != &view.ldr()) {
            resource->resize(extent);
        }
    }
    view.afterResize();
}

ViewResources::ViewResources(View& view) : view_(&view), extent_(view.extent()) {
    resources_.push_back(&view.ldr());
}

void ViewResources::add(ScreenResources* resources) {
    if (resources == nullptr || std::ranges::find(resources_, resources) != resources_.end()) {
        return;
    }
    resources_.push_back(resources);
}

void ViewResources::addScreen(void* user, ScreenResources* resources) {
    if (user != nullptr) {
        static_cast<ViewResources*>(user)->add(resources);
    }
}

void ViewResources::resize(const VkExtent2D extent) {
    if (extent.width == extent_.width && extent.height == extent_.height) {
        return;
    }
    resizeView(*view_, resources_, extent);
    extent_ = extent;
}

auto ViewResources::resources() -> std::span<ScreenResources*> {
    return resources_;
}

auto renderSwapchainFrame(Device& device, Renderer& renderer, View& view, const uint64_t frameIndex, const float dt,
                          const float smoothedFrameMs) -> FrameStatus {
    const ::Frame frame = device.frames().current();
    const VkDevice vkDevice = device.context().device.get();
    const VkExtent2D swapchainExtent = device.swapchain().extent();

    chk(vkWaitForFences(vkDevice, 1, &frame.fence, VK_TRUE, UINT64_MAX));
    device.bindless().advanceFrame(frameIndex);
    renderer.collectGpuTimers(device.frames().index(), frameIndex);

    const Swapchain::Acquired acquired = device.swapchain().acquire(frame.imageAvailable);
    if (acquired.result == VK_ERROR_OUT_OF_DATE_KHR) {
        device.markSwapchainOutOfDate();
        return FrameStatus::OutOfDate;
    }
    if (acquired.result == VK_SUBOPTIMAL_KHR) {
        device.markSwapchainOutOfDate();  // still usable: render this frame, resize before the next one
    }

    chk(vkResetFences(vkDevice, 1, &frame.fence));
    chk(vkResetCommandBuffer(frame.cmd, 0));
    const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    chk(vkBeginCommandBuffer(frame.cmd, &begin));

    const FrameContext frameContext{
        .slot = device.frames().index(),
        .frameIndex = frameIndex,
        .dt = dt,
        .cmd = frame.cmd,
        .target =
            swapchainTarget(device.swapchain().images()[acquired.index], device.swapchain().format(), swapchainExtent),
        .smoothedFrameMs = smoothedFrameMs,
    };
    renderer.renderView(view, frameContext);

    chk(vkEndCommandBuffer(frame.cmd));

    const VkSemaphoreSubmitInfo wait{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                     .semaphore = frame.imageAvailable,
                                     .stageMask = kAcquireWaitStage};
    const VkSemaphoreSubmitInfo signal{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                       .semaphore = device.swapchain().renderFinished(acquired.index),
                                       .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    const VkCommandBufferSubmitInfo cmdInfo{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                                            .commandBuffer = frame.cmd};
    const VkSubmitInfo2 submit{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = 1,
        .pWaitSemaphoreInfos = &wait,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &cmdInfo,
        .signalSemaphoreInfoCount = 1,
        .pSignalSemaphoreInfos = &signal,
    };
    chk(vkQueueSubmit2(device.context().queue, 1, &submit, frame.fence));

    const VkResult presented = device.swapchain().present(device.context().queue, acquired.index);
    if (presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR) {
        device.markSwapchainOutOfDate();
    }

    device.frames().advance();
    return FrameStatus::Rendered;
}

ImageReadback::ImageReadback(const Context& ctx) : ctx_(&ctx) {}

ImageReadback::~ImageReadback() = default;

auto ImageReadback::read(UploadContext& upload, const VkImage image, const VkImageLayout layout,
                         const VkExtent2D extent, const VkFormat format, std::vector<uint8_t>& rgba) -> bool {
    if (image == VK_NULL_HANDLE || layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        std::println(stderr, "readback: nothing has been rendered yet");
        return false;
    }
    const uint64_t bytesPerPixel = formatPixelBytes(format);
    if (bytesPerPixel != 4) {
        std::println(stderr, "readback: format {} is not 4 bytes per pixel", static_cast<int>(format));
        return false;
    }
    const auto size = static_cast<VkDeviceSize>(extent.width) * static_cast<VkDeviceSize>(extent.height) * 4;
    if (!haveStaging_ || staging_.size != size) {
        if (haveStaging_) {
            chk(vkDeviceWaitIdle(ctx_->device.get()));
        }
        staging_ = createBuffer(*ctx_, size, 0, MemKind::Readback);
        haveStaging_ = true;
    }
    chk(vkDeviceWaitIdle(ctx_->device.get()));
    upload.immediateSubmit([&](const VkCommandBuffer cmd) {
        const VkBufferImageCopy copy{
            .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                 .mipLevel = 0,
                                 .baseArrayLayer = 0,
                                 .layerCount = 1},
            .imageExtent = {.width = extent.width, .height = extent.height, .depth = 1},
        };
        vkCmdCopyImageToBuffer(cmd, image, layout, staging_.handle(), 1, &copy);
        const VkBufferMemoryBarrier2 toHost{.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                                            .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                                            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                            .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                                            .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                                            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                            .buffer = staging_.handle(),
                                            .offset = 0,
                                            .size = VK_WHOLE_SIZE};
        const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                   .bufferMemoryBarrierCount = 1,
                                   .pBufferMemoryBarriers = &toHost};
        vkCmdPipelineBarrier2(cmd, &dep);
    });
    invalidateBuffer(*ctx_, staging_);
    rgba.resize(static_cast<size_t>(size));
    std::memcpy(rgba.data(), staging_.mapped, rgba.size());
    return true;
}

auto writePng(const std::filesystem::path& path, const VkExtent2D extent, const std::span<const uint8_t> rgba) -> bool {
    const size_t wanted = static_cast<size_t>(extent.width) * static_cast<size_t>(extent.height) * 4U;
    if (rgba.size() < wanted) {
        std::println(stderr, "png: {} bytes is less than {}x{} RGBA", rgba.size(), extent.width, extent.height);
        return false;
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            std::println(stderr, "png: cannot create {}: {}", path.parent_path().string(), ec.message());
            return false;
        }
    }
    const int ok = stbi_write_png(path.string().c_str(), static_cast<int>(extent.width),
                                  static_cast<int>(extent.height), 4, rgba.data(), static_cast<int>(extent.width * 4U));
    if (ok == 0) {
        std::println(stderr, "png: failed to write {}", path.string());
        return false;
    }
    return true;
}

}  // namespace blutmond
