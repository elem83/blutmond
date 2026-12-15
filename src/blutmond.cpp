#include "blutmond.hpp"

#include "gfx/api/presenter.hpp"

#include <cstring>

#include <algorithm>
#include <print>
#include <stb_image_write.h>

using vkw::chk;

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

void resizeView(View& view, const std::span<ScreenResources*> resources, const gfx::Extent2D extent) {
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

void ViewResources::resize(const gfx::Extent2D extent) {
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
    const gfx::Extent2D swapchainExtent = device.swapchain().extent();

    gfx::waitFence(frame.fence);
    device.bindless().advanceFrame(frameIndex);
    renderer.collectGpuTimers(device.frames().index(), frameIndex);

    const gfx::SwapchainAcquired acquired = gfx::acquireSwapchainImage(device.swapchain(), frame);
    if (acquired.outOfDate) {
        device.markSwapchainOutOfDate();
        return FrameStatus::OutOfDate;
    }
    if (acquired.suboptimal) {
        device.markSwapchainOutOfDate();
    }

    gfx::resetFence(frame.fence);
    frame.encoder->reset();
    frame.encoder->begin();

    const FrameContext frameContext{
        .slot = device.frames().index(),
        .frameIndex = frameIndex,
        .dt = dt,
        .encoder = frame.encoder,
        .target =
            swapchainTarget(device.swapchain().images()[acquired.index], device.swapchain().format(), swapchainExtent),
        .smoothedFrameMs = smoothedFrameMs,
    };
    renderer.renderView(view, frameContext);

    frame.encoder->end();
    gfx::submitFrame(device.context(), &device.swapchain(), frame, acquired.index);

    const gfx::PresentResult presented = gfx::presentFrame(device.context(), device.swapchain(), acquired.index);
    if (presented == gfx::PresentResult::OutOfDate || presented == gfx::PresentResult::Suboptimal) {
        device.markSwapchainOutOfDate();
    }

    device.frames().advance();
    return FrameStatus::Rendered;
}

ImageReadback::ImageReadback(const Context& ctx) : ctx_(&ctx) {}

ImageReadback::~ImageReadback() = default;

auto ImageReadback::read(UploadContext& upload, const gfx::Image& image, const gfx::ImageState layout,
                         const gfx::Extent2D extent, const gfx::Format format, std::vector<uint8_t>& rgba) -> bool {
    if (!image || layout == gfx::ImageState::Undefined) {
        std::println(stderr, "readback: nothing has been rendered yet");
        return false;
    }
    const uint64_t bytesPerPixel = formatPixelBytes(format);
    if (bytesPerPixel != 4) {
        std::println(stderr, "readback: format {} is not 4 bytes per pixel", static_cast<int>(format));
        return false;
    }
    const auto size = static_cast<gfx::DeviceSize>(extent.width) * static_cast<gfx::DeviceSize>(extent.height) * 4;
    if (!haveStaging_ || staging_.size != size) {
        if (haveStaging_) {
            gfx::waitIdle(*ctx_);
        }
        staging_ = createBuffer(*ctx_, size, gfx::BufferUsage::None, MemKind::Readback);
        haveStaging_ = true;
    }
    gfx::waitIdle(*ctx_);
    upload.immediateSubmit([&](gfx::CommandEncoder& cmd) {
        cmd.copyImageToBuffer(image, layout, staging_,
                              std::array{gfx::BufferImageCopy{.aspect = gfx::Aspect::Color,
                                                    .layerCount = 1,
                                                    .extent = {.width = extent.width,
                                                               .height = extent.height,
                                                               .depth = 1}}});
        cmd.pipelineBarriers(std::array{gfx::BufferBarrier{.buffer = &staging_,
                                                 .offset = 0,
                                                 .size = gfx::kWholeSize,
                                                 .srcStage = gfx::Stage::Transfer,
                                                 .srcAccess = gfx::Access::TransferWrite,
                                                 .dstStage = gfx::Stage::Host,
                                                 .dstAccess = gfx::Access::HostRead}},
                             {}, {});
    });
    invalidateBuffer(*ctx_, staging_);
    rgba.resize(static_cast<size_t>(size));
    std::memcpy(rgba.data(), staging_.mapped, rgba.size());
    return true;
}

auto writePng(const std::filesystem::path& path, const gfx::Extent2D extent, const std::span<const uint8_t> rgba) -> bool {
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
