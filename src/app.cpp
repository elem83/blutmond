#include "app.hpp"

#include <chrono>
#include <cmath>
#include <cstring>

#include "render/globals.hpp"
#include "render/overlay_math.hpp"
#include "render/shadow_math.hpp"

#include <GLFW/glfw3.h>
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <format>
#include <print>
#include <stb_image_write.h>
#include <string>
#include <vector>
#include <volk.h>

using vkw::chk;

namespace {

constexpr VkPipelineStageFlags2 kAcquireWaitStage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;

auto rendererEnv(Device& device) -> RendererEnv {
    return RendererEnv{
        .context = &device.context(),
        .bindless = &device.bindless(),
        .upload = &device.upload(),
        .window = device.window(),
        .swapchainImages = static_cast<uint32_t>(device.swapchain().images().size()),
        .registerScreen =
            [](void* user, ScreenResources* resources) {
                static_cast<Device*>(user)->registerScreenResources(resources);
            },
        .user = &device,
    };
}

}  // namespace

App::App(RenderSettings settings)
    : settings_(std::move(settings)),
      device_(settings_),
      scene_(device_.context(), device_.bindless(), device_.upload()),
      view_(device_.context(), device_.bindless(), device_.upload(), settings_, device_.swapchain().extent()),
      renderer_(rendererEnv(device_), view_, settings_) {
    applyViewSettings(settings_, view_);
    device_.registerScreenResources(&view_.ldr());
    renderer_.registerScreenResources(view_);
}

App::~App() = default;

void App::onResize() {
    if (device_.onResize()) {
        scene_.afterResize();
        view_.afterResize();
    }
}

void App::pollDebugViewKeys() {
    GLFWwindow* window = device_.window();
    if (window == nullptr) {
        return;
    }
    const bool escapeDown = glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS;
    if (escapeDown && !escapeDown_) {
        mouseCaptured_ = !mouseCaptured_;
        glfwSetInputMode(window, GLFW_CURSOR, mouseCaptured_ ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
        if (mouseCaptured_) {
            view_.camera().resetMouseState();
        }
        std::println("mouse capture: {}", mouseCaptured_ ? "enabled" : "disabled");
    }
    escapeDown_ = escapeDown;

    const bool f1Down = glfwGetKey(window, GLFW_KEY_F1) == GLFW_PRESS;
    if (f1Down && !f1Down_) {
        renderer_.setOverlayVisible(!renderer_.overlayVisible());
        std::println("overlay: {}", renderer_.overlayVisible() ? "visible" : "hidden");
    }
    f1Down_ = f1Down;

    constexpr float kSunElevationStep = 1.0F;
    constexpr float kSunAzimuthStep = 1.0F;
    constexpr float kSunAngleStep = 0.1F;
    constexpr float kSunMinElevation = -89.0F;
    constexpr float kSunMaxElevation = 89.0F;
    constexpr float kSunMinAngle = 0.0F;
    constexpr float kSunMaxAngle = 10.0F;
    SunSettings& sun = renderer_.sun();
    if (glfwGetKey(window, GLFW_KEY_U) == GLFW_PRESS) {
        sun.elevation = std::min(sun.elevation + glm::radians(kSunElevationStep), glm::radians(kSunMaxElevation));
        sun.color = sunColorForElevation(sun.elevation);
        std::println("sun elevation: {:.1f} deg", glm::degrees(sun.elevation));
    }
    if (glfwGetKey(window, GLFW_KEY_J) == GLFW_PRESS) {
        sun.elevation = std::max(sun.elevation - glm::radians(kSunElevationStep), glm::radians(kSunMinElevation));
        sun.color = sunColorForElevation(sun.elevation);
        std::println("sun elevation: {:.1f} deg", glm::degrees(sun.elevation));
    }
    if (glfwGetKey(window, GLFW_KEY_I) == GLFW_PRESS) {
        sun.azimuth += glm::radians(kSunAzimuthStep);
        std::println("sun azimuth: {:.1f} deg", glm::degrees(sun.azimuth));
    }
    if (glfwGetKey(window, GLFW_KEY_K) == GLFW_PRESS) {
        sun.azimuth -= glm::radians(kSunAzimuthStep);
        std::println("sun azimuth: {:.1f} deg", glm::degrees(sun.azimuth));
    }
    if (glfwGetKey(window, GLFW_KEY_O) == GLFW_PRESS) {
        sun.sunTanRadius = std::min(sun.sunTanRadius + glm::radians(kSunAngleStep), glm::radians(kSunMaxAngle));
        std::println("sun angle: {:.2f} deg", glm::degrees(sun.sunTanRadius));
    }
    if (glfwGetKey(window, GLFW_KEY_L) == GLFW_PRESS) {
        sun.sunTanRadius = std::max(sun.sunTanRadius - glm::radians(kSunAngleStep), kSunMinAngle);
        std::println("sun angle: {:.2f} deg", glm::degrees(sun.sunTanRadius));
    }

    DebugViewSettings& debugView = view_.debugView();
    for (int digit = 0; digit <= 9; ++digit) {
        const bool down = glfwGetKey(window, GLFW_KEY_0 + digit) == GLFW_PRESS;
        if (down && !digitDown_[static_cast<size_t>(digit)]) {
            debugView.view = static_cast<uint32_t>(digit);
            std::println("debug view {}: {}", digit, debugViewName(static_cast<uint32_t>(digit)));
        }
        digitDown_[static_cast<size_t>(digit)] = down;
    }
    const bool lower = glfwGetKey(window, GLFW_KEY_LEFT_BRACKET) == GLFW_PRESS;
    const bool higher = glfwGetKey(window, GLFW_KEY_RIGHT_BRACKET) == GLFW_PRESS;
    if (higher && !bracketDown_[1]) {
        debugView.hizMip = std::min(debugView.hizMip + 1U, renderer_.hizMipCount() - 1U);
        std::println("hiz mip {}", debugView.hizMip);
    }
    if (lower && !bracketDown_[0] && debugView.hizMip > 0) {
        --debugView.hizMip;
        std::println("hiz mip {}", debugView.hizMip);
    }
    bracketDown_ = {lower, higher};
}

void App::applyToggle(const std::string& name) {
    if (name == "taa") {
        settings_.taa = !settings_.taa;
    } else if (name == "gtao") {
        settings_.noAo = !settings_.noAo;
    } else if (name == "bloom") {
        settings_.noBloom = !settings_.noBloom;
    } else if (name == "shadows") {
        settings_.noShadows = !settings_.noShadows;
    } else if (name == "pgi") {
        settings_.noGi = !settings_.noGi;
    } else if (name == "hiz") {
        settings_.noHiz = !settings_.noHiz;
    } else if (name == "cull") {
        settings_.cullSettings = settings_.cullSettings == 0 ? 1 : 0;
    } else if (name == "debug-view") {
        view_.debugView().view = view_.debugView().view == 3 ? 2U : 3U;
    } else if (name == "exposure" || name == "bloom-strength") {
        if (!toggleOriginal_.contains(name)) {
            toggleOriginal_[name] = name == "exposure" ? settings_.exposureCompEv : settings_.bloomStrength;
        }
        const bool on = !toggleOn_[name];
        toggleOn_[name] = on;
        if (name == "exposure") {
            settings_.exposureCompEv = on ? toggleOriginal_[name] + 0.5F : toggleOriginal_[name];
        } else {
            settings_.bloomStrength = on ? std::min(0.8F, toggleOriginal_[name] + 0.4F) : toggleOriginal_[name];
        }
    } else {
        std::println(stderr, "toggle: unknown name '{}'", name);
        return;
    }
    std::println("toggle: frame {} '{}'", framesRendered_, name);
}

void App::applyMutationTestStep() {
    const scene::runtime::MeshHandle mesh = scene_.meshHandle(0);
    if (!scene::runtime::isValidHandle(mesh)) {
        return;
    }
    for (size_t i = 0; i < mutationInstances_.size(); ++i) {
        const float x = static_cast<float>(i % 16U) * 0.25F;
        const float z = static_cast<float>(framesRendered_ % 40U) * 0.05F;
        scene_.setTransform(mutationInstances_[i], glm::translate(glm::mat4{1.0F}, glm::vec3{x, 0.0F, z}));
    }
    if ((framesRendered_ % 3U) == 0U) {
        const auto handle = scene_.spawn(mesh, std::nullopt,
                                         glm::translate(glm::mat4{1.0F}, glm::vec3{2.0F, 0.0F, 2.0F}));
        if (scene::runtime::isValidHandle(handle)) {
            mutationInstances_.push_back(handle);
        }
    }
    if (mutationInstances_.size() > 64U) {
        scene_.despawn(mutationInstances_.front());
        mutationInstances_.erase(mutationInstances_.begin());
    }
    if (!mutationInstances_.empty() && (framesRendered_ % 11U) == 0U) {
        const scene::runtime::MaterialHandle material = scene_.materialHandle(0);
        if (scene::runtime::isValidHandle(material)) {
            scene_.setMaterial(mutationInstances_.front(), material);
        }
    }
    if (!mutationInstances_.empty() && (framesRendered_ % 13U) == 0U) {
        const bool visible = ((framesRendered_ / 13U) % 2U) == 0U;
        scene_.setVisible(mutationInstances_.front(), visible);
        scene_.setCastShadows(mutationInstances_.front(), visible);
    }
    if ((framesRendered_ % 7U) == 0U && mutationLights_.size() < 8U) {
        GpuLight light{};
        light.position = {0.0F, 3.0F, 0.0F};
        light.color = {1.0F, 0.85F, 0.7F};
        light.intensity = 20.0F;
        light.radius = 6.0F;
        const auto handle = scene_.addLight(light);
        if (scene::runtime::isValidHandle(handle)) {
            mutationLights_.push_back(handle);
        }
    }
}

void App::applyAssetTestStep() {
    if (settings_.assetTest == 0) {
        return;
    }
    if (framesRendered_ == 2 && !assetTestLoaded_) {
        assetTestHandle_ = scene_.loadAsset(
            kDefaultScenePath, glm::translate(glm::mat4{1.0F}, glm::vec3{6.0F, 0.0F, 3.0F}));
        assetTestLoaded_ = true;
        scene_.waitForAssets();
        std::println("asset-test: load requested at frame {} (handle {})", framesRendered_, assetTestHandle_.index);
    } else if (framesRendered_ == settings_.assetTest && assetTestLoaded_) {
        const bool ok = scene_.unloadAsset(assetTestHandle_);
        std::println("asset-test: unload at frame {} -> {}", framesRendered_, ok ? "ok" : "failed");
        assetTestLoaded_ = false;
    }
}

void App::applyScheduledChanges() {
    for (const uint32_t frame : settings_.reloadAt) {
        if (frame != framesRendered_ || reloadsDone_.contains(frame)) {
            continue;
        }
        reloadsDone_.insert(frame);
        std::println("reload: scene at frame {}", framesRendered_);
        view_.resetHistory();
        if (!loadScene()) {
            std::println(stderr, "reload: scene load failed at frame {}", framesRendered_);
        }
    }
    if (settings_.resizeAt && *settings_.resizeAt == framesRendered_ && !resized_) {
        resized_ = true;
        const VkExtent2D current = device_.swapchain().extent();
        const VkExtent2D next{.width=std::max(64U, current.width / 2U), .height=std::max(64U, current.height / 2U)};
        std::println("resize: frame {} {}x{} -> {}x{}", framesRendered_, current.width, current.height, next.width,
                     next.height);
        device_.requestResize(next);
        onResize();
        std::println("resize: swapchain {}x{}, hiz {} mips", device_.swapchain().extent().width,
                     device_.swapchain().extent().height, view_.hiz().mipCount());
    }
    for (const ToggleSpec& toggle : settings_.toggles) {
        const auto key = std::make_pair(static_cast<uint64_t>(framesRendered_), toggle.name);
        if (toggle.frame == framesRendered_ && !togglesDone_.contains(key)) {
            togglesDone_.insert(key);
            applyToggle(toggle.name);
        }
    }
    if (settings_.toggleEvery != 0 && framesRendered_ != 0 && framesRendered_ % settings_.toggleEvery == 0) {
        const auto key = std::make_pair(framesRendered_, settings_.toggleName);
        if (!togglesDone_.contains(key)) {
            togglesDone_.insert(key);
            applyToggle(settings_.toggleName);
        }
    }
}

auto App::loadScene() -> bool {
    const SceneLoadSettings loadSettings{
        .scene = settings_.scene,
        .sceneAdds = settings_.sceneAdds,
        .sponzaAddons = settings_.sponzaAddons,
        .maxTextureSize = settings_.maxTextureSize,
        .useAssetCache = settings_.useAssetCache,
        .rebuildAssetCache = settings_.rebuildAssetCache,
        .assetCacheDir = settings_.assetCacheDir,
        .noShadows = settings_.noShadows,
        .buildRt = view_.debugView().view == DEBUG_VIEW_TRACE_PRIMARY,
        .debugLights = settings_.debugLights,
        .transparencyMode = device_.context().features.meshShader ? settings_.transparencyMode
                                                                  : TransparencyMode::LegacyCutout,
    };
    if (!device_.context().features.meshShader && settings_.transparencyMode == TransparencyMode::Forward) {
        std::println(stderr, "transparency: forward glass needs mesh shaders; using the legacy cutout path");
    }
    const SceneRuntime::LoadResult result = scene_.load(loadSettings);
    if (result == SceneRuntime::LoadResult::Failed) {
        return false;
    }
    applySceneSettings(settings_, scene_);
    if (result == SceneRuntime::LoadResult::Ok && settings_.sceneBounds) {
        view_.setPath(*settings_.sceneBounds, settings_);
        view_.applyPoseOverrides(settings_);
    } else {
        view_.resetPath();
    }
    renderer_.configureScene(scene_, settings_, device_.swapchain().extent());
    return true;
}

auto App::run() -> int {
    if (!settings_.flickerDir.empty()) {
        return runFlicker();
    }
    if (!loadScene()) {
        return 1;
    }
    const uint32_t maxFrames = settings_.frames > 0 ? settings_.frames : (settings_.headless ? 1U : 0U);
    uint64_t rendered = 0;
    const auto startTime = std::chrono::steady_clock::now();
    auto last = startTime;

    while (true) {
        if (device_.window() != nullptr) {
            if (device_.shouldClose()) {
                break;
            }
            device_.pollEvents();
            pollDebugViewKeys();
        }
        if (maxFrames != 0 && rendered >= maxFrames) {
            break;
        }

        const auto now = std::chrono::steady_clock::now();
        const float wallDt = std::chrono::duration<float>(now - last).count();
        last = now;
        const float dt = settings_.deterministic ? 1.0F / 60.0F : wallDt;
        view_.setFrameDt(settings_.deterministic
                             ? 1.0F / 60.0F
                             : (device_.window() ? std::clamp(wallDt, 1.0F / 240.0F, 0.1F) : 1.0F / 60.0F));
        if (!settings_.deterministic && device_.window() && renderer_.overlayVisible()) {
            smoothedFrameMs_ =
                smoothMs(haveFrameMs_ ? std::optional{smoothedFrameMs_} : std::nullopt, wallDt * 1000.0F, wallDt);
            haveFrameMs_ = true;
        }

        float time = static_cast<float>(rendered) / 60.0F;
        if (device_.window() != nullptr) {
            if (!settings_.deterministic) {
                time = std::chrono::duration<float>(now - startTime).count();
            }
            if (device_.framebufferResized() || device_.swapchainOutOfDate()) {
                onResize();
                continue;
            }
        }
        view_.updateCamera(dt, time, settings_, device_.window(), mouseCaptured_);
        applyScheduledChanges();
        if (scene_.runtimeEpoch() != runtimeEpoch_) {
            runtimeEpoch_ = scene_.runtimeEpoch();
            mutationInstances_.clear();
            mutationLights_.clear();
        }
        if (settings_.mutateTest != 0 && framesRendered_ < settings_.mutateTest) {
            applyMutationTestStep();
        }
        applyAssetTestStep();

        if (renderFrame()) {
            ++rendered;
            if (settings_.screenshotEvery != 0 && !settings_.screenshot.empty() &&
                (rendered % settings_.screenshotEvery) == 0) {
                const std::filesystem::path path(settings_.screenshot);
                const std::string stem = path.stem().string();
                const std::string ext = path.extension().empty() ? ".png" : path.extension().string();
                const std::filesystem::path seq =
                    path.parent_path() / std::format("{}_{:04}{}", stem, rendered, ext);
                if (!saveScreenshot(view_.ldr(), seq)) {
                    return 1;
                }
            }
        } else if (device_.window() == nullptr) {
            std::println(stderr, "headless swapchain went out of date");
            return 1;
        }
    }

    device_.waitIdle();
    if (settings_.mutateTest != 0) {
        const scene::runtime::CommandStats& stats = scene_.commandStats();
        std::println("mutation-test: frames={} compiles={} applied={} stale={} over={}", framesRendered_,
                     renderer_.compileCount(), stats.applied, stats.droppedStale, stats.droppedOverLimit);
        if (const RtScene* rt = scene_.rt(); rt != nullptr) {
            const RtScene::Stats& rs = rt->stats();
            std::println("mutation-test: tlas builds={} updates={} growths={} live={}", rs.tlasBuilds,
                         rs.tlasUpdates, rs.tlasGrowths, rs.tlasInstances);
        }
    }
    if (settings_.gpuTiming) {
        renderer_.printGpuTimers();
        renderer_.printExposure(framesRendered_);
    }
    if (settings_.giDump && renderer_.pgi()) {
        renderer_.pgi()->dumpStats(device_.upload(), view_.camera().position, 2.5F, settings_.giDumpRays,
                                   scene_.resources());
    }
    if (!settings_.screenshot.empty()) {
        if (!saveScreenshot(view_.ldr(), settings_.screenshot)) {
            return 1;
        }
    }
    return 0;
}

auto App::renderFrame() -> bool {
    const Frame frame = device_.frames().current();
    const VkDevice vkDevice = device_.context().device.get();

    chk(vkWaitForFences(vkDevice, 1, &frame.fence, VK_TRUE, UINT64_MAX));
    device_.bindless().advanceFrame(framesRendered_);
    renderer_.collectGpuTimers(device_.frames().index(), framesRendered_);

    const Swapchain::Acquired acquired = device_.swapchain().acquire(frame.imageAvailable);
    if (acquired.result == VK_ERROR_OUT_OF_DATE_KHR) {
        device_.markSwapchainOutOfDate();
        return false;
    }
    if (acquired.result == VK_SUBOPTIMAL_KHR) {
        device_.markSwapchainOutOfDate();
    }

    chk(vkResetFences(vkDevice, 1, &frame.fence));
    chk(vkResetCommandBuffer(frame.cmd, 0));
    const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    chk(vkBeginCommandBuffer(frame.cmd, &begin));

    const FrameContext frameContext{
        .slot = device_.frames().index(),
        .frameIndex = framesRendered_,
        .dt = view_.frameDt(),
        .cmd = frame.cmd,
        .target = swapchainTarget(device_.swapchain().images()[acquired.index], device_.swapchain().format(),
                                  device_.swapchain().extent()),
        .smoothedFrameMs = smoothedFrameMs_,
    };
    renderer_.renderView(view_, frameContext);

    chk(vkEndCommandBuffer(frame.cmd));

    const VkSemaphoreSubmitInfo wait{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                     .semaphore = frame.imageAvailable,
                                     .stageMask = kAcquireWaitStage};
    const VkSemaphoreSubmitInfo signal{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                       .semaphore = device_.swapchain().renderFinished(acquired.index),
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
    chk(vkQueueSubmit2(device_.context().queue, 1, &submit, frame.fence));

    const VkResult presented = device_.swapchain().present(device_.context().queue, acquired.index);
    if (presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR) {
        device_.markSwapchainOutOfDate();
    }

    device_.frames().advance();
    ++framesRendered_;
    return true;
}

auto App::readLdr(const ScreenImage& ldr, std::vector<uint8_t>& rgba) -> bool {
    if (view_.ldrState().layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        std::println(stderr, "readback: no frame has been rendered into the LDR target yet");
        return false;
    }
    const VkImage image = ldr.handle();
    const VkImageLayout layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkExtent2D extent = ldr.extent();
    const Context& ctx = device_.context();
    chk(vkDeviceWaitIdle(ctx.device.get()));
    const VkDeviceSize size = static_cast<VkDeviceSize>(extent.width) * extent.height * 4;
    if (!ldrReadback_ || ldrReadback_->size != size) {
        ldrReadback_ = createBuffer(ctx, size, 0, MemKind::Readback);
    }
    const Buffer& readback = *ldrReadback_;

    device_.upload().immediateSubmit([&](VkCommandBuffer cmd) {
        const VkBufferImageCopy copy{
            .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                 .mipLevel = 0,
                                 .baseArrayLayer = 0,
                                 .layerCount = 1},
            .imageExtent = {.width = extent.width, .height = extent.height, .depth = 1},
        };
        vkCmdCopyImageToBuffer(cmd, image, layout, readback.handle(), 1, &copy);
        const VkBufferMemoryBarrier2 toHost{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
            .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = readback.handle(),
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                   .bufferMemoryBarrierCount = 1,
                                   .pBufferMemoryBarriers = &toHost};
        vkCmdPipelineBarrier2(cmd, &dep);
    });
    invalidateBuffer(ctx, readback);
    rgba.resize(static_cast<size_t>(size));
    std::memcpy(rgba.data(), readback.mapped, rgba.size());
    return true;
}

auto App::saveScreenshot(const ScreenImage& ldr, const std::filesystem::path& path) -> bool {
    std::vector<uint8_t> rgba;
    if (!readLdr(ldr, rgba)) {
        return false;
    }
    const VkExtent2D extent = ldr.extent();
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            std::println(stderr, "screenshot: cannot create {}: {}", path.parent_path().string(), ec.message());
            return false;
        }
    }
    const int ok = stbi_write_png(path.string().c_str(), static_cast<int>(extent.width),
                                  static_cast<int>(extent.height), 4, rgba.data(), static_cast<int>(extent.width * 4));
    if (ok == 0) {
        std::println(stderr, "screenshot: failed to write {}", path.string());
        return false;
    }
    std::println("screenshot: wrote {} ({}x{})", path.string(), extent.width, extent.height);
    return true;
}
