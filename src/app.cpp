#include "app.hpp"

#include "gfx/api/presenter.hpp"
#ifdef BLUTMOND_BACKEND_VULKAN
#include "gfx/backend/vulkan/context_vulkan.hpp"
#endif

#include <chrono>
#include <cmath>

#include "render/globals.hpp"
#include "render/overlay_math.hpp"
#include "render/shadow_math.hpp"

#include <GLFW/glfw3.h>
#include <algorithm>
#include <format>
#include <glm/gtc/matrix_transform.hpp>
#include <print>
#include <string>
#include <vector>

#ifdef BLUTMOND_BACKEND_VULKAN
using vkw::chk;
#endif

namespace {

constexpr gfx::Extent2D kPanelInitial{640, 360};
constexpr gfx::Extent2D kPanelResized{800, 450};
constexpr uint64_t kPanelResizeFrame = 31;

auto panelEnv(Device& device, blutmond::ViewResources& resources) -> blutmond::RendererEnv {
    blutmond::RendererEnv env = blutmond::envFor(device);
    env.registerScreen = &blutmond::ViewResources::addScreen;
    env.user = &resources;
    return env;
}

auto adoptHost(const RenderSettings& settings) -> std::optional<HostDevice> {
#ifdef BLUTMOND_BACKEND_VULKAN
    if (!settings.adoptOwnDevice) {
        return std::nullopt;
    }
    return createHostDevice(settings.validationStrict, settings.noRt);
#else
    (void)settings;
    return std::nullopt;
#endif
}

auto adoptContextConfig(const RenderSettings& settings, const HostDevice& host) -> ContextConfig {
#ifdef BLUTMOND_BACKEND_VULKAN
    return ContextConfig{
        .validationStrict = settings.validationStrict,
        .headless = true,
        .needSwapchain = false,
        .adopted = gfx::makeAdopted(host.instance.get(), host.phys, host.device.get(), host.queue, host.queueFamily),
        .disableRayTracing = settings.noRt,
    };
#else
    (void)settings;
    (void)host;
    return ContextConfig{};
#endif
}

}  // namespace

App::App(RenderSettings settings)
    : settings_(std::move(settings)),
      host_(adoptHost(settings_)),
      adopt_(host_ ? std::optional<ContextConfig>{adoptContextConfig(settings_, *host_)} : std::nullopt),
      device_(settings_, adopt_),
      scene_(device_.context(), device_.bindless(), device_.upload()),
      view_(device_.context(), device_.bindless(), device_.upload(), settings_,
            fsrRenderExtent(settings_.panelTest ? kPanelInitial : device_.extent(), settings_.upscalerMode,
                            settings_.fsrQuality),
            settings_.panelTest ? kPanelInitial : device_.extent()),
      viewResources_(settings_.panelTest ? std::optional<blutmond::ViewResources>{std::in_place, view_} : std::nullopt),
      renderer_(settings_.panelTest ? panelEnv(device_, *viewResources_) : blutmond::envFor(device_), view_,
                settings_) {
    applyViewSettings(settings_, view_);
    if (!settings_.vertexShader.empty()) {
        auto r = view_.shaders().setVertexShader(settings_.vertexShader);
        if (!r) {
            std::println(stderr, "vertex shader: {}", r.error());
        }
    }
    if (!settings_.materialShader.empty()) {
        auto r = view_.shaders().setMaterialShader(settings_.materialShader);
        if (!r) {
            std::println(stderr, "material shader: {}", r.error());
        }
    }
    for (const auto& postPath : settings_.postShaders) {
        auto r = view_.shaders().addPostShader(postPath);
        if (!r) {
            std::println(stderr, "post shader '{}': {}", postPath, r.error());
        }
    }
    if (settings_.panelTest) {
        renderer_.registerScreenResources(view_);
        const gfx::Extent2D extent = view_.extent();
        panelTarget_ = createImage(device_.context(),
                                   ImageDesc{.format = kLdrFormat,
                                             .extent = {.width = extent.width, .height = extent.height, .depth = 1},
                                             .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst |
                                                      gfx::ImageUsage::TransferSrc});
        std::println("panel-test: device {}x{}, view {}x{}, target {}x{} (1:1, no scaling)", device_.extent().width,
                     device_.extent().height, extent.width, extent.height, panelTarget_.desc.extent.width,
                     panelTarget_.desc.extent.height);
        if (extent.width != kPanelInitial.width || extent.height != kPanelInitial.height) {
            std::println(stderr, "panel-test: expected a {}x{} view, got {}x{}", kPanelInitial.width,
                         kPanelInitial.height, extent.width, extent.height);
            panelTestFailed_ = true;
        }
    } else {
        blutmond::registerView(device_, renderer_, view_);
        if (settings_.upscalerMode != UpscalerMode::Off && !view_.fsr().available()) {
            const gfx::Extent2D disp = device_.extent();
            if (view_.extent().width != disp.width || view_.extent().height != disp.height) {
                view_.afterResize();
            }
        }
        if (!device_.hasSwapchain()) {
            const gfx::Extent2D extent = device_.extent();
            adoptedTarget_ = createImage(
                device_.context(), ImageDesc{.format = kLdrFormat,
                                             .extent = {.width = extent.width, .height = extent.height, .depth = 1},
                                             .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst |
                                                      gfx::ImageUsage::TransferSrc});
        }
    }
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
        const auto handle =
            scene_.spawn(mesh, std::nullopt, glm::translate(glm::mat4{1.0F}, glm::vec3{2.0F, 0.0F, 2.0F}));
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
        assetTestHandle_ =
            scene_.loadAsset(kDefaultScenePath, glm::translate(glm::mat4{1.0F}, glm::vec3{6.0F, 0.0F, 3.0F}));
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
    if (settings_.panelTest && !panelResized_ && framesRendered_ == kPanelResizeFrame) {
        panelResized_ = true;
        resizePanel(kPanelResized);
    }
    if (!settings_.panelTest && settings_.resizeAt && *settings_.resizeAt == framesRendered_ && !resized_) {
        resized_ = true;
        const gfx::Extent2D current = device_.extent();
        const gfx::Extent2D next{.width = std::max(64U, current.width / 2U), .height = std::max(64U, current.height / 2U)};
        std::println("resize: frame {} {}x{} -> {}x{}", framesRendered_, current.width, current.height, next.width,
                     next.height);
        device_.requestResize(next);
        onResize();
        std::println("resize: swapchain {}x{}, hiz {} mips", device_.extent().width, device_.extent().height,
                     view_.hiz().mipCount());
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
        .compressTextures = settings_.bc,
        .allowTextureEncode = settings_.bcEncode,
        .textureCacheDir = settings_.textureCacheDir,
        .useAssetCache = settings_.useAssetCache,
        .rebuildAssetCache = settings_.rebuildAssetCache,
        .assetCacheDir = settings_.assetCacheDir,
        .animate = !settings_.noAnim,
        .animateClip = settings_.animClip,
        .animateClip2 = settings_.animClip2,
        .animateBlend = settings_.animBlend,
        .animateSpeed = settings_.animSpeed,
        .animateMode = settings_.animMode == "once" ? AnimMode::Once
                                                     : settings_.animMode == "pingpong" ? AnimMode::PingPong
                                                                                        : AnimMode::Loop,
        .animateRootMotion = settings_.animRootMotion,
        .noShadows = settings_.noShadows,
        .noRt = !settings_.vertexShader.empty(),
        .forceAlphaMasked = view_.shaders().hasMaterialAlpha(),
        .buildRt = view_.debugView().view == DEBUG_VIEW_TRACE_PRIMARY,
        .debugLights = settings_.debugLights,
        .transparencyMode =
            device_.context().features.meshShader ? settings_.transparencyMode : TransparencyMode::LegacyCutout,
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
    renderer_.configureScene(scene_, settings_, view_.extent());
    view_.shaders().bindScenePasses(scene_, view_);
    if (const ShaderEffect* material = view_.shaders().materialEffect(); material != nullptr) {
        scene_.setAllMaterialShaderInstance(material->instanceId());
    }
    return true;
}

auto App::run() -> int {
    if (!settings_.flickerDir.empty()) {
        return runFlicker();
    }
    if (!loadScene()) {
        return 1;
    }
    const uint32_t maxFrames =
        settings_.frames > 0 ? settings_.frames : (device_.window() == nullptr ? (settings_.panelTest ? 60U : 1U) : 0U);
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
                const std::filesystem::path seq = path.parent_path() / std::format("{}_{:04}{}", stem, rendered, ext);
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
            std::println("mutation-test: tlas builds={} updates={} growths={} live={}", rs.tlasBuilds, rs.tlasUpdates,
                         rs.tlasGrowths, rs.tlasInstances);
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
    if (settings_.panelTest) {
        const gfx::Extent2D extent = view_.extent();
        const bool resized = extent.width == kPanelResized.width && extent.height == kPanelResized.height;
        const bool settled = panelCompilesSettled_ != 0 && renderer_.compileCount() == panelCompilesSettled_;
        if (!settled) {
            std::println(stderr, "panel-test: the cache compiled after the new extent settled ({} -> {})",
                         panelCompilesSettled_, renderer_.compileCount());
            panelTestFailed_ = true;
        }
        std::println("panel-test: final view {}x{}, target {}x{} at {}x{}: {}", extent.width, extent.height,
                     panelTarget_.desc.extent.width, panelTarget_.desc.extent.height, kPanelResized.width,
                     kPanelResized.height, (resized && !panelTestFailed_) ? "PASS" : "FAIL");
        if (!resized || panelTestFailed_) {
            return 1;
        }
    }
    return 0;
}

auto App::renderFrame() -> bool {
    if (settings_.panelTest) {
        const gfx::Extent2D viewExtent = view_.extent();
        if (panelTarget_.desc.extent.width != viewExtent.width ||
            panelTarget_.desc.extent.height != viewExtent.height) {
            std::println(stderr, "panel-test: target {}x{} does not match view {}x{} (the blit would scale)",
                         panelTarget_.desc.extent.width, panelTarget_.desc.extent.height, viewExtent.width,
                         viewExtent.height);
            panelTestFailed_ = true;
        }
        const bool rendered =
            renderOffscreenFrame(blutmond::imageTarget(panelTarget_, kLdrFormat, viewExtent));
        if (panelCompileCheckPending_) {
            panelCompileCheckPending_ = false;
            const uint32_t compiles = renderer_.compileCount();
            const bool once = compiles == panelCompilesBefore_ + 1;
            std::println("panel-test: {} compile on the resize frame ({} -> {})",
                         once ? "exactly one" : "NOT exactly one", panelCompilesBefore_, compiles);
            panelTestFailed_ = panelTestFailed_ || !once;
        }
        if (framesRendered_ == kPanelResizeFrame + 4) {
            panelCompilesSettled_ = renderer_.compileCount();
            std::println("panel-test: new extent settled after {} compile(s); no further recompiles",
                         panelCompilesSettled_ - panelCompilesBefore_);
        }
        return rendered;
    }
    if (!device_.hasSwapchain()) {
        return renderAdoptedFrame();
    }
    const blutmond::FrameStatus status =
        blutmond::renderSwapchainFrame(device_, renderer_, view_, framesRendered_, view_.frameDt(), smoothedFrameMs_);
    if (status != blutmond::FrameStatus::Rendered) {
        return false;
    }
    ++framesRendered_;
    return true;
}

auto App::renderOffscreenFrame(const RenderTarget& target) -> bool {
    const ::Frame frame = device_.frames().current();

    gfx::waitFence(frame.fence);
    device_.bindless().advanceFrame(framesRendered_);
    renderer_.collectGpuTimers(device_.frames().index(), framesRendered_);

    gfx::resetFence(frame.fence);
    frame.encoder->reset();
    frame.encoder->begin();

    const FrameContext frameContext{
        .slot = device_.frames().index(),
        .frameIndex = framesRendered_,
        .dt = view_.frameDt(),
        .encoder = frame.encoder,
        .target = target,
        .smoothedFrameMs = smoothedFrameMs_,
    };
    renderer_.renderView(view_, frameContext);

    frame.encoder->end();
    gfx::submitFrame(device_.context(), nullptr, frame, 0);

    device_.frames().advance();
    ++framesRendered_;
    return true;
}

auto App::renderAdoptedFrame() -> bool {
    const gfx::Extent2D extent = device_.extent();
    return renderOffscreenFrame(blutmond::imageTarget(adoptedTarget_, adoptedTarget_.desc.format, extent));
}

void App::resizePanel(const gfx::Extent2D extent) {
    const gfx::Extent2D before = view_.extent();
    device_.waitIdle();
    panelTarget_ =
        createImage(device_.context(), ImageDesc{.format = kLdrFormat,
                                                 .extent = {.width = extent.width, .height = extent.height, .depth = 1},
                                                 .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst |
                                                          gfx::ImageUsage::TransferSrc});
    panelCompilesBefore_ = renderer_.compileCount();
    device_.bindless().flushRetired();  // device is idle (waited above)
    viewResources_->resize(extent);
    scene_.afterResize();
    const gfx::Extent2D after = view_.extent();
    std::println("panel-test: resize at frame {}: view {}x{} -> {}x{}, target {}x{}", framesRendered_, before.width,
                 before.height, after.width, after.height, panelTarget_.desc.extent.width,
                 panelTarget_.desc.extent.height);
    if (after.width != extent.width || after.height != extent.height ||
        panelTarget_.desc.extent.width != extent.width || panelTarget_.desc.extent.height != extent.height) {
        std::println(stderr, "panel-test: resize did not reach {}x{}", extent.width, extent.height);
        panelTestFailed_ = true;
    }
    panelCompileCheckPending_ = true;
}

auto App::readLdr(const ScreenImage& ldr, std::vector<uint8_t>& rgba) -> bool {
    if (!ldrReadback_) {
        ldrReadback_.emplace(device_.context());
    }
    return ldrReadback_->read(device_.upload(), ldr.image(), view_.ldrState().layout, ldr.extent(),
                              ldr.image().desc.format, rgba);
}

auto App::saveScreenshot(const ScreenImage& ldr, const std::filesystem::path& path) -> bool {
    std::vector<uint8_t> rgba;
    if (!readLdr(ldr, rgba)) {
        return false;
    }
    if (!blutmond::writePng(path, ldr.extent(), rgba)) {
        return false;
    }
    const gfx::Extent2D extent = ldr.extent();
    std::println("screenshot: wrote {} ({}x{})", path.string(), extent.width, extent.height);
    return true;
}
