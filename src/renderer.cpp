#include "renderer.hpp"

#include <cassert>
#include <cmath>
#include <cstring>

#include "frame/cache.hpp"
#include "frame/introspection.hpp"
#include "frame/registry.hpp"
#include "frame/settings_kinds.hpp"
#include "frame/view_keys.hpp"
#include "gfx/context.hpp"
#include "render/shader_system.hpp"
#include "render/overlay_math.hpp"
#include "scene/scene_runtime.hpp"
#include "settings.hpp"
#include "ui/theme.hpp"
#include "view.hpp"

#include <GLFW/glfw3.h>
#include <algorithm>
#include <array>
#include <format>
#include <fstream>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#ifdef BLUTMOND_BACKEND_VULKAN
#include <imgui_impl_vulkan.h>
#include "gfx/backend/vulkan/command_encoder_vulkan.hpp"
#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/mapping.hpp"
#include "vkwrapper.hpp"
#include <volk.h>
#endif
#include <print>
#include <string>

#ifdef BLUTMOND_BACKEND_VULKAN
using vkw::chk;
#endif

namespace {

#ifdef BLUTMOND_BACKEND_VULKAN
void imguiCheckVkResult(VkResult err) {
    if (err == VK_SUCCESS) {
        return;
    }
    std::println(stderr, "imgui: Vulkan error {}", static_cast<int>(err));
    std::exit(1);
}
#endif

void recordOverlayDraw(gfx::CommandEncoder& cmd) {
#ifdef BLUTMOND_BACKEND_VULKAN
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(),
                                 static_cast<gfx::backend::vulkan::VulkanCommandEncoder&>(cmd).cmd());
#else
    (void)cmd;
#endif
}

}  // namespace

Renderer::Renderer(const RendererEnv& env, View& view, const RenderSettings& settings)
    : ctx_(env.context),
      upload_(env.upload),
      window_(env.window),
      swapchainImages_(env.swapchainImages),
      registerScreen_(env.registerScreen),
      screenUser_(env.user),
      view_(&view),
      settings_(&settings),
      rgExecutor_(*env.context, *env.bindless) {
    // Opt-in (--rg-alias): must be set before the first execute().
    rgExecutor_.setAliasingEnabled(settings.rgAlias);
    if (settings.sunElevationDeg) {
        view_->sun().elevation = glm::radians(*settings.sunElevationDeg);
        view_->sun().color = sunColorForElevation(view_->sun().elevation);
    }
    if (settings.sunAzimuthDeg) {
        view_->sun().azimuth = glm::radians(*settings.sunAzimuthDeg);
    }
    view_->sun().exposure = std::exp2(settings.exposureCompEv);
    view_->sun().sunTanRadius = sunTanRadius(settings.sunAngleDeg);
    view_->sun().shadowFilterIterations = settings.shadowFilter;
    view_->sun().shadowFlags = (settings.noShadowTemporal ? SHADOW_FLAG_NO_TEMPORAL : 0U) |
                               (settings.noShadowSkip ? SHADOW_FLAG_NO_SKIP : 0U) |
                               (settings.shadowDebug << SHADOW_FLAG_DEBUG_SHIFT);
    view_->sun().shadingFlags =
        (view_->debugView().view == DEBUG_VIEW_TRACE_PRIMARY ? SHADE_FLAG_TRACE_PRIMARY : 0U) |
        (settings.sunOnly ? SHADE_FLAG_SUN_ONLY : 0U) | (settings.noAmbient ? SHADE_FLAG_NO_AMBIENT : 0U) |
        (settings.giOnly ? SHADE_FLAG_GI_ONLY : 0U) | (settings.giDebug << SHADE_FLAG_GI_DEBUG_SHIFT);
    view_->sun().shadingFlags |= settings.aoOnly ? SHADE_FLAG_AO_ONLY : 0U;
    view_->sun().shadingFlags |= settings.flatAlbedo ? SHADE_FLAG_FLAT_ALBEDO : 0U;
    view_->sun().shadingFlags |= settings.transparentShadows ? SHADE_FLAG_TRANSPARENT_SHADOWS : 0U;
    if (settings.gpuTiming || window_ != nullptr) {
        createGpuTimers();
    }
    if (window_ != nullptr) {
        initOverlay();
    }
}

auto Renderer::sun() -> SunSettings& {
    return view_->sun();
}

Renderer::~Renderer() {
    if (ctx_ == nullptr || !*ctx_) {
        return;
    }
    gfx::waitIdle(*ctx_);
    gfx::destroyTimestampPool(timestampPool_);
    if (imguiInited_) {
#ifdef BLUTMOND_BACKEND_VULKAN
        ImGui_ImplVulkan_Shutdown();
#endif
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        imguiInited_ = false;
    }
}

void Renderer::registerScreenResources(View& view) {
    if (registerScreen_ == nullptr) {
        return;
    }
    const auto registerResource = [&](ScreenResources* r) { registerScreen_(screenUser_, r); };
    registerResource(&view.visbuffer());
    registerResource(&view.hiz());
    registerResource(&view.gbuffer());
    registerResource(&view.shading());
    registerResource(&view.taa());
    registerResource(&view.bloom());
    registerResource(&view.tonemap());  // after the view's ldr (registered by the host first)
    if (view.gtao() != nullptr) {
        registerResource(view.gtao());
    }
    if (view.reflection() != nullptr) {
        registerResource(view.reflection());
    }
}

auto Renderer::hizMipCount() const -> uint32_t {
    return view_->hiz().mipCount();
}

void Renderer::setFrameBuilder(std::string_view id) {
    const frame::FrameBuilder builder = frame::findFrame(id);
    if (builder == nullptr) {
        std::println(stderr, "renderer: unknown frame builder '{}'", id);
        return;
    }
    frameBuilderId_ = std::string{id};
    for (auto& [viewId, state] : viewStates_) {
        (void)viewId;
        state.activeFrameId = frameBuilderId_;
        state.builder = builder;
        state.activeKey = {};
        state.activeGraph.reset();
        for (auto& graph : state.slotGraphs) {
            graph.reset();
        }
    }
}

auto Renderer::viewState(const View* primary) -> ViewState& {
    const View& view = primary != nullptr ? *primary : *view_;
    for (auto& [id, state] : viewStates_) {
        if (id == view.id()) {
            return state;
        }
    }
    ViewState state;
    if (!frameBuilderId_.empty()) {
        state.activeFrameId = frameBuilderId_;
    } else {
        const auto resolved = frame::resolveFrameId(settings_->frameId, settings_->scene);
        if (!resolved) {
            std::println(stderr, "{}", resolved.error());
            std::exit(1);
        }
        state.activeFrameId = *resolved;
    }
    state.builder = frame::findFrame(state.activeFrameId);
    if (state.builder == nullptr) {
        std::println(stderr, "frame builder registration failed: '{}'", state.activeFrameId);
        std::exit(1);
    }
    viewStates_.emplace_back(view.id(), std::move(state));
    return viewStates_.back().second;
}

void Renderer::resetViewState(ViewState& state) {
    state.activeGraph.reset();
    for (auto& graph : state.slotGraphs) {
        graph.reset();
    }
    state.slotBusy.fill(false);
    state.framesInFlight = 0;
    state.activeKey = {};
    state.lastExtent = {};
    state.haveLastSettings = false;
}

void Renderer::configureScene(SceneRuntime& scene, const RenderSettings& settings, const gfx::Extent2D extent) {
    scene_ = &scene;
    cache_.clear();
    // every view recompiles against the new scene; keep the states, drop their graphs.
    for (auto& [id, state] : viewStates_) {
        (void)id;
        resetViewState(state);
    }
    lastExtent_ = {};
    scene.configureFrame(settings, extent, [this](ScreenResources* r) {
        if (registerScreen_ != nullptr) {
            registerScreen_(screenUser_, r);
        }
    });
}

void Renderer::renderView(View& view, const FrameContext& frame) {
    assert(frame.target.valid() && "renderView: the frame's render target is empty");
    ViewState& vs = viewState(&view);
    assert(frame.frameIndex != vs.lastFrameIndex && "renderView: a view is rendered at most once per frame");
    assert(frame.frameIndex != lastFrameIndex_ ||
           view.id() == lastViewId_ &&
               "renderView: one view per frame (the scene's per-frame instance / probe rings are not per view)");
    vs.lastFrameIndex = frame.frameIndex;
    lastFrameIndex_ = frame.frameIndex;
    lastViewId_ = view.id();
    const RenderSettings& settings = *settings_;
    const std::string& activeFrameId = vs.activeFrameId;
    const frame::FrameBuilder frameBuilder = vs.builder;

    updateOverlay(frame.smoothedFrameMs);
    gfx::CommandEncoder& cmd = *frame.encoder;
    const RenderTarget& target = frame.target;
    const gfx::Extent2D extent = view.extent();
    const uint32_t timerBase = frame.slot * kTimestampsPerFrame;
    if (timestampPool_) {
        cmd.resetTimestamps(timestampPool_, timerBase, kTimestampsPerFrame);
        cmd.writeTimestamp(timestampPool_, timerBase);
    }

    view.setFrameTime(view.frameTime() + frame.dt);
    frame::FrameRuntime& runtime = view.runtime();
    runtime.frameIndex = frame.frameIndex;
    runtime.frameSlot = frame.slot;
    runtime.dt = frame.dt;
    view.resources().setFrameSlot(frame.slot);
    runtime.viewResources = &view.resources();
    runtime.sceneResources = scene_ != nullptr ? &scene_->resources() : nullptr;
    if (scene_ != nullptr) {
        scene_->resources().setFrameSlot(frame.slot);
        scene_->beginFrame(frame.slot, frame.frameIndex, frame.dt);
        if (scene_->takeSceneResourceChange()) {
            cache_.clear();
            for (auto& [id, state] : viewStates_) {
                (void)id;
                resetViewState(state);
            }
        }
    }
    runtime.tooling.timestampPool = timestampPool_;
    runtime.tooling.timestampBase = timerBase;
    runtime.tooling.cmd = frame.encoder;
    runtime.tooling.overlayRecord = (imguiInited_ && overlayVisible_) ? &recordOverlayDraw : nullptr;
    runtime.tooling.targetImage = target.image;
    runtime.tooling.targetFormat = target.format;
    runtime.tooling.targetExtent = target.extent;
    runtime.tooling.targetFinalLayout = target.finalLayout;
    runtime.tooling.targetFinalStage = target.finalStage;
    runtime.tooling.targetFinalAccess = target.finalAccess;
    runtime.tooling.targetPresent = target.present;
    frame::FrameBlackboard blackboard;
    blackboard.setFallbacks(&view.fallbacks());
    frame::GraphBuilder builder(rgGraph_, blackboard, runtime, extent);
    frameBuilder(builder, view, *scene_, settings);

    uint64_t historyKey = 0;
    constexpr uint64_t kDepthClearBit = 1ULL << 0U;
    constexpr uint64_t kPgiClearBit = 1ULL << 1U;
    constexpr uint64_t kOverlayBit = 1ULL << 2U;  // the overlay pass exists only while the overlay is visible
    constexpr uint64_t kLiveLightsBit = 1ULL << 3U;
    // The clear of a never written previous depth is decided from the registry's tracked layout.
    if (view_->resources().layout(frame::view_keys::kDepthParity, frame::TemporalRole::Read) ==
        gfx::ImageState::Undefined) {
        historyKey |= kDepthClearBit;
    }
    if (scene_->pgi() != nullptr && scene_->pgi()->needsClear()) {
        historyKey |= kPgiClearBit;
    }
    if (imguiInited_ && overlayVisible_) {
        historyKey |= kOverlayBit;
    }
    if (scene_ != nullptr && scene_->lights().count() > 0) {
        historyKey |= kLiveLightsBit;
    }
    const uint64_t targetKey = (static_cast<uint64_t>(target.format) << 32U) |
                               (static_cast<uint64_t>(target.finalLayout) << 1U) | (target.present ? 1U : 0U);
    uint64_t keyHash =
        frame::structuralHash(activeFrameId, scene_->caps(), settings) ^ (historyKey * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(frame.slot % kFramesInFlight) * 0xd6e8feb86659fd93ULL) ^
        (targetKey * 0xbf58476d1ce4e5b9ULL) ^
        ((static_cast<uint64_t>(target.extent.width) << 32U | target.extent.height) * 0x94d049bb133111ebULL) ^
        (static_cast<uint64_t>(view.id()) * 0x2545f4914f6cdd1dULL) ^
        (view.shaders().revision() * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(view.debugView().view) * 0x517cc1b727220a95ULL);
    const frame::FrameKey key{
        .builderId = activeFrameId, .structuralHash = keyHash, .width = extent.width, .height = extent.height};
    const bool extentChanged = extent.width != vs.lastExtent.width || extent.height != vs.lastExtent.height;
    vs.lastExtent = extent;
    lastExtent_ = extent;
    bool forceCompile = extentChanged;
    if (!vs.haveLastSettings) {
        vs.haveLastSettings = true;
    } else {
        const frame::SettingsDiff diff = frame::diffSettings(vs.lastSettings, settings);
        if (diff.size) {
            cache_.eraseSize(key);
            forceCompile = true;
        }
    }
    vs.lastSettings = settings;

    std::shared_ptr<const rg::CompiledGraph> compiled = vs.activeGraph;
    if (forceCompile) {
        compiled = nullptr;
    }
    if (key != vs.activeKey || forceCompile || compiled == nullptr) {
        if (!forceCompile) {
            compiled = cache_.get(key);
        }
        if (compiled == nullptr) {
            auto fresh = rgGraph_.compile();
            if (!fresh) {
                std::println(stderr, "render graph compile failed: {}", fresh.error());
                std::exit(1);
            }
            std::println("graph cache: compile {} at frame {} view {} (entry {})", activeFrameId, frame.frameIndex,
                         view.id(), cache_.compileCount() + 1);
            compiled = cache_.put(key, std::make_shared<const rg::CompiledGraph>(std::move(*fresh)));
        }
        vs.activeGraph = compiled;
        vs.activeKey = key;
    }
    if (settings.frameDump && !frameDumped_) {
        frameDumped_ = true;
        if (settings.frameDumpPath.empty()) {
            frame::writeFrameDescription(*compiled, key, activeFrameId, std::cout, &view_->resources(),
                                         scene_ != nullptr ? &scene_->resources() : nullptr);
        } else {
            std::ofstream out(settings.frameDumpPath);
            if (!out) {
                std::println(stderr, "frame dump: cannot write '{}'", settings.frameDumpPath);
            } else {
                frame::writeFrameDescription(*compiled, key, activeFrameId, out, &view_->resources(),
                                             scene_ != nullptr ? &scene_->resources() : nullptr);
            }
        }
    }
    {
        const rg::GraphStats& stats = compiled->stats();
        lastGraphReport_.transientSummed = stats.transientBytesSummed;
        lastGraphReport_.transientPeak = stats.transientBytesPeak;
        lastGraphReport_.aliasSaved = stats.transientBytesSaved;
        lastGraphReport_.aliasPlanTotal = compiled->aliasPlan().totalSize;
        lastGraphReport_.passesDeclared = stats.passesDeclared;
        lastGraphReport_.passesExecuted = stats.passesExecuted;
        lastGraphReport_.culled.assign(compiled->culledPasses().begin(), compiled->culledPasses().end());
    }
    if (settings.rgDump && !rgDumped_) {
        rgDumped_ = true;
        std::print("{}", compiled->dump());
    }
    if (settings.rgAlias && !rgAliasReported_) {
        rgAliasReported_ = true;
        reportAliasPlan(*compiled);
    }
    if (std::getenv("RG_DUMP") != nullptr) {
        for (size_t i = 0; i < compiled->passes().size(); ++i) {
            const rg::CompiledPass& p = compiled->passes()[i];
            std::string infl;
            for (const rg::TextureUse& u : p.textures) {
                const rg::CompiledResource* r = compiled->findTexture(u.handle);
                infl += r != nullptr ? (r->name + (u.mode == rg::UsageMode::Read ? "(r) " : "(w) ")) : "?";
            }
            for (const rg::BufferUse& u : p.buffers) {
                const rg::CompiledResource* r = compiled->findBuffer(u.handle);
                infl += r != nullptr ? (r->name + "(b) ") : "?";
            }
            std::println(stderr, "rg pass {}: {} [{}]", i, p.name, infl);
        }
    }

    const frame::FrameOutputs& outputs = builder.outputs();
    const uint32_t slot = frame.slot % kFramesInFlight;
    vs.slotGraphs[slot] = compiled;
    const rg::ExecuteResult result = rgExecutor_.execute(*vs.slotGraphs[slot], cmd, frame.slot, frame.frameIndex,
                                                         builder.imports(), &runtime, &runtime.tooling, view.id());
    if (!vs.slotBusy[slot]) {
        vs.slotBusy[slot] = true;
        ++vs.framesInFlight;
    }

    view.resources().commit(result.finalStates);
    if (scene_ != nullptr) {
        scene_->resources().commit(result.finalStates);
    }

    if (timestampPool_) {
        cmd.writeTimestamp(timestampPool_, timerBase + 3);
        timestampsPending_[frame.slot] = true;
    }
    const ResourceState* ldrFinal = rg::findFinalState(result.finalStates, outputs.ldr.id);
    if (ldrFinal == nullptr) {
        std::println(stderr, "render graph: LDR image is not in the compiled final states");
        std::exit(1);
    }
    view.ldrState() = *ldrFinal;
}

void Renderer::createGpuTimers() {
    timestampPool_ = gfx::createTimestampPool(*ctx_, kTimestampsPerFrame * kFramesInFlight);
}

void Renderer::collectGpuTimers(const uint32_t slot, const uint64_t frameIndex) {
    // App calls this after waiting the slot's fence.
    for (auto& [id, state] : viewStates_) {
        (void)id;
        if (state.slotBusy[slot % kFramesInFlight]) {
            state.slotBusy[slot % kFramesInFlight] = false;
            state.framesInFlight = state.framesInFlight > 0 ? state.framesInFlight - 1 : 0;
        }
    }
    if (!timestampsPending_[slot]) {
        return;
    }
    timestampsPending_[slot] = false;
    std::array<uint64_t, kTimestampsPerFrame> t{};
    if (!gfx::readTimestamps(timestampPool_, slot * kTimestampsPerFrame, t)) {
        return;
    }
    constexpr uint64_t kWarmupFrames = 10;
    if (frameIndex < kWarmupFrames) {
        return;
    }
    const double msPerTick = static_cast<double>(gfx::timestampPeriod(*ctx_)) * 1e-6;
    gpuFrameMs_ += static_cast<double>(t[3] - t[0]) * msPerTick;
    gpuShadeMs_ += static_cast<double>(t[2] - t[1]) * msPerTick;
    gpuPgiMs_ += static_cast<double>(t[5] - t[4]) * msPerTick;
    gpuTaaMs_ += static_cast<double>(t[7] - t[6]) * msPerTick;
    gpuReflectionMs_ += static_cast<double>(t[27] - t[26]) * msPerTick;
    gpuShadowMs_[0] += static_cast<double>(t[9] - t[8]) * msPerTick;
    gpuShadowMs_[1] += static_cast<double>(t[10] - t[9]) * msPerTick;
    gpuShadowMs_[2] += static_cast<double>(t[11] - t[10]) * msPerTick;
    gpuAoMs_[0] += static_cast<double>(t[13] - t[12]) * msPerTick;
    gpuAoMs_[1] += static_cast<double>(t[14] - t[13]) * msPerTick;
    gpuAoMs_[2] += static_cast<double>(t[15] - t[14]) * msPerTick;
    gpuBloomMs_ += static_cast<double>(t[17] - t[16]) * msPerTick;
    gpuGenGbufferMs_ += static_cast<double>(t[25] - t[24]) * msPerTick;
    gpuGbufferMs_ += (static_cast<double>(t[19] - t[18]) + static_cast<double>(t[25] - t[24])) * msPerTick;
    gpuSceneMs_[0] += static_cast<double>(t[28] - t[18]) * msPerTick;
    gpuSceneMs_[1] += static_cast<double>(t[29] - t[28]) * msPerTick;
    gpuSceneMs_[2] += static_cast<double>(t[30] - t[29]) * msPerTick;
    gpuSceneMs_[3] += static_cast<double>(t[31] - t[30]) * msPerTick;
    gpuSceneMs_[4] += static_cast<double>(t[32] - t[31]) * msPerTick;
    gpuSceneMs_[5] += static_cast<double>(t[33] - t[32]) * msPerTick;
    gpuExposureMs_ += static_cast<double>(t[21] - t[20]) * msPerTick;
    gpuTailMs_ += static_cast<double>(t[23] - t[22]) * msPerTick;
    ++gpuSamples_;
}

void Renderer::printGpuTimers() const {
    if (gpuSamples_ == 0) {
        return;
    }
    const RenderSettings& settings = *settings_;
    const double n = static_cast<double>(gpuSamples_);
    const gfx::Extent2D extent = lastExtent_;
    std::println(
        "gpu-timing: {} frames, whole frame {:.3f} ms, shade_opaque {:.3f} ms, pgi (trace + update) {:.3f} ms, taa "
        "resolve {:.3f} ms, reflection {:.3f} ms (average, {}x{})",
        gpuSamples_, gpuFrameMs_ / n, gpuShadeMs_ / n, gpuPgiMs_ / n, gpuTaaMs_ / n, gpuReflectionMs_ / n, extent.width,
        extent.height);
    std::println(
        "gpu-timing: gbuffer chain {:.3f} ms (gen_gbuffer + light cull {:.3f}, scene {:.3f} [cull + visbuffer "
        "draw + hiz]), exposure {:.3f} ms, tail (tonemap + overlay + blit + present) {:.3f} ms",
        gpuGbufferMs_ / n, gpuGenGbufferMs_ / n, (gpuGbufferMs_ - gpuGenGbufferMs_) / n, gpuExposureMs_ / n,
        gpuTailMs_ / n);
    std::println(
        "gpu-timing: scene breakdown: hiz_prev {:.3f}, cull1 {:.3f}, vis1 {:.3f}, hiz_p1 {:.3f}, cull2 {:.3f}, vis2 {:.3f}",
        gpuSceneMs_[0] / n, gpuSceneMs_[1] / n, gpuSceneMs_[2] / n, gpuSceneMs_[3] / n, gpuSceneMs_[4] / n,
        gpuSceneMs_[5] / n);
    if (scene_->csm() != nullptr) {
        std::println("gpu-timing: shadow chain (csm) {:.3f} ms ({} cascade(s), size {})",
                     (gpuShadowMs_[0] + gpuShadowMs_[1] + gpuShadowMs_[2]) / n, scene_->csm()->cascadeCount(),
                     scene_->csm()->size());
    } else if (settings.hardShadows || scene_->shadow() == nullptr) {
        std::println("gpu-timing: shadow chain off ({})",
                     settings.hardShadows ? "--hard-shadows: one ray in the shading pass" : "no shadows");
    } else if (settings.shadowTemporal) {
        std::println(
            "gpu-timing: shadow chain (temporal) {:.3f} ms (trace {:.3f}, temporal {:.3f}, a-trous {:.3f}; {} ray(s), "
            "{} filter iteration(s), scale {})",
            (gpuShadowMs_[0] + gpuShadowMs_[1] + gpuShadowMs_[2]) / n, gpuShadowMs_[0] / n, gpuShadowMs_[1] / n,
            gpuShadowMs_[2] / n, settings.effectiveShadowRays(), settings.shadowFilter, settings.shadowScale);
    } else {
        std::println("gpu-timing: shadow chain (spatial) {:.3f} ms (trace {:.3f}, blur {:.3f}; {} ray(s), scale {})",
                     (gpuShadowMs_[0] + gpuShadowMs_[1] + gpuShadowMs_[2]) / n, gpuShadowMs_[0] / n,
                     gpuShadowMs_[2] / n, settings.effectiveShadowRays(), settings.shadowScale);
    }
    if (view_->gtao()) {
        const GtaoQuality q = gtaoQuality(settings.aoQuality);
        std::println(
            "gpu-timing: gtao {:.3f} ms (prefilter {:.3f}, main {:.3f}, denoise {:.3f}; quality {} = {} slice(s) x {} "
            "step(s), {} denoise pass(es), scale {}, radius {})",
            (gpuAoMs_[0] + gpuAoMs_[1] + gpuAoMs_[2]) / n, gpuAoMs_[0] / n, gpuAoMs_[1] / n, gpuAoMs_[2] / n,
            settings.aoQuality, q.slices, q.steps, std::max(settings.aoDenoise, 1U), settings.aoScale,
            settings.aoRadius);
    } else {
        std::println("gpu-timing: gtao off (--no-ao)");
    }
    if (settings.noBloom) {
        std::println("gpu-timing: bloom off (--no-bloom)");
    } else {
        std::println("gpu-timing: bloom {:.3f} ms ({} passes: {} down + {} up over {} mips, mip 0 {}x{}, strength {})",
                     gpuBloomMs_ / n, 2U * view_->bloom().mipCount() - 1U, view_->bloom().mipCount(),
                     view_->bloom().mipCount() - 1U, view_->bloom().mipCount(), view_->bloom().mipExtent(0).width,
                     view_->bloom().mipExtent(0).height, settings.bloomStrength);
    }
    constexpr double kMb = 1.0 / (1024.0 * 1024.0);
    const double netAliasMb =
        (static_cast<double>(lastGraphReport_.transientPeak) - static_cast<double>(lastGraphReport_.aliasPlanTotal)) *
        kMb;
    std::string culledList;
    for (const std::string& name : lastGraphReport_.culled) {
        if (!culledList.empty()) {
            culledList += ", ";
        }
        culledList += name;
    }
    std::println("gpu-timing: graph cache: {} entries, {} compile(s)", cache_.size(), cache_.compileCount());
    std::println(
        "gpu-timing: render graph: transient summed {:.2f} MB, peak {:.2f} MB, saved {:.2f} MB (plan {:.2f} MB, net "
        "{:+.2f} MB); executor transient {:.2f} MB, alias {:.2f} MB in {} block(s); "
        "passes {} executed / {} declared, {} culled{}",
        static_cast<double>(lastGraphReport_.transientSummed) * kMb,
        static_cast<double>(lastGraphReport_.transientPeak) * kMb,
        static_cast<double>(lastGraphReport_.aliasSaved) * kMb,
        static_cast<double>(lastGraphReport_.aliasPlanTotal) * kMb, netAliasMb,
        static_cast<double>(rgExecutor_.transientBytes()) * kMb, static_cast<double>(rgExecutor_.aliasBytes()) * kMb,
        rgExecutor_.aliasBlocks(), lastGraphReport_.passesExecuted, lastGraphReport_.passesDeclared,
        lastGraphReport_.passesDeclared - lastGraphReport_.passesExecuted,
        culledList.empty() ? "" : " (" + culledList + ")");
}

void Renderer::reportAliasPlan(const rg::CompiledGraph& graph) {
    const rg::AliasPlan& plan = graph.aliasPlan();
    constexpr double kMb = 1.0 / (1024.0 * 1024.0);
    std::println("rg alias: {} block(s), plan {:.2f} MB, peak {:.2f} MB, saved {:.2f} MB, aliased {} / dedicated {}",
                 plan.blockCount, static_cast<double>(plan.totalSize) * kMb,
                 static_cast<double>(graph.stats().transientBytesPeak) * kMb,
                 static_cast<double>(plan.aliasBytesSaved) * kMb, plan.aliasCount, plan.dedicatedCount);
    for (const rg::AliasAssignment& a : plan.assignments) {
        const rg::CompiledResource* resource = a.kind == rg::ResourceKind::Texture
                                                   ? graph.findTexture({.id = a.resourceId, .version = a.version})
                                                   : nullptr;
        const char* name = resource != nullptr && !resource->name.empty() ? resource->name.c_str() : "<unnamed>";
        const char* kind = a.dedicated ? "dedicated" : (a.aliased ? "aliased" : "free");
        std::println("rg alias:   group={} offset={} size={} align={} {} {}", a.group, a.offset, a.size, a.alignment,
                     kind, name);
    }
}

auto Renderer::readExposureState(const uint64_t frameIndex) -> AutoExposureState {
    AutoExposureState state{};
    if (frameIndex == 0) {
        return state;
    }
    const Context& ctx = *ctx_;
    const Buffer readback = createBuffer(ctx, sizeof(AutoExposureState), gfx::BufferUsage::None, MemKind::Readback);
    const gfx::Buffer* source =
        view_->resources().temporalBuffer(frame::view_keys::kExposureState, frame::TemporalRole::Read);
    gfx::waitIdle(ctx);
    upload_->immediateSubmit([&](gfx::CommandEncoder& cmd) {
        cmd.copyBuffer(readback, *source, std::array{gfx::BufferCopy{.size = sizeof(AutoExposureState)}});
        cmd.pipelineBarriers({}, {},
                             std::array{gfx::MemoryBarrier{.srcStage = gfx::Stage::Transfer,
                                                 .srcAccess = gfx::Access::TransferWrite,
                                                 .dstStage = gfx::Stage::Host,
                                                 .dstAccess = gfx::Access::HostRead}});
    });
    invalidateBuffer(ctx, readback);
    std::memcpy(&state, readback.mapped, sizeof(state));
    return state;
}

void Renderer::printExposure(const uint64_t frameIndex) {
    if (frameIndex == 0) {
        return;
    }
    const AutoExposureState state = readExposureState(frameIndex);
    std::println(
        "auto exposure: metered luminance {:.4f}, exposure {:.3f} (x {:.3f} compensation {:+.2f} EV, sky backdrop "
        "scale {:.3f})",
        state.avg_luminance, state.exposure, std::exp2(settings_->exposureCompEv), settings_->exposureCompEv,
        skyBackdropScale(state.exposure * std::exp2(settings_->exposureCompEv)));
}

void Renderer::initOverlay() {
    const Context& ctx = *ctx_;
    ImGui::CreateContext();
    imguiInited_ = true;
    ImGui::GetIO().IniFilename = nullptr;
    {
        float scaleX = 1.0F;
        float scaleY = 1.0F;
        glfwGetWindowContentScale(window_, &scaleX, &scaleY);
        ui::Theme theme;
        theme.scale = std::max(scaleX, 1.0F);
        ui::applyTheme(theme);
    }
#ifdef BLUTMOND_BACKEND_VULKAN
    const auto loader = [](const char* name, void* user) {
        return vkGetInstanceProcAddr(static_cast<VkInstance>(user), name);
    };
    if (ImGui_ImplVulkan_LoadFunctions(VK_API_VERSION_1_3, loader, gfx::vulkanImpl(ctx).instance.get()) == false) {
        std::println(stderr, "imgui: could not load the Vulkan functions");
        std::exit(1);
    }
    if (ImGui_ImplGlfw_InitForVulkan(window_, true) == false) {
        std::println(stderr, "imgui: GLFW backend initialization failed");
        std::exit(1);
    }
    const VkFormat vkLdrFormat = gfx::backend::vulkan::toVkFormat(kLdrFormat);
    const VkPipelineRenderingCreateInfoKHR rendering{.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR,
                                                     .colorAttachmentCount = 1,
                                                     .pColorAttachmentFormats = &vkLdrFormat};
    ImGui_ImplVulkan_InitInfo init{};
    init.ApiVersion = VK_API_VERSION_1_3;
    init.Instance = gfx::vulkanImpl(ctx).instance.get();
    init.PhysicalDevice = gfx::vulkanImpl(ctx).phys;
    init.Device = gfx::vulkanImpl(ctx).device.get();
    init.QueueFamily = gfx::vulkanImpl(ctx).queueFamily;
    init.Queue = gfx::vulkanImpl(ctx).queue;
    init.DescriptorPoolSize = 16;
    init.MinImageCount = static_cast<uint32_t>(std::max<size_t>(2U, swapchainImages_));
    init.ImageCount = init.MinImageCount;
    init.UseDynamicRendering = true;
    init.PipelineInfoMain.PipelineRenderingCreateInfo = rendering;
    init.CheckVkResultFn = imguiCheckVkResult;
    if (ImGui_ImplVulkan_Init(&init) == false) {
        std::println(stderr, "imgui: Vulkan backend initialization failed");
        std::exit(1);
    }
#else
    imguiInited_ = false;
#endif
}

void Renderer::updateOverlay(const float smoothedFrameMs) {
    smoothedFrameMs_ = smoothedFrameMs;
    if (imguiInited_ == false || overlayVisible_ == false) {
        return;
    }
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                   ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove;
    ImGui::SetNextWindowPos({8.0F, 8.0F}, ImGuiCond_Always, {0.0F, 0.0F});
    if (ImGui::Begin("blutmond", nullptr, flags)) {
        const RenderSettings& settings = *settings_;
        ImGui::TextColored(ImColor(ui::accent()), "blutmond");
        ImGui::SameLine();
        const ViewState& primary = viewState();
        ImGui::TextDisabled("%s", primary.activeFrameId.c_str());
        ImGui::SeparatorText("timing");

        ImFont* mono = ui::monoFont();
        if (mono != nullptr) {
            ImGui::PushFont(mono, 0.0F);
        }
        std::string text = std::format("{:.0f} fps | {:.2f} ms", fpsFromMs(smoothedFrameMs_), smoothedFrameMs_);
        if (timestampPool_ && gpuSamples_ > 0) {
            const double n = static_cast<double>(gpuSamples_);
            text += std::format("\ngpu {:.2f} ms | gbuffer {:.2f} ms | shade {:.2f} ms | refl {:.2f} ms",
                                gpuFrameMs_ / n, gpuGbufferMs_ / n, gpuShadeMs_ / n, gpuReflectionMs_ / n);
            if (scene_->pgi() != nullptr) {
                text += std::format("\npgi {:.2f} ms", gpuPgiMs_ / n);
            }
            if (settings.taa) {
                const bool useFsr = settings.upscalerMode != UpscalerMode::Off && view_->fsr().available();
                text += std::format("\n{} {:.2f} ms", useFsr ? view_->fsr().providerName() : "taa resolve",
                                    gpuTaaMs_ / n);
            }
            if (scene_->shadow() != nullptr) {
                text += std::format("\nshadow chain {:.2f} ms (trace {:.2f}, temporal/blur {:.2f})",
                                    (gpuShadowMs_[0] + gpuShadowMs_[1] + gpuShadowMs_[2]) / n, gpuShadowMs_[0] / n,
                                    (gpuShadowMs_[1] + gpuShadowMs_[2]) / n);
            }
            if (view_->gtao()) {
                text += std::format("\ngtao {:.2f} ms", (gpuAoMs_[0] + gpuAoMs_[1] + gpuAoMs_[2]) / n);
            }
            if (settings.noBloom == false) {
                text += std::format("\nbloom {:.2f} ms", gpuBloomMs_ / n);
            }
        }
        ImGui::TextUnformatted(text.c_str());
        if (mono != nullptr) {
            ImGui::PopFont();
        }
        if (primary.activeGraph != nullptr && ImGui::CollapsingHeader("frame")) {
            const rg::GraphStats& stats = primary.activeGraph->stats();
            ImGui::TextUnformatted(std::format("builder {}", primary.activeFrameId).c_str());
            ImGui::TextUnformatted(std::format("passes {} executed / {} declared, {} culled", stats.passesExecuted,
                                               stats.passesDeclared, stats.passesCulled)
                                       .c_str());
            ImGui::TextUnformatted(std::format("transient {:.2f} MB summed, {:.2f} MB peak",
                                               static_cast<double>(stats.transientBytesSummed) / (1024.0 * 1024.0),
                                               static_cast<double>(stats.transientBytesPeak) / (1024.0 * 1024.0))
                                       .c_str());
        }
    }
    ImGui::End();
    ImGui::Render();
}
