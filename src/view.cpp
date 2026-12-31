#include "view.hpp"

#include <cassert>
#include <cstring>

#include "frame/passes/passes.hpp"
#include "frame/view_keys.hpp"
#include "render/shader_system.hpp"
#include "settings.hpp"
#include "shared/cull.inl"

#include <algorithm>
#include <atomic>
#include <glm/glm.hpp>
#include <print>

namespace {

auto nextViewId() -> uint32_t {
    static std::atomic<uint32_t> next{0};
    return next.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

View::View(const Context& ctx, Bindless& bindless, UploadContext& upload, const RenderSettings& settings,
           const gfx::Extent2D extent, const gfx::Extent2D displayExtent)
    : id_(nextViewId()),
      ldr_(std::in_place, ctx,
           ImageDesc{.format = kLdrFormat,
                     .usage = gfx::ImageUsage::ColorAttachment | gfx::ImageUsage::TransferSrc |
                              gfx::ImageUsage::Sampled | gfx::ImageUsage::Storage},
           displayExtent.width > 0 ? displayExtent : extent),
      extent_(extent),
      displayExtent_(displayExtent.width > 0 ? displayExtent : extent),
      visbuffer_(ctx, bindless, extent),
      hiz_(ctx, bindless, extent),
      cull_(ctx, bindless),
      debugPass_(ctx, bindless, kLdrFormat),
      gbuffer_(ctx, bindless, extent),
      shading_(ctx, bindless, extent, settings.transparentShadows),
      taa_(ctx, bindless, extent),
      fsr_(ctx, bindless, extent, displayExtent.width > 0 ? displayExtent : extent, settings.upscalerMode,
           settings.fsrQuality),
      exposure_(ctx, bindless, upload),
      bloom_(ctx, bindless, extent),
      tonemap_(ctx, bindless, *ldr_),
      globals_(ctx, bindless),
      fallbacks_(frame::CreateMode::Device, &ctx, &bindless, &upload),
      emptyInstances_(
          createBuffer(ctx, sizeof(MeshInstancesHead), gfx::BufferUsage::Storage, MemKind::HostSequential)) {
    std::memset(emptyInstances_.mapped, 0, sizeof(MeshInstancesHead));
    flushBuffer(ctx, emptyInstances_);
    registerHeapBuffer(&bindless, BufferHeapKind::MeshInstancesHead, emptyInstances_, emptyInstancesHeadSlot_);

    if (ctx.features.meshShader) {
        drawCapacity_ = meshDrawCapacity(queryMeshDrawLimits(ctx));
        if (drawCapacity_ < MESHLET_INSTANCE_CAPACITY) {
            std::println(stderr, "mesh shader limits cap the meshlet instance list at {} (of {})", drawCapacity_,
                         MESHLET_INSTANCE_CAPACITY);
        }
    } else {
        drawCapacity_ = MESHLET_INSTANCE_CAPACITY;
    }
    if (!settings.noAo) {
        gtao_.emplace(ctx, bindless, extent, settings.aoScale);
    }
    if (settings.tier != QualityTier::Raster) {
        reflection_.emplace(ctx, bindless, extent, settings.reflectionScale);
    }
    transparent_.emplace(ctx, bindless, shading_.hdrDesc().format);
    if (settings.transparentShadows && ctx.features.rayQuery) {
        transmittance_.emplace(ctx, bindless);
    }
    if (!settings.noVolumetrics) {
        volumetric::Settings volSettings = settings.volumetric;
        if (!settings.volumetricGridExplicit && (settings.noRt || !ctx.features.rayQuery)) {
            volSettings.grid = {VOLUMETRIC_NON_RT_DEFAULT_X, VOLUMETRIC_NON_RT_DEFAULT_Y,
                                VOLUMETRIC_NON_RT_DEFAULT_Z};
        }
        volumetrics_.emplace(ctx, bindless, volSettings, shading_.hdrDesc().format);
    }
    stbn_.emplace(ctx, bindless, upload);
    shaders_ = std::make_unique<ShaderSystem>(ctx, bindless, visbuffer_, shading_);
    registerPersistentResources();
    debugView_.view = static_cast<uint32_t>(std::max(0, settings.debugView));
    debugView_.hizMip = settings.hizMip;
    frozenExposure_ = settings.fixedExposure;
}

View::View(frame::CreateMode mode, const RenderSettings& settings, const gfx::Extent2D extent,
           const gfx::Extent2D displayExtent)
    : id_(nextViewId()),
      ldr_(std::in_place,
           ImageDesc{.format = kLdrFormat,
                     .usage = gfx::ImageUsage::ColorAttachment | gfx::ImageUsage::TransferSrc |
                              gfx::ImageUsage::Sampled | gfx::ImageUsage::Storage},
           displayExtent.width > 0 ? displayExtent : extent),
      extent_(extent),
      displayExtent_(displayExtent.width > 0 ? displayExtent : extent),
      visbuffer_(mode, extent),
      hiz_(mode, extent),
      cull_(mode),
      debugPass_(mode),
      gbuffer_(mode, extent),
      shading_(mode, extent),
      taa_(mode, extent),
      fsr_(mode, extent, displayExtent.width > 0 ? displayExtent : extent),
      exposure_(mode),
      bloom_(mode, extent),
      tonemap_(mode, extent),
      globals_(mode),
      fallbacks_(mode, nullptr, nullptr, nullptr) {
    assert(mode == frame::CreateMode::Declare);
    drawCapacity_ = MESHLET_INSTANCE_CAPACITY;
    if (!settings.noAo) {
        gtao_.emplace(mode, extent, settings.aoScale);
    }
    if (settings.tier != QualityTier::Raster) {
        reflection_.emplace(mode, extent, settings.reflectionScale);
    }
    transparent_.emplace(mode);
    if (settings.transparentShadows && !settings.noRt) {
        transmittance_.emplace(mode);
    }
    if (!settings.noVolumetrics) {
        volumetric::Settings volSettings = settings.volumetric;
        if (!settings.volumetricGridExplicit && settings.noRt) {
            volSettings.grid = {VOLUMETRIC_NON_RT_DEFAULT_X, VOLUMETRIC_NON_RT_DEFAULT_Y,
                                VOLUMETRIC_NON_RT_DEFAULT_Z};
        }
        volumetrics_.emplace(mode, volSettings, shading_.hdrDesc().format);
    }
    debugView_.view = static_cast<uint32_t>(std::max(0, settings.debugView));
    debugView_.hizMip = settings.hizMip;
    frozenExposure_ = settings.fixedExposure;
    shaders_ = std::make_unique<ShaderSystem>(mode);
    registerPersistentResources();
}

View::~View() {
    shaders_.reset();
}

auto View::shaders() -> ShaderSystem& {
    return *shaders_;
}

auto View::shaders() const -> const ShaderSystem& {
    return *shaders_;
}

void View::afterResize() {
    ldrState_ = {};
    const gfx::Extent2D disp = ldr_
                                   ? gfx::Extent2D{.width = ldr_->image().desc.extent.width,
                                                   .height = ldr_->image().desc.extent.height}
                                   : extent_;
    const bool fsrOn = fsr_.available() && fsr_.activeMode() != UpscalerMode::Off;
    const gfx::Extent2D ren = fsrOn ? fsrRenderExtent(disp, fsr_.activeMode(), fsr_.activeQuality()) : disp;
    const bool renDiffers = ren.width != disp.width || ren.height != disp.height;
    displayExtent_ = disp;
    extent_ = ren;
    if (fsr_.renderExtent().width != ren.width || fsr_.renderExtent().height != ren.height ||
        fsr_.displayExtent().width != disp.width || fsr_.displayExtent().height != disp.height) {
        fsr_.setExtents(ren, disp);
    }
    if (renDiffers) {
        visbuffer_.resize(ren);
        hiz_.resize(ren);
        gbuffer_.resize(ren);
        shading_.resize(ren);
        taa_.resize(ren);
        bloom_.resize(ren);
        if (gtao_) {
            gtao_->resize(ren);
        }
        if (reflection_) {
            reflection_->resize(ren);
        }
    }
    resetHistory();
    registerPersistentResources();
    for (auto& [name, target] : histories_) {
        (void)name;
        target.resize(extent());
    }
}

void View::resetHistory() {
    prevCameraInfo = {};
    prevViewProjUnjittered = glm::mat4{1.0F};
    prevJitter = glm::vec2{0.0F};
    havePrevCamera = false;
    history_.clear();
    resources_.invalidateAll();
    if (volumetrics_) {
        volumetrics_->resetHistory();
    }
    for (auto& [name, target] : histories_) {
        (void)name;
        target.invalidate();
    }
}

void View::registerPersistentResources() {
    if (resources_.contains(frame::view_keys::kTaaHistory)) {
        for (const std::string_view key :
             {frame::view_keys::kTaaHistory.name, frame::view_keys::kDepthParity.name, frame::view_keys::kHiz.name,
              frame::view_keys::kHizCounter.name, frame::view_keys::kCullWork.name,
              frame::view_keys::kCullMeshlets.name, frame::view_keys::kCullBits.name,
              frame::view_keys::kCullCommands.name, frame::view_keys::kCullStats.name}) {
            if (resources_.contains(key)) {
                resources_.remove(key);
            }
        }
    }
    resources_.addHistory(frame::view_keys::kTaaHistory, taa_.historyDesc(), taa_.resourceSlot(0),
                          taa_.resourceSlot(1));
    if (resources_.contains(frame::view_keys::kAoHistory)) {
        resources_.remove(frame::view_keys::kAoHistory);
    }
    if (gtao_) {
        resources_.addHistory(frame::view_keys::kAoHistory, gtao_->historyDesc(), gtao_->resourceSlot(0),
                              gtao_->resourceSlot(1));
    }
    if (resources_.contains(frame::view_keys::kReflectionHistory)) {
        resources_.remove(frame::view_keys::kReflectionHistory);
    }
    if (reflection_) {
        resources_.addHistory(frame::view_keys::kReflectionHistory, reflection_->historyDesc(),
                              reflection_->resourceSlot(0), reflection_->resourceSlot(1));
    }
    if (resources_.contains(frame::view_keys::kVolumetricScatter)) {
        resources_.remove(frame::view_keys::kVolumetricScatter);
    }
    if (resources_.contains(frame::view_keys::kVolumetricIntegrated)) {
        resources_.remove(frame::view_keys::kVolumetricIntegrated);
    }
    if (volumetrics_) {
        resources_.addParity(frame::view_keys::kVolumetricScatter, volumetrics_->scatterDesc(),
                             {.image = &volumetrics_->scatterImage(0),
                              .view = volumetrics_->scatterImage(0).view,
                              .sampledSlot = volumetrics_->scatterSampledSlot(0),
                              .storageSlot = volumetrics_->scatterStorageSlot(0)},
                             {.image = &volumetrics_->scatterImage(1),
                              .view = volumetrics_->scatterImage(1).view,
                              .sampledSlot = volumetrics_->scatterSampledSlot(1),
                              .storageSlot = volumetrics_->scatterStorageSlot(1)});
        resources_.addTexture(frame::view_keys::kVolumetricIntegrated, volumetrics_->integratedDesc(),
                              {.image = &volumetrics_->integratedImage(),
                               .view = volumetrics_->integratedImage().view,
                               .sampledSlot = volumetrics_->integratedSampledSlot(),
                               .storageSlot = volumetrics_->integratedStorageSlot()});
    }
    if (resources_.contains(frame::view_keys::kTransparentDraws)) {
        resources_.remove(frame::view_keys::kTransparentDraws);
    }
    if (transparent_) {
        resources_.addBuffer(frame::view_keys::kTransparentDraws, transparent_->drawDesc(), transparent_->drawSlot(0),
                             {}, kFramesInFlight);
        for (uint32_t i = 1; i < kFramesInFlight; ++i) {
            resources_.setSlot(frame::view_keys::kTransparentDraws, i, transparent_->drawSlot(i));
        }
    }

    if (resources_.contains(frame::view_keys::kExposureHistogram)) {
        resources_.remove(frame::view_keys::kExposureHistogram);
        resources_.remove(frame::view_keys::kExposureState);
    }
    constexpr gfx::BufferUsage kExposureUsage =
        gfx::BufferUsage::Storage;
    const Buffer& histogram = exposure_.histogramBuffer();
    resources_.addBuffer(frame::view_keys::kExposureHistogram,
                         {.size = Exposure::histogramSize(), .usage = kExposureUsage},
                         {.buffer = &histogram, .address = histogram.addr});
    const Buffer& state0 = exposure_.stateBuffer(0);
    const Buffer& state1 = exposure_.stateBuffer(1);
    resources_.addBufferParity(
        frame::view_keys::kExposureState, {.size = Exposure::stateSize(), .usage = kExposureUsage},
        {.buffer = &state0, .address = state0.addr}, {.buffer = &state1, .address = state1.addr});

    const auto imageSlot = [](const Image& image, const uint32_t sampled) {
        return frame::ResourceSlot{.image = &image, .view = image.view, .sampledSlot = sampled};
    };
    const auto addImage = [this](const auto key, const Image& image, const uint32_t sampled) {
        resources_.addTexture(key, frame::passes::rgTextureDesc(image.desc),
                              {.image = &image, .view = image.view, .sampledSlot = sampled});
    };
    (void)imageSlot;
    resources_.addParity(frame::view_keys::kDepthParity, frame::passes::rgTextureDesc(visbuffer_.depth[0].desc),
                         {.image = &visbuffer_.depth[0],
                          .view = visbuffer_.depth[0].view,
                          .sampledSlot = visbuffer_.depthSlot(0)},
                         {.image = &visbuffer_.depth[1],
                          .view = visbuffer_.depth[1].view,
                          .sampledSlot = visbuffer_.depthSlot(1)});

    addImage(frame::view_keys::kHiz, hiz_.hiz, hiz_.sampledSlot());
    const Buffer& counter = hiz_.counterBuffer();
    resources_.addBuffer(frame::view_keys::kHizCounter, {.size = Hiz::counterBufferSize(), .usage = kExposureUsage},
                         {.buffer = &counter, .address = counter.addr});
    const auto addCullBuffer = [this](const auto key, const Buffer& buffer, gfx::DeviceSize size, const bool address) {
        resources_.addBuffer(key,
                             {.size = size, .usage = address ? kExposureUsage : gfx::BufferUsage::Storage},
                             {.buffer = &buffer, .address = address ? buffer.addr : 0});
    };
    addCullBuffer(frame::view_keys::kCullWork, cull_.workBuffer(), CullPasses::workBufferSize(cull_.maxMeshInstances()),
                  false);
    addCullBuffer(frame::view_keys::kCullMeshlets, cull_.meshletBuffer(), CullPasses::meshletBufferSize(), true);
    addCullBuffer(frame::view_keys::kCullBits, cull_.bitsBuffer(), CullPasses::bitsBufferSize(), false);
    addCullBuffer(frame::view_keys::kCullCommands, cull_.commandBuffer(), CullPasses::commandBufferSize(), false);
    addCullBuffer(frame::view_keys::kCullStats, cull_.statsBuffer(), CullPasses::statsBufferSize(), false);
}

auto View::history(const std::string_view name, const rg::TextureDesc& desc) -> frame::HistoryTarget& {
    const std::string key{name};
    if (const auto it = histories_.find(key); it != histories_.end()) {
        return it->second;
    }
    return histories_.emplace(key, frame::HistoryTarget{key, desc, desc.size.resolve(extent())}).first->second;
}

void View::updateCamera(const float dt, const float timeSeconds, const RenderSettings& settings, GLFWwindow* window,
                        const bool mouseCaptured) {
    if (path_ && (settings.cameraPath || window == nullptr)) {
        camera_.setPose(path_->sample(timeSeconds));
        applyPoseOverrides(settings);
    } else if (window != nullptr && mouseCaptured) {
        camera_.update(window, dt);
    }
    const glm::vec3 drift{settings.cameraDrift[0], settings.cameraDrift[1], settings.cameraDrift[2]};
    if (drift != glm::vec3{0.0F} || settings.cameraSpinDegPerSec != 0.0F) {
        if (!driftBase_) {
            driftBase_ = camera_.pose();
        }
        CameraPose p = *driftBase_;
        p.position += drift * timeSeconds;
        p.yaw += glm::radians(settings.cameraSpinDegPerSec) * timeSeconds;
        camera_.setPose(p);
    }
}

void View::applyPoseOverrides(const RenderSettings& settings) {
    if (settings.cameraPos) {
        camera_.position = {(*settings.cameraPos)[0], (*settings.cameraPos)[1], (*settings.cameraPos)[2]};
    }
    if (settings.cameraYawDeg) {
        camera_.yaw = glm::radians(*settings.cameraYawDeg);
    }
    if (settings.cameraPitchDeg) {
        constexpr float kMaxPitch = glm::radians(89.5F);
        camera_.pitch = std::clamp(glm::radians(*settings.cameraPitchDeg), -kMaxPitch, kMaxPitch);
    }
}

void View::setPath(const CameraPathBounds& bounds, const RenderSettings& settings) {
    const CameraPathStyle style = pathStyleFor(bounds);
    path_ = CameraPath{bounds, style == CameraPathStyle::Hero ? 48.0F : 40.0F, style};
    camera_.setPose(path_->sample(0.0F));  // start inside the scene
    applyPoseOverrides(settings);
}

void View::resetPath() {
    path_ = CameraPath{};
}
