#include "scene/scene_runtime.hpp"

#include "frame/scene_keys.hpp"

#include "frame/passes/passes.hpp"

#include <cassert>
#include <cmath>

#include "scene/builtin_scenes.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/scene_merge.hpp"
#include "settings.hpp"

#include <algorithm>
#include <filesystem>
#include <format>
#include <print>
#include <vector>

namespace {

constexpr const char* kDefaultScene = "assets/scenes/intel-sponza/scene.gltf";

}  // namespace

SceneRuntime::SceneRuntime(const Context& ctx, Bindless& bindless, UploadContext& upload)
    : ctx_(&ctx), bindless_(&bindless), upload_(&upload), lights_(std::make_unique<LightsPool>(ctx, bindless)) {}

SceneRuntime::SceneRuntime(frame::CreateMode mode, frame::SceneFrameCaps caps)
    : declareMode_(true), caps_(caps), lights_(std::make_unique<LightsPool>(mode)) {
    assert(mode == frame::CreateMode::Declare);
}

SceneRuntime::~SceneRuntime() = default;

void SceneRuntime::configureFrame(const RenderSettings& settings, const VkExtent2D extent,
                                  const std::function<void(ScreenResources*)>& registerScreen) {
    pgi_.reset();
    removeShadowResources();
    shadow_.reset();
    if (!hasTlas()) {
        return;
    }
    std::optional<pgi::SceneBounds> worldBounds;
    if (bounds_) {
        worldBounds = pgi::SceneBounds{.min = bounds_->min, .max = bounds_->max};
    }
    if (!settings.noGi) {
        if (declareMode_) {
            pgi_ = std::make_unique<Pgi>(frame::CreateMode::Declare, extent, settings.pgi, worldBounds);
        } else {
            pgi_ = std::make_unique<Pgi>(*ctx_, *bindless_, *upload_, extent, settings.pgi, worldBounds);
            if (registerScreen) {
                registerScreen(pgi_.get());
            }
        }
    }
    if (!settings.hardShadows) {
        if (declareMode_) {
            shadow_ = std::make_unique<ShadowSun>(frame::CreateMode::Declare, extent, settings.shadowScale,
                                                  settings.shadowMode());
        } else {
            shadow_ =
                std::make_unique<ShadowSun>(*ctx_, *bindless_, extent, settings.shadowScale, settings.shadowMode());
            if (registerScreen) {
                registerScreen(shadow_.get());
            }
        }
    }
    registerSceneResources();
}

void SceneRuntime::registerSceneResources() {
    removeSceneResources();
    if (rt_ != nullptr && rt_->hasTlas()) {
        const Buffer& tlas = rt_->tlasStorageBuffer();
        resources_.addBuffer(frame::scene_keys::kTlas,
                             {.size = tlas.size, .usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR},
                             {.buffer = tlas.handle()}, rt_->tlasState());
        const Buffer& scratch = rt_->tlasScratchBuffer();
        resources_.addBuffer(frame::scene_keys::kTlasScratch,
                             {.size = scratch.size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
                             {.buffer = scratch.handle()}, rt_->scratchState());
    }
    if (lights_ != nullptr) {
        resources_.addBuffer(frame::scene_keys::kLights,
                             {.size = LightsPool::bufferSize(), .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
                             {.buffer = lights_->buffer(0).handle()}, {}, kFramesInFlight);
        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            resources_.setSlot(frame::scene_keys::kLights.name, i, {.buffer = lights_->buffer(i).handle()});
        }
    }
    if (pgi_ != nullptr) {
        const Pgi& pgi = *pgi_;
        const auto addTexture = [this](const auto key, const Image& image, const uint32_t sampled,
                                       const uint32_t storage) {
            resources_.addTexture(key, frame::passes::rgTextureDesc(image.desc),
                                  {.image = image.handle(), .view = image.view.get(), .sampledSlot = sampled,
                                   .storageSlot = storage});
        };
        addTexture(frame::scene_keys::kPgiIrradiance, pgi.irradiance, pgi.irradianceSlot(),
                   pgi.irradianceStorageSlot());
        addTexture(frame::scene_keys::kPgiVisibility, pgi.visibility, pgi.visibilitySlot(),
                   pgi.visibilityStorageSlot());
        addTexture(frame::scene_keys::kPgiGiHalf, pgi.giHalf, pgi.giHalfSlot(), pgi.giHalfStorageSlot());
        const auto addBuffer = [this](const auto key, const Buffer& buffer) {
            resources_.addBuffer(key, {.size = buffer.size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
                                 {.buffer = buffer.handle()});
        };
        addBuffer(frame::scene_keys::kPgiProbes, pgi.probeBuffer());
        addBuffer(frame::scene_keys::kPgiTrace, pgi.traceBuffer());
    }
    registerShadowResources();
}

void SceneRuntime::removeSceneResources() {
    for (const std::string_view key : {frame::scene_keys::kTlas.name, frame::scene_keys::kTlasScratch.name,
                                       frame::scene_keys::kLights.name, frame::scene_keys::kPgiIrradiance.name,
                                       frame::scene_keys::kPgiVisibility.name, frame::scene_keys::kPgiGiHalf.name,
                                       frame::scene_keys::kPgiProbes.name, frame::scene_keys::kPgiTrace.name}) {
        if (resources_.contains(key)) {
            resources_.remove(key);
        }
    }
    removeShadowResources();
}

void SceneRuntime::registerShadowResources() {
    if (shadow_ == nullptr) {
        return;
    }
    removeShadowResources();
    const ShadowSun& shadow = *shadow_;
    const auto addTexture = [this](const auto key, const Image& image, const uint32_t sampled,
                                   const uint32_t storage) {
        resources_.addTexture(key, frame::passes::rgTextureDesc(image.desc),
                              {.image = image.handle(), .view = image.view.get(), .sampledSlot = sampled,
                               .storageSlot = storage});
    };
    addTexture(frame::scene_keys::kShadowRaw, shadow.rawImage(), shadow.rawSampledSlot(),
               shadow.rawStorageSlot());
    if (shadow.mode() == ShadowMode::Spatial) {
        addTexture(frame::scene_keys::kShadowFlags, shadow.flagsImage(), shadow.flagsSampledSlot(),
                   shadow.flagsStorageSlot());
    }
    addTexture(frame::scene_keys::kShadowFilteredA, shadow.filteredImage(0), shadow.filteredSampledSlot(0),
               shadow.filteredStorageSlot(0));
    addTexture(frame::scene_keys::kShadowFilteredB, shadow.filteredImage(1), shadow.filteredSampledSlot(1),
               shadow.filteredStorageSlot(1));
    if (shadow.mode() == ShadowMode::Temporal) {
        // The accumulation pair: roles swap on commit, validity is the registry's.
        resources_.addHistory(frame::scene_keys::kShadowHistory, frame::passes::rgTextureDesc(shadow.historyImage(0).desc),
                              {.image = shadow.historyImage(0).handle(), .view = shadow.historyImage(0).view.get(),
                               .sampledSlot = shadow.historySampledSlot(0),
                               .storageSlot = shadow.historyStorageSlot(0)},
                              {.image = shadow.historyImage(1).handle(), .view = shadow.historyImage(1).view.get(),
                               .sampledSlot = shadow.historySampledSlot(1),
                               .storageSlot = shadow.historyStorageSlot(1)});
    }
}

void SceneRuntime::removeShadowResources() {
    for (const std::string_view key : {frame::scene_keys::kShadowRaw.name, frame::scene_keys::kShadowFlags.name,
                                       frame::scene_keys::kShadowHistory.name,
                                       frame::scene_keys::kShadowFilteredA.name,
                                       frame::scene_keys::kShadowFilteredB.name}) {
        if (resources_.contains(key)) {
            resources_.remove(key);
        }
    }
}

auto SceneRuntime::counts() const -> SceneCollection::Counts {
    return collection_ ? collection_->counts() : SceneCollection::Counts{};
}

auto SceneRuntime::load(const SceneLoadSettings& settings) -> LoadResult {
    const bool explicitScene = !settings.scene.empty();
    const std::filesystem::path path =
        explicitScene ? std::filesystem::path{settings.scene} : std::filesystem::path{kDefaultScene};
    if (!explicitScene && !std::filesystem::exists(path)) {
        std::println("no --scene given and {} does not exist: rendering an empty frame", kDefaultScene);
        collection_.reset();
        rt_.reset();
        bounds_.reset();
        label_.clear();
        pgi_.reset();
        removeShadowResources();
        shadow_.reset();
        caps_ = {};
        lights_->upload(*ctx_, {});
        return LoadResult::Empty;
    }

    std::vector<std::string> skippedAddons;
    const std::vector<std::string> paths = gatherScenePaths(
        path.string(), settings.sceneAdds, settings.sponzaAddons,
        [](const std::string& p) { return std::filesystem::exists(p); }, &skippedAddons);
    for (const std::string& skipped : skippedAddons) {
        std::println("--sponza-addons: {} does not exist, skipped (scripts/fetch_assets.sh)", skipped);
    }
    label_ = paths.size() > 1 ? std::format("{} (+{} scene(s))", path.string(), paths.size() - 1) : path.string();
    const bool builtin = explicitScene && (settings.scene == kBuiltinCornell || settings.scene == kBuiltinHall ||
                                          settings.scene == kBuiltinTintedShadow ||
                                          settings.scene == kBuiltinTintStack);
    if (builtin && paths.size() > 1) {
        std::println(stderr, "scene '{}': builtin scenes cannot be combined with add-on scenes", settings.scene);
        return LoadResult::Failed;
    }

    collection_ = std::make_unique<SceneCollection>(*ctx_, *bindless_, *upload_);

    std::optional<CameraPathBounds> combinedBounds;
    auto includeBounds = [&](const CpuScene& cpu, const glm::mat4& world) {
        const auto b = sceneBounds(cpu);
        if (!b) {
            return;
        }
        glm::vec3 mn{1.0e30F};
        glm::vec3 mx{-1.0e30F};
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 c{(corner & 1) != 0 ? b->max.x : b->min.x, (corner & 2) != 0 ? b->max.y : b->min.y,
                              (corner & 4) != 0 ? b->max.z : b->min.z};
            const glm::vec3 w{world * glm::vec4{c, 1.0F}};
            mn = glm::min(mn, w);
            mx = glm::max(mx, w);
        }
        if (!combinedBounds) {
            combinedBounds = CameraPathBounds{.min = mn, .max = mx, .focus = b->focus};
        } else {
            combinedBounds->min = glm::min(combinedBounds->min, mn);
            combinedBounds->max = glm::max(combinedBounds->max, mx);
        }
    };

    const glm::mat4 identity{1.0F};
    uint32_t loaded = 0;
    std::vector<CpuLight> cpuLights;
    for (const std::string& p : paths) {
        if (builtin) {
            const CpuScene cpuScene =
                (p == kBuiltinCornell) ? cornellScene()
                : (p == kBuiltinHall) ? hallScene()
                : (p == kBuiltinTintedShadow) ? tintedShadowScene()
                                              : tintStackScene();
            includeBounds(cpuScene, identity);
            if (collection_->addScene(cpuScene, settings.maxTextureSize, identity, settings.transparencyMode) >=
                0) {
                ++loaded;
            }
        } else if (const auto cpu = loadGltf(std::filesystem::path{p}); cpu) {
            includeBounds(*cpu, identity);
            cpuLights.insert(cpuLights.end(), cpu->lights.begin(), cpu->lights.end());
            if (collection_->addScene(*cpu, settings.maxTextureSize, identity, settings.transparencyMode) >= 0) {
                ++loaded;
            }
        } else {
            std::println(stderr, "scene '{}': {}", p, cpu.error());
        }
    }
    if (loaded == 0) {
        std::println(stderr, "scene '{}': nothing could be loaded", label_);
        collection_.reset();
        rt_.reset();
        bounds_.reset();
        pgi_.reset();
        removeShadowResources();
        shadow_.reset();
        caps_ = {};
        lights_->upload(*ctx_, {});
        return explicitScene ? LoadResult::Failed : LoadResult::Empty;
    }

    bounds_ = combinedBounds;

    const auto sceneCounts = collection_->counts();
    std::println("scene '{}': {} entit(ies), {} meshlets (all LODs) across {} scene(s)", label_, sceneCounts.entities,
                 sceneCounts.meshlets, sceneCounts.scenes);

    rt_.reset();
    if ((!settings.noShadows || settings.buildRt) && sceneCounts.scenes > 0) {
        rt_ = std::make_unique<RtScene>(*ctx_, *bindless_, *upload_);
        rt_->build(*collection_);
    }

    std::vector<GpuLight> poolLights;
    if (settings.debugLights > 0) {
        glm::vec3 centre{0.0F, 2.0F, 0.0F};
        float spanX = 6.0F;
        float spanY = 4.0F;
        if (combinedBounds) {
            centre = 0.5F * (combinedBounds->min + combinedBounds->max);
            spanX = combinedBounds->max.x - combinedBounds->min.x;
            spanY = combinedBounds->max.y - combinedBounds->min.y;
        }
        const float radius = glm::clamp(0.35F * spanX, 2.0F, 40.0F);
        const glm::vec3 lightColor[4] = {
            {1.0F, 0.72F, 0.5F}, {0.6F, 0.75F, 1.0F}, {1.0F, 0.4F, 0.25F}, {0.5F, 1.0F, 0.6F}};
        for (uint32_t k = 0; k < settings.debugLights; ++k) {
            const float angle = glm::radians(360.0F) * static_cast<float>(k) / static_cast<float>(settings.debugLights);
            GpuLight light{};
            light.position = {centre.x + radius * std::cos(angle), centre.y - 0.05F * spanY,
                              centre.z + radius * std::sin(angle)};
            light.color = lightColor[k & 3U];
            light.intensity = 240.0F;
            light.radius = glm::clamp(0.12F * spanX, 3.0F, 12.0F);
            light.flags = LIGHT_FLAG_WINDOWED;
            poolLights.push_back(light);
        }
        std::println("lights: {} synthesized point lights around the scene bounds (--debug-lights)",
                     settings.debugLights);
    } else {
        poolLights = toGpuLights(cpuLights, rt_ && rt_->hasTlas() ? 0U : LIGHT_FLAG_NO_SHADOW);
        if (!poolLights.empty()) {
            std::println("lights: {} punctual light(s) imported from KHR_lights_punctual", poolLights.size());
        }
    }
    lights_->upload(*ctx_, poolLights);
    caps_.hasScene = loaded > 0;
    caps_.hasTlas = rt_ && rt_->hasTlas();
    caps_.hasLights = !poolLights.empty();
    const SceneCollection::MaterialCaps materialCaps = collection_->materialCaps();
    caps_.hasTransmissive = materialCaps.hasTransmissive;
    caps_.hasBlended = materialCaps.hasBlended;
    caps_.hasOitEligible = materialCaps.hasOitEligible;
    caps_.hasClearcoat = materialCaps.hasClearcoat;
    return LoadResult::Ok;
}
