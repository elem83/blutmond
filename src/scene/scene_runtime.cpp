#include "scene/scene_runtime.hpp"
#include "render/brixelizer.hpp"

#include "scene/animation.hpp"
#include "scene/asset_cache.hpp"

#include "frame/scene_keys.hpp"

#include "frame/passes/passes.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>

#include "render/cull.hpp"
#include "render/globals.hpp"
#include "render/shader_system.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/fbx_loader.hpp"
#include "scene/scene_merge.hpp"
#include "settings.hpp"

#include <algorithm>
#include <unordered_set>
#include <filesystem>
#include <format>
#include <print>
#include <utility>
#include <vector>

namespace {

constexpr size_t kInstanceHeadBytes = sizeof(MeshInstancesHead);

constexpr auto nextPow2(uint32_t v) -> uint32_t {
    if (v <= 1) {
        return 1;
    }
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1;
}

}

SceneRuntime::SceneRuntime(const Context& ctx, Bindless& bindless, UploadContext& upload)
    : ctx_(&ctx), bindless_(&bindless), upload_(&upload), pool_(std::make_unique<ThreadPool>()),
      lights_(std::make_unique<LightsPool>(ctx, bindless, upload)) {}

SceneRuntime::SceneRuntime(frame::CreateMode mode, frame::SceneFrameCaps caps)
    : declareMode_(true), caps_(caps), lights_(std::make_unique<LightsPool>(mode)) {
    assert(mode == frame::CreateMode::Declare);
}

SceneRuntime::~SceneRuntime() = default;

void SceneRuntime::configureFrame(const RenderSettings& settings, const gfx::Extent2D extent,
                                  const std::function<void(ScreenResources*)>& registerScreen) {
    pgi_.reset();
    brixelizer_.reset();
    removeShadowResources();
    removeCsmResources();
    shadow_.reset();
    csm_.reset();
    std::optional<pgi::SceneBounds> worldBounds;
    if (bounds_) {
        worldBounds = pgi::SceneBounds{.min = bounds_->min, .max = bounds_->max};
    }
    const bool wantBrix = !settings.noGi && (settings.giMode == GiMode::Brixelizer || !hasTlas());
    if (wantBrix && !declareMode_ && collection_ != nullptr) {
        const glm::vec3 center = bounds_ ? (bounds_->min + bounds_->max) * 0.5F : glm::vec3{0.0F};
        brixelizer_ = std::make_unique<Brixelizer>(*ctx_, *bindless_, center, 3U, 0.25F);
        if (brixelizer_->available()) {
            std::vector<BrixelizerMeshDesc> brixMeshes;
            const InstanceSource src = collection_->instanceSource();
            MeshArena& arena = collection_->meshArena();
            for (size_t e = 0; e < src.entityGroups.size(); ++e) {
                const uint32_t group = src.entityGroups[e];
                if (group >= src.lodCounts.size() || src.lodCounts[group] == 0U) {
                    continue;
                }
                const uint32_t meshIdx = group * MAX_LODS;
                if (meshIdx >= src.meshes.size()) {
                    continue;
                }
                const GPUMesh& gm = src.meshes[meshIdx];
                if (gm.primitive_count == 0U || gm.vertex_count == 0U) {
                    continue;
                }
                const auto [posBuf, posOff] = arena.bufferFor(gm.positions, BufferHeapKind::Float3);
                const auto [idxBuf, idxOff] = arena.bufferFor(gm.primitive_indices, BufferHeapKind::Uint);
                if (posBuf == nullptr || idxBuf == nullptr) {
                    continue;
                }
                const glm::mat4& w = src.entityWorld[e];
                const glm::vec3 localCenter = (gm.aabb.min + gm.aabb.max) * 0.5F;
                const glm::vec3 localExt = (gm.aabb.max - gm.aabb.min) * 0.5F;
                const glm::vec3 c = glm::vec3{w * glm::vec4{localCenter, 1.0F}};
                const glm::mat3 absM{glm::abs(w[0]), glm::abs(w[1]), glm::abs(w[2])};
                const glm::vec3 ext = absM * localExt;
                brixMeshes.push_back({
                    .positions = posBuf,
                    .indices = idxBuf,
                    .vertexOffsetBytes = static_cast<uint32_t>(posOff),
                    .vertexStrideBytes = sizeof(glm::vec3),
                    .vertexCount = gm.vertex_count,
                    .indexOffsetBytes = static_cast<uint32_t>(idxOff),
                    .triangleCount = gm.primitive_count,
                    .index16 = false,
                    .transform = w,
                    .aabbMin = c - ext,
                    .aabbMax = c + ext,
                });
            }
            if (!brixMeshes.empty()) {
                brixelizer_->setStaticScene(brixMeshes);
            }
        }
    }
    if (!hasTlas()) {
        if (!settings.noGi && brixelizer_ != nullptr && brixelizer_->available()) {
            if (declareMode_) {
                pgi_ = std::make_unique<Pgi>(frame::CreateMode::Declare, extent, settings.pgi, worldBounds);
            } else {
                pgi_ = std::make_unique<Pgi>(*ctx_, *bindless_, *upload_, extent, settings.pgi, worldBounds);
                if (registerScreen) {
                    registerScreen(pgi_.get());
                }
            }
        }
        if (!settings.noShadows && ctx_->features.csmShadow) {
            const CsmOptions options{.size = settings.csmSize,
                                     .cascades = settings.csmCascades,
                                     .distance = settings.csmDistance,
                                     .hard = settings.hardShadows};
            if (declareMode_) {
                csm_ = std::make_unique<CsmShadow>(frame::CreateMode::Declare, options);
            } else {
                csm_ = std::make_unique<CsmShadow>(*ctx_, *bindless_, options);
                if (registerScreen) {
                    registerScreen(csm_.get());
                }
            }
            registerSceneResources();
        } else {
            registerSceneResources();
        }
        return;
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
    sceneResourcesChanged_ = true;
    removeSceneResources();
    registerInstanceResources();
    if (rt_ != nullptr && rt_->hasTlas()) {
        const Buffer& tlas = rt_->tlasStorageBuffer(0);
        resources_.addBuffer(frame::scene_keys::kTlas,
                             {.size = tlas.size, .usage = gfx::BufferUsage::AccelerationStructureStorage},
                             {.buffer = &tlas}, {}, kFramesInFlight);
        const Buffer& scratch = rt_->tlasScratchBuffer(0);
        resources_.addBuffer(frame::scene_keys::kTlasScratch,
                             {.size = scratch.size, .usage = gfx::BufferUsage::Storage},
                             {.buffer = &scratch}, {}, kFramesInFlight);
        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            resources_.setSlot(frame::scene_keys::kTlas.name, i,
                               {.buffer = &rt_->tlasStorageBuffer(i)});
            resources_.setSlot(frame::scene_keys::kTlasScratch.name, i,
                               {.buffer = &rt_->tlasScratchBuffer(i)});
        }
    }
    if (lights_ != nullptr) {
        resources_.addBuffer(frame::scene_keys::kLights,
                             {.size = LightsPool::bufferSize(), .usage = gfx::BufferUsage::Storage},
                             {.buffer = &lights_->buffer(0)}, {}, kFramesInFlight);
        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            resources_.setSlot(frame::scene_keys::kLights.name, i, {.buffer = &lights_->buffer(i)});
        }
    }
    if (pgi_ != nullptr) {
        const Pgi& pgi = *pgi_;
        const auto addTexture = [this](const auto key, const Image& image, const uint32_t sampled,
                                       const uint32_t storage) {
            resources_.addTexture(key, frame::passes::rgTextureDesc(image.desc),
                                  {.image = &image, .view = image.view, .sampledSlot = sampled,
                                   .storageSlot = storage});
        };
        addTexture(frame::scene_keys::kPgiIrradiance, pgi.irradiance, pgi.irradianceSlot(),
                   pgi.irradianceStorageSlot());
        addTexture(frame::scene_keys::kPgiVisibility, pgi.visibility, pgi.visibilitySlot(),
                   pgi.visibilityStorageSlot());
        addTexture(frame::scene_keys::kPgiGiHalf, pgi.giHalf, pgi.giHalfSlot(), pgi.giHalfStorageSlot());
        const auto addBuffer = [this](const auto key, const Buffer& buffer) {
            resources_.addBuffer(key, {.size = buffer.size, .usage = gfx::BufferUsage::Storage},
                                 {.buffer = &buffer});
        };
        addBuffer(frame::scene_keys::kPgiProbes, pgi.probeBuffer());
        addBuffer(frame::scene_keys::kPgiTrace, pgi.traceBuffer());
    }
    registerShadowResources();
    registerCsmResources();
}

void SceneRuntime::removeSceneResources() {
    for (const std::string_view key : {frame::scene_keys::kTlas.name, frame::scene_keys::kTlasScratch.name,
                                       frame::scene_keys::kLights.name, frame::scene_keys::kEntityTransforms.name,
                                       frame::scene_keys::kEntityMeshGroups.name,
                                       frame::scene_keys::kEntityPrevTransforms.name,
                                       frame::scene_keys::kInstanceMaterials.name, frame::scene_keys::kInstanceFlags.name,
                                       frame::scene_keys::kJointMatrices.name, frame::scene_keys::kEntitySkins.name,
                                       frame::scene_keys::kEntityBounds.name, frame::scene_keys::kMorphWeights.name,
                                       frame::scene_keys::kInstances.name,
                                       frame::scene_keys::kPgiIrradiance.name, frame::scene_keys::kPgiVisibility.name,
                                       frame::scene_keys::kPgiGiHalf.name, frame::scene_keys::kPgiProbes.name,
                                       frame::scene_keys::kPgiTrace.name}) {
        if (resources_.contains(key)) {
            resources_.remove(key);
        }
    }
    removeShadowResources();
    removeCsmResources();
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
                              {.image = &image, .view = image.view, .sampledSlot = sampled,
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
                              {.image = &shadow.historyImage(0), .view = shadow.historyImage(0).view,
                               .sampledSlot = shadow.historySampledSlot(0),
                               .storageSlot = shadow.historyStorageSlot(0)},
                              {.image = &shadow.historyImage(1), .view = shadow.historyImage(1).view,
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

void SceneRuntime::registerCsmResources() {
    if (csm_ == nullptr) {
        return;
    }
    removeCsmResources();
    const Image* depths[4] = {&csm_->depthImage(0), &csm_->depthImage(1), &csm_->depthImage(2), &csm_->depthImage(3)};
    const std::string_view keys[4] = {frame::scene_keys::kCsmDepth0.name, frame::scene_keys::kCsmDepth1.name,
                                      frame::scene_keys::kCsmDepth2.name, frame::scene_keys::kCsmDepth3.name};
    for (uint32_t i = 0; i < 4; ++i) {
        resources_.addTexture(keys[i], frame::passes::rgTextureDesc(depths[i]->desc),
                              {.image = depths[i], .view = depths[i]->view, .sampledSlot = csm_->depthSlot(i)});
    }
    resources_.addBuffer(frame::scene_keys::kCsmWork,
                         {.size = csm_->workBuffer().size, .usage = gfx::BufferUsage::Storage | gfx::BufferUsage::Indirect},
                         {.buffer = &csm_->workBuffer()}, {}, kFramesInFlight);
    resources_.addBuffer(frame::scene_keys::kCsmMeshlets,
                         {.size = csm_->meshletBuffer().size, .usage = gfx::BufferUsage::Storage},
                         {.buffer = &csm_->meshletBuffer()}, {}, kFramesInFlight);
    resources_.addBuffer(frame::scene_keys::kCsmCommands,
                         {.size = csm_->commandBuffer().size, .usage = gfx::BufferUsage::Storage | gfx::BufferUsage::Indirect},
                         {.buffer = &csm_->commandBuffer()}, {}, kFramesInFlight);
    resources_.addBuffer(frame::scene_keys::kCsmData,
                         {.size = sizeof(CsmData), .usage = gfx::BufferUsage::Storage},
                         {.buffer = &csm_->dataBufferAt(0)}, {}, kFramesInFlight);
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        resources_.setSlot(frame::scene_keys::kCsmData.name, i, {.buffer = &csm_->dataBufferAt(i)});
    }
}

void SceneRuntime::removeCsmResources() {
    for (const std::string_view key : {frame::scene_keys::kCsmDepth0.name, frame::scene_keys::kCsmDepth1.name,
                                       frame::scene_keys::kCsmDepth2.name, frame::scene_keys::kCsmDepth3.name,
                                       frame::scene_keys::kCsmWork.name, frame::scene_keys::kCsmMeshlets.name,
                                       frame::scene_keys::kCsmCommands.name, frame::scene_keys::kCsmData.name}) {
        if (resources_.contains(key)) {
            resources_.remove(key);
        }
    }
}

auto SceneRuntime::counts() const -> SceneCollection::Counts {
    return collection_ ? collection_->counts() : SceneCollection::Counts{};
}

auto SceneRuntime::materialNames() const -> const std::vector<std::string>& {
    static const std::vector<std::string> kEmpty;
    return collection_ ? collection_->materialNames() : kEmpty;
}

void SceneRuntime::setMaterialShaderInstances(const std::vector<uint32_t>& ids) {
    if (materialShaderIds_.empty()) {
        return;
    }
    if (ctx_ != nullptr) {
        gfx::waitIdle(*ctx_);
    }
    std::fill(materialShaderIds_.begin(), materialShaderIds_.end(), 0U);
    const size_t count = std::min(ids.size(), materialShaderIds_.size());
    std::copy_n(ids.begin(), count, materialShaderIds_.begin());
    if (ctx_ != nullptr && materialShaders_ && materialShaders_.mapped != nullptr) {
        const gfx::DeviceSize bytes = sizeof(uint32_t) * materialShaderIds_.size();
        std::memcpy(materialShaders_.mapped, materialShaderIds_.data(), static_cast<size_t>(bytes));
        flushBuffer(*ctx_, materialShaders_, 0, bytes);
    }
}

void SceneRuntime::setAllMaterialShaderInstance(const uint32_t id) {
    std::vector<uint32_t> ids(materialShaderIds_.size(), id);
    setMaterialShaderInstances(ids);
}

void SceneRuntime::setInstanceShader(const scene::runtime::InstanceHandle handle, const uint32_t id) {
    if (id == 0U) {
        instanceShaderIds_.erase(handle.index);
    } else {
        instanceShaderIds_[handle.index] = std::min<uint32_t>(id, 0xFFFFU);
    }
    instanceShaderDirty_ = true;
}

auto SceneRuntime::addAsset(std::filesystem::path path, CpuScene cpu, const bool builtin)
    -> scene::runtime::AssetHandle {
    scene::runtime::SceneAsset asset;
    asset.path = std::move(path);
    asset.builtin = builtin;
    asset.cpu = std::move(cpu);
    const scene::runtime::AssetHandle handle = assets_.emplace(std::move(asset));
    assets_.get(handle)->handle = handle;
    return handle;
}

auto SceneRuntime::meshHandle(const uint32_t combinedGroup) -> scene::runtime::MeshHandle {
    return meshTable_.handleAt(combinedGroup);
}

auto SceneRuntime::materialHandle(const uint32_t materialRow) -> scene::runtime::MaterialHandle {
    return materialTable_.handleAt(materialRow);
}

auto SceneRuntime::spawn(const scene::runtime::MeshHandle mesh,
                         const std::optional<scene::runtime::MaterialHandle> material, const glm::mat4& world,
                         const bool teleport) -> scene::runtime::InstanceHandle {
    const MeshRecord* record = meshTable_.tryGet(mesh);
    if (record == nullptr) {
        assert(false && "scene: stale mesh handle passed to spawn");
        return {};
    }
    uint32_t row = scene::runtime::kUseMeshMaterial;
    if (material) {
        const MaterialRecord* materialRecord = materialTable_.tryGet(*material);
        if (materialRecord == nullptr) {
            assert(false && "scene: stale material handle passed to spawn");
            return {};
        }
        row = materialRecord->row;
    }
    const scene::runtime::InstanceHandle instance = core_.spawn({.group = record->group,
                                                                 .material = row,
                                                                 .world = world,
                                                                 .radiusScale = worldRadiusScale(world),
                                                                 .teleport = teleport});
    instanceShaderIds_.erase(instance.index);
    const auto skinIt = groupSkins_.find(record->group);
    if (skinIt != groupSkins_.end()) {
        SkinInstance reg;
        reg.asset = skinIt->second.asset;
        reg.instance = instance;
        reg.slot = instance.index;
        reg.skin = skinIt->second.skin;
        reg.assetGroup = skinIt->second.assetGroup;
        reg.group = record->group;
        reg.bindWorld = skinIt->second.bindWorld;
        reg.invBindWorld = glm::inverse(reg.bindWorld);
        reg.state = defaultAnimState();
        registerSkinInstance(reg);
    } else if (instance.index < entitySkinsCpu_.size()) {
        entitySkinsCpu_[instance.index] = INVALID_SKIN;
    }
    if (skinIt == groupSkins_.end()) {
        if (const auto groupIt = groupAssets_.find(record->group); groupIt != groupAssets_.end()) {
            const scene::runtime::SceneAsset* assetPtr = assets_.tryGet(groupIt->second.asset);
            const uint32_t node = groupIt->second.node;
            if (assetPtr != nullptr && node != kNoNode) {
                bool affected = false;
                for (uint32_t clip = 0;
                     clip < assetPtr->cpu.animations.size() && !affected; ++clip) {
                    const std::vector<uint32_t> nodes = affectedNodes(assetPtr->cpu, clip);
                    affected = std::binary_search(nodes.begin(), nodes.end(), node);
                }
                if (affected) {
                    animEntities_.push_back({.asset = groupIt->second.asset,
                                             .instance = instance,
                                             .node = node,
                                             .assetGroup = groupIt->second.assetGroup,
                                             .group = record->group,
                                             .state = defaultAnimState()});
                }
            }
        }
    }
    if (collection_ != nullptr) {
        const InstanceSource src = collection_->instanceSource();
        const size_t base = static_cast<size_t>(record->group) * MAX_LODS;
        if (base < src.meshes.size() && src.meshes[base].morph_count != 0) {
            const auto groupIt = groupAssets_.find(record->group);
            MorphEntity entry;
            entry.instance = instance;
            entry.slot = instance.index;
            entry.assetGroup = groupIt != groupAssets_.end() ? groupIt->second.assetGroup : 0;
            entry.asset = groupIt != groupAssets_.end() ? groupIt->second.asset : scene::runtime::AssetHandle{};
            entry.group = record->group;
            entry.state = defaultAnimState();
            if (entry.asset.index != scene::runtime::kInvalidIndex) {
                morphEntities_.push_back(entry);
            }
        }
    }
    return instance;
}

void SceneRuntime::despawn(const scene::runtime::InstanceHandle handle) {
    std::erase_if(skinInstances_, [&](const SkinInstance& reg) {
        return reg.instance.index == handle.index && reg.instance.generation == handle.generation;
    });
    std::erase_if(morphEntities_, [&](const MorphEntity& entry) {
        return entry.instance.index == handle.index && entry.instance.generation == handle.generation;
    });
    std::erase_if(animEntities_, [&](const AnimEntity& entry) {
        return entry.instance.index == handle.index && entry.instance.generation == handle.generation;
    });
    skinBySlot_.erase(handle.index);
    nodeBySlot_.erase(handle.index);
    assetGroupBySlot_.erase(handle.index);
    sceneBySlot_.erase(handle.index);
    if (handle.index < entitySkinsCpu_.size()) {
        entitySkinsCpu_[handle.index] = INVALID_SKIN;
    }
    instanceShaderIds_.erase(handle.index);
    core_.despawn(handle);
}

auto SceneRuntime::defaultAnimState() const -> AnimState {
    return {.clip = lastSettings_.animateClip,
            .clip2 = lastSettings_.animateClip2,
            .blend = lastSettings_.animateBlend,
            .timeOffset = 0.0F,
            .speed = lastSettings_.animateSpeed,
            .mode = lastSettings_.animateMode,
            .rootMotion = lastSettings_.animateRootMotion,
            .rootNode = kNoNode};
}

auto SceneRuntime::instanceRootMotionOffset(const scene::runtime::InstanceHandle handle) const -> glm::vec3 {
    for (const SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            const auto it = rootMotionBySlot_.find(reg.slot);
            return it != rootMotionBySlot_.end() ? it->second : glm::vec3{0.0F};
        }
    }
    for (const AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            const auto it = rootMotionBySlot_.find(entry.instance.index);
            return it != rootMotionBySlot_.end() ? it->second : glm::vec3{0.0F};
        }
    }
    return glm::vec3{0.0F};
}

void SceneRuntime::setInstanceAnimation(const scene::runtime::InstanceHandle handle, const AnimState& state) {
    const auto apply = [&state](AnimState& targetState, AnimPlayback& playback) {
        targetState = state;
        playback.localTime = state.timeOffset;
        playback.playing = true;
        playback.hasClip = true;
    };
    for (AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.state, entry.playback);
        }
    }
    for (SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            apply(reg.state, reg.playback);
        }
    }
    for (MorphEntity& entry : morphEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.state, entry.playback);
        }
    }
    skinPaletteFilled_ = false;
}

auto SceneRuntime::assetForInstance(const scene::runtime::InstanceHandle handle) const
    -> const scene::runtime::SceneAsset* {
    for (const AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            return assets_.tryGet(entry.asset);
        }
    }
    for (const SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            return assets_.tryGet(reg.asset);
        }
    }
    for (const MorphEntity& entry : morphEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            return assets_.tryGet(entry.asset);
        }
    }
    return nullptr;
}

auto SceneRuntime::instanceClipCount(const scene::runtime::InstanceHandle handle) const -> uint32_t {
    const scene::runtime::SceneAsset* asset = assetForInstance(handle);
    return asset != nullptr ? static_cast<uint32_t>(asset->cpu.animations.size()) : 0U;
}

auto SceneRuntime::instanceClipName(const scene::runtime::InstanceHandle handle, const uint32_t clip) const
    -> std::string {
    const scene::runtime::SceneAsset* asset = assetForInstance(handle);
    if (asset == nullptr || clip >= asset->cpu.animations.size()) {
        return {};
    }
    return asset->cpu.animations[clip].name;
}

auto SceneRuntime::instanceClipDuration(const scene::runtime::InstanceHandle handle, const uint32_t clip) const
    -> float {
    const scene::runtime::SceneAsset* asset = assetForInstance(handle);
    if (asset == nullptr || clip >= asset->cpu.animations.size()) {
        return 0.0F;
    }
    return asset->cpu.animations[clip].duration;
}

auto SceneRuntime::instanceClipIndex(const scene::runtime::InstanceHandle handle,
                                     const std::string_view name) const -> int32_t {
    const uint32_t count = instanceClipCount(handle);
    for (uint32_t clip = 0; clip < count; ++clip) {
        if (instanceClipName(handle, clip) == name) {
            return static_cast<int32_t>(clip);
        }
    }
    return -1;
}

auto SceneRuntime::playAnimation(const scene::runtime::InstanceHandle handle, const uint32_t clip,
                                 const AnimMode mode, const float speed) -> bool {
    if (clip >= instanceClipCount(handle)) {
        return false;
    }
    const auto apply = [clip, mode, speed](AnimState& state, AnimPlayback& playback) {
        state.clip = clip;
        state.clip2 = -1;
        state.blend = 0.0F;
        state.timeOffset = 0.0F;
        state.speed = speed;
        state.mode = mode;
        playback.localTime = 0.0F;
        playback.playing = true;
        playback.hasClip = true;
    };
    bool applied = false;
    for (AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.state, entry.playback);
            applied = true;
        }
    }
    for (SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            apply(reg.state, reg.playback);
            applied = true;
        }
    }
    for (MorphEntity& entry : morphEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.state, entry.playback);
            applied = true;
        }
    }
    if (applied) {
        skinPaletteFilled_ = false;
    }
    return applied;
}

auto SceneRuntime::playAnimation(const scene::runtime::InstanceHandle handle, const std::string_view clipName,
                                 const AnimMode mode, const float speed) -> bool {
    const int32_t clip = instanceClipIndex(handle, clipName);
    if (clip < 0) {
        return false;
    }
    return playAnimation(handle, static_cast<uint32_t>(clip), mode, speed);
}

void SceneRuntime::pauseAnimation(const scene::runtime::InstanceHandle handle) {
    const auto apply = [](AnimPlayback& playback) { playback.playing = false; };
    for (AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.playback);
        }
    }
    for (SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            apply(reg.playback);
        }
    }
    for (MorphEntity& entry : morphEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.playback);
        }
    }
}

void SceneRuntime::resumeAnimation(const scene::runtime::InstanceHandle handle) {
    const auto apply = [](AnimPlayback& playback) {
        if (playback.hasClip) {
            playback.playing = true;
        }
    };
    for (AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.playback);
        }
    }
    for (SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            apply(reg.playback);
        }
    }
    for (MorphEntity& entry : morphEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.playback);
        }
    }
}

void SceneRuntime::stopAnimation(const scene::runtime::InstanceHandle handle) {
    const auto apply = [](AnimPlayback& playback) {
        playback.playing = false;
        playback.hasClip = false;
        playback.localTime = 0.0F;
    };
    for (AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.playback);
        }
    }
    for (SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            apply(reg.playback);
        }
    }
    for (MorphEntity& entry : morphEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.playback);
        }
    }
    skinPaletteFilled_ = false;
}

void SceneRuntime::seekAnimation(const scene::runtime::InstanceHandle handle, const float seconds) {
    const float clamped = std::max(seconds, 0.0F);
    const auto apply = [clamped](AnimPlayback& playback) { playback.localTime = clamped; };
    for (AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.playback);
        }
    }
    for (SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            apply(reg.playback);
        }
    }
    for (MorphEntity& entry : morphEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.playback);
        }
    }
    skinPaletteFilled_ = false;
}

void SceneRuntime::setAnimationSpeed(const scene::runtime::InstanceHandle handle, const float speed) {
    if (!std::isfinite(speed)) {
        return;
    }
    const auto apply = [speed](AnimState& state) { state.speed = speed; };
    for (AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.state);
        }
    }
    for (SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            apply(reg.state);
        }
    }
    for (MorphEntity& entry : morphEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.state);
        }
    }
}

auto SceneRuntime::setAnimationBlend(const scene::runtime::InstanceHandle handle, const uint32_t clip,
                                     const float weight) -> bool {
    if (clip >= instanceClipCount(handle)) {
        return false;
    }
    const float clamped = std::clamp(weight, 0.0F, 1.0F);
    const auto apply = [clip, clamped](AnimState& state) {
        state.clip2 = static_cast<int32_t>(clip);
        state.blend = clamped;
    };
    bool applied = false;
    for (AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.state);
            applied = true;
        }
    }
    for (SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            apply(reg.state);
            applied = true;
        }
    }
    for (MorphEntity& entry : morphEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.state);
            applied = true;
        }
    }
    if (applied) {
        skinPaletteFilled_ = false;
    }
    return applied;
}

auto SceneRuntime::setAnimationBlend(const scene::runtime::InstanceHandle handle, const std::string_view clipName,
                                     const float weight) -> bool {
    const int32_t clip = instanceClipIndex(handle, clipName);
    if (clip < 0) {
        return false;
    }
    return setAnimationBlend(handle, static_cast<uint32_t>(clip), weight);
}

void SceneRuntime::setAnimationRootMotion(const scene::runtime::InstanceHandle handle, const float factor) {
    const auto apply = [factor](AnimState& state) { state.rootMotion = factor; };
    for (AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.state);
        }
    }
    for (SkinInstance& reg : skinInstances_) {
        if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
            apply(reg.state);
        }
    }
    for (MorphEntity& entry : morphEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            apply(entry.state);
        }
    }
}

auto SceneRuntime::instanceAnimationState(const scene::runtime::InstanceHandle handle) const
    -> std::optional<InstanceAnimationState> {
    const AnimState* foundState = nullptr;
    const AnimPlayback* foundPlayback = nullptr;
    scene::runtime::AssetHandle foundAsset{};
    for (const AnimEntity& entry : animEntities_) {
        if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
            foundState = &entry.state;
            foundPlayback = &entry.playback;
            foundAsset = entry.asset;
            break;
        }
    }
    if (foundState == nullptr) {
        for (const SkinInstance& reg : skinInstances_) {
            if (reg.instance.index == handle.index && reg.instance.generation == handle.generation) {
                foundState = &reg.state;
                foundPlayback = &reg.playback;
                foundAsset = reg.asset;
                break;
            }
        }
    }
    if (foundState == nullptr) {
        for (const MorphEntity& entry : morphEntities_) {
            if (entry.instance.index == handle.index && entry.instance.generation == handle.generation) {
                foundState = &entry.state;
                foundPlayback = &entry.playback;
                foundAsset = entry.asset;
                break;
            }
        }
    }
    if (foundState == nullptr || foundPlayback == nullptr) {
        return std::nullopt;
    }
    InstanceAnimationState result{};
    result.hasClip = foundPlayback->hasClip;
    result.playing = foundPlayback->hasClip && foundPlayback->playing;
    result.clip = foundState->clip;
    result.clip2 = foundState->clip2;
    result.blend = foundState->blend;
    result.speed = foundState->speed;
    result.mode = foundState->mode;
    result.rootMotion = foundState->rootMotion;
    result.time = foundPlayback->localTime;
    if (foundPlayback->hasClip) {
        if (const scene::runtime::SceneAsset* asset = assets_.tryGet(foundAsset);
            asset != nullptr && foundState->clip < asset->cpu.animations.size()) {
            result.duration = asset->cpu.animations[foundState->clip].duration;
        }
    }
    result.normalizedTime = result.duration > 0.0F ? result.time / result.duration : 0.0F;
    result.finished = foundPlayback->hasClip && foundState->mode == AnimMode::Once && result.duration > 0.0F &&
                      result.time >= result.duration;
    return result;
}

void SceneRuntime::setTransform(const scene::runtime::InstanceHandle handle, const glm::mat4& world,
                                const bool teleport) {
    core_.setTransform(handle, world, teleport);
}

void SceneRuntime::setMaterial(const scene::runtime::InstanceHandle handle,
                               const scene::runtime::MaterialHandle material) {
    const MaterialRecord* record = materialTable_.tryGet(material);
    if (record == nullptr) {
        assert(false && "scene: stale material handle passed to setMaterial");
        return;
    }
    core_.setMaterial(handle, record->row);
}

void SceneRuntime::setVisible(const scene::runtime::InstanceHandle handle, const bool visible) {
    core_.setVisible(handle, visible);
}

void SceneRuntime::setCastShadows(const scene::runtime::InstanceHandle handle, const bool castShadows) {
    core_.setCastShadows(handle, castShadows);
}

auto SceneRuntime::addLight(const GpuLight& light) -> scene::runtime::LightHandle {
    return core_.addLight(light);
}

void SceneRuntime::updateLight(const scene::runtime::LightHandle handle, const GpuLight& light) {
    core_.updateLight(handle, light);
}

void SceneRuntime::removeLight(const scene::runtime::LightHandle handle) {
    core_.removeLight(handle);
}

auto SceneRuntime::addFogVolume(const FogVolume& volume) -> uint32_t {
    for (uint32_t i = 0; i < static_cast<uint32_t>(fogVolumes_.size()); ++i) {
        if (fogVolumeAlive_[i] == 0U) {
            fogVolumes_[i] = volume;
            fogVolumeAlive_[i] = 1U;
            return i;
        }
    }
    const auto idx = static_cast<uint32_t>(fogVolumes_.size());
    if (idx >= MAX_FOG_VOLUMES) {
        return UINT32_MAX;
    }
    fogVolumes_.push_back(volume);
    fogVolumeAlive_.push_back(1U);
    return idx;
}

void SceneRuntime::updateFogVolume(const uint32_t handle, const FogVolume& volume) {
    if (handle < fogVolumes_.size() && fogVolumeAlive_[handle] != 0U) {
        fogVolumes_[handle] = volume;
    }
}

void SceneRuntime::removeFogVolume(const uint32_t handle) {
    if (handle < fogVolumes_.size()) {
        fogVolumeAlive_[handle] = 0U;
        fogVolumes_[handle] = {};
    }
}

void SceneRuntime::clearFogVolumes() {
    fogVolumes_.clear();
    fogVolumeAlive_.clear();
}

auto SceneRuntime::fogVolumes() const -> std::span<const FogVolume> {
    return fogVolumes_;
}

void SceneRuntime::setSun(const EnvironmentValues& values) {
    setEnvironment(values);
}

void SceneRuntime::setEnvironment(const EnvironmentValues& values) {
    if (values.sunElevation) {
        environment_.sunElevation = values.sunElevation;
    }
    if (values.sunAzimuth) {
        environment_.sunAzimuth = values.sunAzimuth;
    }
    if (values.ambient) {
        environment_.ambient = values.ambient;
    }
    if (values.exposure) {
        environment_.exposure = values.exposure;
    }
}

void SceneRuntime::applyEnvironment(SunSettings& sun) const {
    if (environment_.sunElevation) {
        sun.elevation = *environment_.sunElevation;
    }
    if (environment_.sunAzimuth) {
        sun.azimuth = *environment_.sunAzimuth;
    }
    if (environment_.ambient) {
        sun.ambient = *environment_.ambient;
    }
    if (environment_.exposure) {
        sun.exposure = *environment_.exposure;
    }
}

void SceneRuntime::beginFrame(const uint32_t frameSlot, const uint64_t frameIndex, const float dt) {
    frameSlot_ = frameSlot;
    frameIndex_ = frameIndex;
    resources_.setFrameSlot(frameSlot);
    collectRetired(frameIndex);
    if (collection_ != nullptr) {
        collection_->beginFrame(frameIndex);
    }
    core_.apply(frameIndex);
    const bool instancesDirty = core_.instancesDirty();
    const bool lightsDirty = core_.lightsDirty();
    std::vector<uint32_t> displacedSlots;
    if (shaderSystem_ != nullptr) {
        for (const auto& [slot, id] : instanceShaderIds_) {
            if (shaderSystem_->materialProgramHasVertex(id >> 8)) {
                displacedSlots.push_back(slot);
            }
        }
    }
    if (rt_ != nullptr && rt_->hasTlas()) {
        rt_->setDisplaceSlots(displacedSlots);
        if (!skinInstances_.empty() || !morphEntities_.empty() || !displacedSlots.empty()) {
            rt_->prepareDynamicBlas(instanceSource());
        }
    }
    drainAssets(false);
    if (assetsDirty_) {
        assetsDirty_ = false;
        (void)rebuildFromAssets();
    }
    if (!animEntities_.empty() || !skinInstances_.empty() || !morphEntities_.empty() || !animLights_.empty()) {
        if (lastSettings_.animate) {
            updateAnimation(dt);
        } else if (!skinPaletteFilled_) {
            updateAnimation(0.0F);
        }
    }
    if (rt_ != nullptr && rt_->hasTlas() && collection_ != nullptr &&
        (!skinInstances_.empty() || !morphEntities_.empty() || !displacedSlots.empty())) {
        const InstanceSource src = collection_->instanceSource();
        std::vector<SkinJob> jobs;
        std::vector<SkinJob> displaceJobs;
        const auto addJob = [&](std::vector<SkinJob>& list, uint32_t slot, uint32_t group) {
            const size_t base = static_cast<size_t>(group) * MAX_LODS;
            if (base >= src.meshes.size() || src.meshes[base].vertex_count == 0) {
                return;
            }
            const DeviceRef<float3> vertsRef = rt_->skinVertsRefFor(slot);
            if (!vertsRef) {
                return;
            }
            for (const SkinJob& existing : list) {
                if (existing.entity_index == slot) {
                    return;
                }
            }
            list.push_back({.verts = vertsRef,
                            .entity_index = slot,
                            .mesh_index = static_cast<uint32_t>(base),
                            .vertex_count = src.meshes[base].vertex_count,
                            .pad0 = 0});
        };
        const auto isDisplaced = [&](uint32_t slot) {
            return std::find(displacedSlots.begin(), displacedSlots.end(), slot) != displacedSlots.end();
        };
        for (const SkinInstance& reg : skinInstances_) {
            if (!isDisplaced(reg.slot)) {
                addJob(jobs, reg.slot, reg.group);
            }
        }
        for (const MorphEntity& entry : morphEntities_) {
            if (!isDisplaced(entry.slot)) {
                addJob(jobs, entry.slot, entry.group);
            }
        }
        for (const uint32_t slot : displacedSlots) {
            if (const scene::runtime::InstanceRecord* record = core_.instanceTable().liveAt(slot);
                record != nullptr) {
                addJob(displaceJobs, slot, record->group);
            }
        }
        rt_->setSkinJobs(jobs);
        rt_->setDisplaceJobs(displaceJobs);
    }

    const bool anyInstancesDirty = instancesDirty || core_.instancesDirty() || instanceShaderDirty_;
    core_.packIfDirty();
    if (ctx_ == nullptr) {
        return;
    }
    if (anyInstancesDirty) {
        ensureInstanceCapacity(static_cast<uint32_t>(core_.instanceTable().capacity()));
        uploadInstanceArrays();
        instanceShaderDirty_ = false;
    }
    if (lightsDirty && lights_ != nullptr) {
        lights_->upload(*ctx_, core_.packedLights());
    }
    if (rt_ != nullptr && rt_->hasTlas()) {
        rt_->prepareTlas(instanceSource(), frameSlot, frameIndex);
        bindless_->setTlas(frameSlot, rt_->tlas(frameSlot));
        if (rt_->tlasRegistryDirty()) {
            registerSceneResources();
            rt_->clearTlasRegistryDirty();
        }
    }
}

void SceneRuntime::initRuntimeFromCollection() {
    core_.reset();
    meshTable_.clear();
    materialTable_.clear();
    animEntities_.clear();
    skinInstances_.clear();
    morphEntities_.clear();
    animLights_.clear();
    groupSkins_.clear();
    groupAssets_.clear();
    skinBySlot_.clear();
    nodeBySlot_.clear();
    assetGroupBySlot_.clear();
    sceneBySlot_.clear();
    morphWeightsCpu_.clear();
    entityBoundsCpu_.clear();
    morphStride_ = 0;
    entitySkinsCpu_.clear();
    instanceShaderIds_.clear();
    instanceShaderDirty_ = false;
    materialShaders_ = {};
    materialShaderIds_.clear();
    jointMatricesCpu_.clear();
    jointMatrices_ = {};
    jointCapacity_ = 0;
    jointUsed_ = 0;
    skinPaletteFilled_ = false;
    if (collection_ == nullptr) {
        instanceCapacity_ = 0;
        return;
    }
    const InstanceSource source = collection_->instanceSource();
    for (uint32_t g = 0; g < static_cast<uint32_t>(source.lodCounts.size()); ++g) {
        (void)meshTable_.emplace(MeshRecord{.group = g});
    }
    for (uint32_t m = 0; m < static_cast<uint32_t>(source.materials.size()); ++m) {
        (void)materialTable_.emplace(MaterialRecord{.row = m});
    }
    materialShaderIds_.assign(std::max<size_t>(1, source.materials.size()), 0U);
    if (ctx_ != nullptr) {
        materialShaders_ = createBuffer(*ctx_, sizeof(uint32_t) * materialShaderIds_.size(),
                                        gfx::BufferUsage::Storage, MemKind::HostSequential);
        if (materialShaders_.mapped != nullptr) {
            std::memcpy(materialShaders_.mapped, materialShaderIds_.data(),
                        sizeof(uint32_t) * materialShaderIds_.size());
            flushBuffer(*ctx_, materialShaders_, 0, gfx::DeviceSize{sizeof(uint32_t) * materialShaderIds_.size()});
        }
        registerHeapBuffer(bindless_, BufferHeapKind::Uint, materialShaders_, materialShadersSlot_);
    }
    {
        std::vector<scene::runtime::AssetHandle> assetByScene(collection_->sceneCount());
        std::unordered_map<uint64_t, std::vector<char>> affectedByAsset;
        for (uint32_t i = 0; i < assets_.capacity(); ++i) {
            const scene::runtime::SceneAsset* asset = assets_.liveAt(i);
            if (asset == nullptr || asset->sceneIndex < 0 ||
                static_cast<size_t>(asset->sceneIndex) >= assetByScene.size()) {
                continue;
            }
            const scene::runtime::AssetHandle handle = assets_.handleAt(i);
            assetByScene[static_cast<size_t>(asset->sceneIndex)] = handle;
            for (const CpuMeshGroup& group : asset->cpu.meshGroups) {
                morphStride_ = std::max(morphStride_, static_cast<uint32_t>(group.mesh.morphPositions.size()));
            }
            std::vector<char> affected(asset->cpu.nodes.size(), 0);
            for (uint32_t clip = 0; clip < asset->cpu.animations.size(); ++clip) {
                for (const uint32_t node : affectedNodes(asset->cpu, clip)) {
                    if (node < affected.size()) {
                        affected[node] = 1;
                    }
                }
            }
            affectedByAsset[(static_cast<uint64_t>(handle.index) << 32U) | handle.generation] = std::move(affected);
        }
        for (size_t e = 0; e < source.entityGroups.size(); ++e) {
            scene::runtime::InstanceRecord record;
            record.group = source.entityGroups[e];
            record.world = source.entityWorld[e];
            record.prevWorld = record.world;
            record.radiusScale =
                e < source.entityRadiusScale.size() ? source.entityRadiusScale[e] : worldRadiusScale(record.world);
            record.visible = true;
            record.castShadows = true;
            const uint32_t sceneIndex = e < source.entityScenes.size() ? source.entityScenes[e] : 0;
            const scene::runtime::AssetHandle asset =
                sceneIndex < assetByScene.size() ? assetByScene[sceneIndex] : scene::runtime::AssetHandle{};
            const int32_t skin = e < source.entitySkins.size() ? source.entitySkins[e] : kNoSkin;
            const uint32_t node = e < source.entityNodes.size() ? source.entityNodes[e] : kNoNode;
            const size_t meshBase = static_cast<size_t>(record.group) * MAX_LODS;
            const bool hasAsset = asset.index != scene::runtime::kInvalidIndex;
            const uint32_t assetGroup = e < source.entityAssetGroups.size() ? source.entityAssetGroups[e] : 0;
            if (hasAsset) {
                groupAssets_.emplace(record.group, GroupSkin{.asset = asset,
                                                              .skin = skin >= 0 ? static_cast<uint32_t>(skin) : 0,
                                                              .assetGroup = assetGroup,
                                                              .node = node,
                                                              .bindWorld = record.world});
            }
            const bool meshSkinned =
                meshBase < source.meshes.size() && source.meshes[meshBase].joints.slot != 0xFFFFFFFFU;
            if (hasAsset && skin >= 0 && meshSkinned) {
                groupSkins_.emplace(record.group, GroupSkin{.asset = asset,
                                                             .skin = static_cast<uint32_t>(skin),
                                                             .assetGroup = assetGroup,
                                                             .node = node,
                                                             .bindWorld = record.world});
            }
            if (!lastSettings_.spawnLoadedInstances) {
                continue;
            }
            const scene::runtime::InstanceHandle instance = core_.insertLoadedInstance(record);
            nodeBySlot_[instance.index] = node;
            assetGroupBySlot_[instance.index] = assetGroup;
            sceneBySlot_[instance.index] = sceneIndex;
            if (hasAsset && skin >= 0 && meshSkinned) {
                SkinInstance reg;
                reg.asset = asset;
                reg.instance = instance;
                reg.slot = instance.index;
                reg.skin = static_cast<uint32_t>(skin);
                reg.assetGroup = assetGroup;
                reg.group = record.group;
                reg.bindWorld = record.world;
                reg.invBindWorld = glm::inverse(record.world);
                reg.state = defaultAnimState();
                registerSkinInstance(reg);
            } else if (hasAsset && node != kNoNode) {
                const uint64_t key = (static_cast<uint64_t>(asset.index) << 32U) | asset.generation;
                const auto it = affectedByAsset.find(key);
                if (it != affectedByAsset.end() && node < it->second.size() && it->second[node] != 0) {
                    animEntities_.push_back({.asset = asset,
                                             .instance = instance,
                                             .node = node,
                                             .assetGroup = assetGroup,
                                             .group = record.group,
                                             .state = defaultAnimState()});
                }
            }
            if (hasAsset && meshBase < source.meshes.size() && source.meshes[meshBase].morph_count != 0) {
                morphEntities_.push_back({.asset = asset,
                                          .instance = instance,
                                          .slot = instance.index,
                                          .node = node,
                                          .assetGroup = assetGroup,
                                          .group = record.group,
                                          .state = defaultAnimState()});
            }
        }
    }
    entityTransforms_ = {};
    entityMeshGroups_ = {};
    entityPrevTransforms_ = {};
    instanceMaterials_ = {};
    instanceFlags_ = {};
    entitySkins_ = {};
    entityBounds_ = {};
    morphWeights_ = {};
    registerHeapBuffer(bindless_, BufferHeapKind::Transform3x4, entityTransforms_, entityTransformsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, entityMeshGroups_, entityMeshGroupsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Transform3x4, entityPrevTransforms_, entityPrevTransformsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, instanceFlags_, instanceFlagsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, entitySkins_, entitySkinsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Float4, entityBounds_, entityBoundsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Float, morphWeights_, morphWeightsSlot_);
    instanceRing_.clear();
    instanceCapacity_ = 0;
    ensureInstanceCapacity(std::max<uint32_t>(1, static_cast<uint32_t>(core_.instanceTable().capacity())));
    uploadInstanceArrays();
    core_.packIfDirty();
}

void SceneRuntime::ensureInstanceCapacity(const uint32_t needed) {
    if (needed <= instanceCapacity_) {
        return;
    }
    const uint32_t capacity = nextPow2(std::max(needed, 1U));
    if (ctx_ != nullptr) {
        retireBuffer(std::move(entityTransforms_));
        retireBuffer(std::move(entityMeshGroups_));
        retireBuffer(std::move(entityPrevTransforms_));
        retireBuffer(std::move(instanceMaterials_));
        retireBuffer(std::move(instanceFlags_));
        retireBuffer(std::move(entitySkins_));
        retireBuffer(std::move(entityBounds_));
        retireBuffer(std::move(morphWeights_));
        for (Buffer& buffer : instanceRing_) {
            retireBuffer(std::move(buffer));
        }
        instanceRing_.clear();
    }
    entityTransformsCpu_.resize(capacity);
    entityMeshGroupsCpu_.resize(capacity);
    entityPrevTransformsCpu_.resize(capacity);
    instanceMaterialsCpu_.resize(capacity);
    instanceFlagsCpu_.resize(capacity);
    entitySkinsCpu_.resize(capacity, INVALID_SKIN);
    entityBoundsCpu_.resize(capacity, float4{0.0F, 0.0F, 0.0F, 0.0F});
    morphWeightsCpu_.resize(static_cast<size_t>(capacity) * std::max(morphStride_, 1U) * 2, 0.0F);
    if (ctx_ != nullptr) {
        entityTransforms_ = createBuffer(*ctx_, sizeof(Transform3x4) * capacity,
                                         gfx::BufferUsage::Storage, MemKind::HostSequential);
        entityMeshGroups_ = createBuffer(*ctx_, sizeof(uint32_t) * capacity, gfx::BufferUsage::Storage,
                                         MemKind::HostSequential);
        entityPrevTransforms_ = createBuffer(*ctx_, sizeof(Transform3x4) * capacity,
                                             gfx::BufferUsage::Storage, MemKind::HostSequential);
        instanceMaterials_ = createBuffer(*ctx_, sizeof(uint32_t) * capacity, gfx::BufferUsage::Storage,
                                          MemKind::HostSequential);
        registerHeapBuffer(bindless_, BufferHeapKind::Uint, instanceMaterials_, instanceMaterialsSlot_);
        instanceFlags_ = createBuffer(*ctx_, sizeof(uint32_t) * capacity, gfx::BufferUsage::Storage,
                                      MemKind::HostSequential);
        entitySkins_ = createBuffer(*ctx_, sizeof(uint32_t) * capacity, gfx::BufferUsage::Storage,
                                    MemKind::HostSequential);
        entityBounds_ = createBuffer(*ctx_, sizeof(float4) * capacity, gfx::BufferUsage::Storage,
                                     MemKind::HostSequential);
        morphWeights_ = createBuffer(*ctx_, sizeof(float) * capacity * std::max(morphStride_, 1U) * 2,
                                     gfx::BufferUsage::Storage, MemKind::HostSequential);
        registerHeapBuffer(bindless_, BufferHeapKind::Transform3x4, entityTransforms_, entityTransformsSlot_);
        registerHeapBuffer(bindless_, BufferHeapKind::Uint, entityMeshGroups_, entityMeshGroupsSlot_);
        registerHeapBuffer(bindless_, BufferHeapKind::Transform3x4, entityPrevTransforms_, entityPrevTransformsSlot_);
        registerHeapBuffer(bindless_, BufferHeapKind::Uint, instanceFlags_, instanceFlagsSlot_);
        registerHeapBuffer(bindless_, BufferHeapKind::Uint, entitySkins_, entitySkinsSlot_);
        registerHeapBuffer(bindless_, BufferHeapKind::Float4, entityBounds_, entityBoundsSlot_);
        registerHeapBuffer(bindless_, BufferHeapKind::Float, morphWeights_, morphWeightsSlot_);
        instanceRing_.resize(kFramesInFlight);
        for (Buffer& buffer : instanceRing_) {
            buffer = createBuffer(*ctx_, kInstanceHeadBytes + (gfx::DeviceSize{capacity} * sizeof(MeshInstance)),
                                  gfx::BufferUsage::Storage, MemKind::HostSequential);
        }
        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            registerHeapBuffer(bindless_, BufferHeapKind::MeshInstancesHead, instanceRing_[i], instanceHeadSlots_[i]);
            registerHeapBuffer(bindless_, BufferHeapKind::MeshInstance, instanceRing_[i], instanceSlots_[i],
                               kInstanceHeadBytes);
        }
    }
    instanceCapacity_ = capacity;
    if (ctx_ != nullptr) {
        registerInstanceResources();
    }
}

void SceneRuntime::uploadInstanceArrays() {
    if (ctx_ == nullptr || instanceCapacity_ == 0) {
        return;
    }
    const uint32_t materialCount = collection_ != nullptr ? collection_->counts().materials : 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(core_.instanceTable().capacity()) && i < instanceCapacity_; ++i) {
        const scene::runtime::InstanceRecord* record = core_.instanceTable().liveAt(i);
        if (record == nullptr) {
            continue;
        }
        entityTransformsCpu_[i] = toTransform3x4(record->world);
        entityPrevTransformsCpu_[i] = toTransform3x4(record->prevWorld);
        entityMeshGroupsCpu_[i] = record->group;
        instanceMaterialsCpu_[i] =
            record->material < materialCount ? record->material : MESH_INSTANCE_MATERIAL_USE_MESH;
        uint32_t flags = 0;
        if (record->moved) {
            flags |= MESH_INSTANCE_FLAG_MOVED;
        }
        if (record->teleport) {
            flags |= MESH_INSTANCE_FLAG_TELEPORT;
        }
        if (const auto shaderIt = instanceShaderIds_.find(i); shaderIt != instanceShaderIds_.end()) {
            flags |= (shaderIt->second & 0xFFFFU) << 16U;
        }
        instanceFlagsCpu_[i] = flags;
    }
    const gfx::DeviceSize transformBytes = sizeof(Transform3x4) * instanceCapacity_;
    const gfx::DeviceSize elementBytes = sizeof(uint32_t) * instanceCapacity_;
    std::memcpy(entityTransforms_.mapped, entityTransformsCpu_.data(), static_cast<size_t>(transformBytes));
    std::memcpy(entityPrevTransforms_.mapped, entityPrevTransformsCpu_.data(), static_cast<size_t>(transformBytes));
    std::memcpy(entityMeshGroups_.mapped, entityMeshGroupsCpu_.data(), static_cast<size_t>(elementBytes));
    std::memcpy(instanceMaterials_.mapped, instanceMaterialsCpu_.data(), static_cast<size_t>(elementBytes));
    std::memcpy(instanceFlags_.mapped, instanceFlagsCpu_.data(), static_cast<size_t>(elementBytes));
    flushBuffer(*ctx_, entityTransforms_, 0, transformBytes);
    flushBuffer(*ctx_, entityPrevTransforms_, 0, transformBytes);
    flushBuffer(*ctx_, entityMeshGroups_, 0, elementBytes);
    flushBuffer(*ctx_, instanceMaterials_, 0, elementBytes);
    flushBuffer(*ctx_, instanceFlags_, 0, elementBytes);
}

void SceneRuntime::ensureJointCapacity(const uint32_t needed) {
    if (needed <= jointCapacity_) {
        return;
    }
    const uint32_t capacity = nextPow2(std::max(needed, 1U));
    jointMatricesCpu_.resize(static_cast<size_t>(capacity) * 2);
    jointCapacity_ = capacity;
    if (ctx_ == nullptr) {
        return;
    }
    retireBuffer(std::move(jointMatrices_));
    jointMatrices_ = createBuffer(*ctx_, sizeof(Transform3x4) * capacity * 2, gfx::BufferUsage::Storage,
                                  MemKind::HostSequential);
    registerHeapBuffer(bindless_, BufferHeapKind::Transform3x4, jointMatrices_, jointMatricesSlot_);
    registerInstanceResources();
}

void SceneRuntime::registerSkinInstance(const SkinInstance& reg) {
    const scene::runtime::SceneAsset* asset = assets_.tryGet(reg.asset);
    if (asset == nullptr || reg.skin >= asset->cpu.skins.size()) {
        return;
    }
    const CpuSkin& skin = asset->cpu.skins[reg.skin];
    const uint32_t jointCount = static_cast<uint32_t>(skin.joints.size());
    if (jointCount == 0) {
        return;
    }
    ensureJointCapacity(jointUsed_ + jointCount);
    SkinInstance copy = reg;
    copy.paletteBase = jointUsed_;
    copy.jointCount = jointCount;
    jointUsed_ += jointCount;
    if (copy.slot >= entitySkinsCpu_.size()) {
        entitySkinsCpu_.resize(static_cast<size_t>(copy.slot) + 1, INVALID_SKIN);
    }
    entitySkinsCpu_[copy.slot] = copy.paletteBase;
    skinBySlot_[copy.slot] = static_cast<int32_t>(copy.skin);
    if (copy.assetGroup < asset->cpu.meshGroups.size()) {
        const MeshInput& mesh = asset->cpu.meshGroups[copy.assetGroup].mesh;
        const size_t vertCount = mesh.positions.size();
        copy.jointBindSpheres.assign(jointCount, glm::vec4{0.0F, 0.0F, 0.0F, -1.0F});
        std::vector<glm::vec3> mins(jointCount, glm::vec3{1e30F});
        std::vector<glm::vec3> maxs(jointCount, glm::vec3{-1e30F});
        const auto visitJoint = [&](const uint32_t jointIdx, const size_t v) {
            if (jointIdx >= jointCount) {
                return;
            }
            const glm::mat4 ibm =
                jointIdx < skin.inverseBindMatrices.size() ? skin.inverseBindMatrices[jointIdx] : glm::mat4{1.0F};
            const glm::vec3 p{ibm * glm::vec4{mesh.positions[v], 1.0F}};
            mins[jointIdx] = glm::min(mins[jointIdx], p);
            maxs[jointIdx] = glm::max(maxs[jointIdx], p);
        };
        for (size_t v = 0; v < vertCount; ++v) {
            if (v < mesh.joints.size()) {
                for (uint32_t k = 0; k < 4; ++k) {
                    visitJoint(mesh.joints[v][k], v);
                }
            }
            if (v < mesh.joints2.size()) {
                for (uint32_t k = 0; k < 4; ++k) {
                    visitJoint(mesh.joints2[v][k], v);
                }
            }
        }
        for (size_t j = 0; j < jointCount; ++j) {
            if (maxs[j].x >= mins[j].x) {
                const glm::vec3 center = (mins[j] + maxs[j]) * 0.5F;
                const float radius = glm::length((maxs[j] - mins[j]) * 0.5F);
                copy.jointBindSpheres[j] = {center, radius};
            }
        }
        float disp = 0.0F;
        for (const std::vector<float3>& target : mesh.morphPositions) {
            for (const float3& d : target) {
                disp = std::max(disp, glm::length(d));
            }
        }
        copy.morphMaxDisp = disp;
    }
    skinInstances_.push_back(std::move(copy));
    skinPaletteFilled_ = false;
}

void SceneRuntime::uploadSkinArrays() {
    if (ctx_ == nullptr) {
        return;
    }
    if (jointMatrices_ && jointMatrices_.mapped != nullptr && jointCapacity_ != 0 &&
        jointUsed_ != 0) {
        const gfx::DeviceSize usedBytes = sizeof(Transform3x4) * jointUsed_;
        std::memcpy(jointMatrices_.mapped, jointMatricesCpu_.data(), static_cast<size_t>(usedBytes));
        flushBuffer(*ctx_, jointMatrices_, 0, usedBytes);
        std::memcpy(static_cast<std::byte*>(jointMatrices_.mapped) + static_cast<size_t>(sizeof(Transform3x4) * jointCapacity_),
                    jointMatricesCpu_.data() + jointCapacity_, static_cast<size_t>(usedBytes));
        flushBuffer(*ctx_, jointMatrices_, sizeof(Transform3x4) * jointCapacity_, usedBytes);
    }
    if (entitySkins_ && entitySkins_.mapped != nullptr && instanceCapacity_ != 0) {
        entitySkinsCpu_.resize(instanceCapacity_, INVALID_SKIN);
        const gfx::DeviceSize bytes = sizeof(uint32_t) * instanceCapacity_;
        std::memcpy(entitySkins_.mapped, entitySkinsCpu_.data(), static_cast<size_t>(bytes));
        flushBuffer(*ctx_, entitySkins_, 0, bytes);
    }
    if (entityBounds_ && entityBounds_.mapped != nullptr && instanceCapacity_ != 0 &&
        !skinInstances_.empty()) {
        uint32_t maxSlot = 0;
        for (const SkinInstance& reg : skinInstances_) {
            maxSlot = std::max(maxSlot, reg.slot);
        }
        entityBoundsCpu_.resize(instanceCapacity_, float4{0.0F, 0.0F, 0.0F, 0.0F});
        const size_t count = std::min<size_t>(static_cast<size_t>(maxSlot) + 1, instanceCapacity_);
        const gfx::DeviceSize bytes = sizeof(float4) * count;
        std::memcpy(entityBounds_.mapped, entityBoundsCpu_.data(), static_cast<size_t>(bytes));
        flushBuffer(*ctx_, entityBounds_, 0, bytes);
    }
    if (morphWeights_ && morphWeights_.mapped != nullptr && instanceCapacity_ != 0 &&
        !morphEntities_.empty()) {
        uint32_t maxSlot = 0;
        for (const MorphEntity& entry : morphEntities_) {
            maxSlot = std::max(maxSlot, entry.slot);
        }
        const size_t stride = std::max(morphStride_, 1U);
        const size_t total = (static_cast<size_t>(std::min(maxSlot + 1, instanceCapacity_)) * stride * 2);
        morphWeightsCpu_.resize(static_cast<size_t>(instanceCapacity_) * stride * 2, 0.0F);
        const gfx::DeviceSize bytes = sizeof(float) * total;
        std::memcpy(morphWeights_.mapped, morphWeightsCpu_.data(), static_cast<size_t>(bytes));
        flushBuffer(*ctx_, morphWeights_, 0, bytes);
    }
}

void SceneRuntime::updateMorphWeights(const PoseSample& pose, const MorphEntity& entry,
                                      const scene::runtime::SceneAsset& asset) {
    if (morphStride_ == 0 || entry.slot >= instanceCapacity_) {
        return;
    }
    const size_t base = static_cast<size_t>(entry.slot) * morphStride_ * 2;
    for (size_t t = 0; t < morphStride_ && base + morphStride_ + t < morphWeightsCpu_.size(); ++t) {
        morphWeightsCpu_[base + morphStride_ + t] = morphWeightsCpu_[base + t];
    }
    std::vector<float> weights;
    if (entry.node != kNoNode && entry.node < pose.weights.size()) {
        weights = pose.weights[entry.node];
    }
    if (weights.empty() && entry.assetGroup < asset.cpu.meshGroups.size()) {
        weights = asset.cpu.meshGroups[entry.assetGroup].morphWeights;
    }
    if (weights.empty()) {
        weights.assign(morphStride_, 0.0F);
    }
    for (size_t t = 0; t < morphStride_ && t < weights.size(); ++t) {
        morphWeightsCpu_[base + t] = weights[t];
    }
}

void SceneRuntime::updateAnimation(const float dt) {
    const float step = dt > 0.0F ? std::min(dt, 0.1F) : 0.0F;
    const auto advancePlayback = [step](AnimState& state, AnimPlayback& playback) {
        if (step > 0.0F && playback.playing && playback.hasClip && std::isfinite(state.speed)) {
            playback.localTime += step * state.speed;
            if (!std::isfinite(playback.localTime)) {
                playback.localTime = 0.0F;
            }
        }
    };
    for (AnimEntity& entry : animEntities_) {
        advancePlayback(entry.state, entry.playback);
    }
    for (SkinInstance& reg : skinInstances_) {
        advancePlayback(reg.state, reg.playback);
    }
    for (MorphEntity& entry : morphEntities_) {
        advancePlayback(entry.state, entry.playback);
    }
    for (AnimLight& entry : animLights_) {
        advancePlayback(entry.state, entry.playback);
    }
    if (jointCapacity_ != 0 && jointUsed_ != 0) {
        std::memcpy(jointMatricesCpu_.data() + jointCapacity_, jointMatricesCpu_.data(),
                    static_cast<size_t>(jointUsed_) * sizeof(Transform3x4));
    }
    std::unordered_map<uint64_t, std::vector<glm::mat4>> palettes;
    const auto stateKey = [](const scene::runtime::AssetHandle handle, const AnimState& state,
                             const AnimPlayback& playback) -> uint64_t {
        uint64_t key = (static_cast<uint64_t>(handle.index) << 32U) | handle.generation;
        const auto mix = [&key](uint64_t v) { key = key * 1099511628211ULL ^ (v + 0x9e3779b97f4a7c15ULL + (key << 6U) + (key >> 2U)); };
        mix(static_cast<uint64_t>(playback.hasClip ? state.clip : 0xFFFFFFFFU));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(state.clip2 + 2)));
        uint32_t blendBits = 0;
        std::memcpy(&blendBits, &state.blend, sizeof(blendBits));
        mix(blendBits);
        uint32_t timeBits = 0;
        const float effective =
            playback.hasClip ? std::round(playback.localTime * 240.0F) / 240.0F : 0.0F;
        std::memcpy(&timeBits, &effective, sizeof(timeBits));
        mix(timeBits);
        mix(static_cast<uint64_t>(state.mode));
        return key;
    };
    for (auto& entry : poseCache_) {
        entry.second.clearPose();
    }
    std::unordered_set<uint64_t> sampledKeys;
    {
        struct PoseJob {
            const scene::runtime::SceneAsset* asset = nullptr;
            AnimState state{};
            float time = 0.0F;
            bool bindPose = false;
            PoseSample* out = nullptr;
        };
        const auto runJob = [](const PoseJob& job) {
            if (job.bindPose) {
                *job.out = sampleBindPose(job.asset->cpu);
            } else {
                samplePoseInto(job.asset->cpu, job.state, job.time, *job.out);
            }
        };
        std::vector<PoseJob> jobs;
        const auto collectJob = [&](const scene::runtime::AssetHandle handle, const AnimState& state,
                                    const AnimPlayback& playback) {
            const uint64_t key = stateKey(handle, state, playback);
            if (!sampledKeys.insert(key).second) {
                return;
            }
            const scene::runtime::SceneAsset* asset = assets_.tryGet(handle);
            if (asset == nullptr) {
                sampledKeys.erase(key);
                return;
            }
            AnimState jobState = state;
            jobState.speed = 1.0F;
            jobState.timeOffset = 0.0F;
            const float jobTime =
                playback.hasClip ? std::round(playback.localTime * 240.0F) / 240.0F : 0.0F;
            PoseSample& slot = poseCache_[key];
            jobs.push_back(
                {.asset = asset, .state = jobState, .time = jobTime, .bindPose = !playback.hasClip, .out = &slot});
        };
        for (const AnimEntity& entry : animEntities_) {
            collectJob(entry.asset, entry.state, entry.playback);
        }
        for (const SkinInstance& reg : skinInstances_) {
            collectJob(reg.asset, reg.state, reg.playback);
        }
        for (const MorphEntity& entry : morphEntities_) {
            collectJob(entry.asset, entry.state, entry.playback);
        }
        for (const AnimLight& entry : animLights_) {
            collectJob(entry.asset, entry.state, entry.playback);
        }
        if (pool_ != nullptr && jobs.size() >= 4) {
            std::vector<std::future<void>> futures;
            futures.reserve(jobs.size());
            for (const PoseJob& job : jobs) {
                futures.push_back(pool_->submit([job, &runJob]() { runJob(job); }));
            }
            for (std::future<void>& future : futures) {
                future.get();
            }
        } else {
            for (const PoseJob& job : jobs) {
                runJob(job);
            }
        }
    }
    const auto poseFor = [&](const scene::runtime::AssetHandle handle, const AnimState& state,
                             const AnimPlayback& playback) -> const PoseSample* {
        const uint64_t key = stateKey(handle, state, playback);
        if (sampledKeys.find(key) == sampledKeys.end()) {
            return nullptr;
        }
        const auto it = poseCache_.find(key);
        return it != poseCache_.end() ? &it->second : nullptr;
    };

    for (const AnimEntity& entry : animEntities_) {
        const scene::runtime::SceneAsset* asset = assets_.tryGet(entry.asset);
        const PoseSample* pose = poseFor(entry.asset, entry.state, entry.playback);
        if (asset == nullptr || pose == nullptr || entry.node >= pose->worlds.size()) {
            continue;
        }
        if (pose->rootNode != kNoNode) {
            rootMotionBySlot_[entry.instance.index] =
                glm::mat3{asset->world} * glm::vec3{pose->rootDelta[3]};
        }
        core_.setLoadedWorld(entry.instance, asset->world * pose->rootDelta * pose->worlds[entry.node]);
    }

    for (const MorphEntity& entry : morphEntities_) {
        const scene::runtime::SceneAsset* asset = assets_.tryGet(entry.asset);
        const PoseSample* pose = poseFor(entry.asset, entry.state, entry.playback);
        if (asset == nullptr || pose == nullptr) {
            continue;
        }
        updateMorphWeights(*pose, entry, *asset);
    }

    for (const SkinInstance& reg : skinInstances_) {
        const scene::runtime::SceneAsset* asset = assets_.tryGet(reg.asset);
        const PoseSample* pose = poseFor(reg.asset, reg.state, reg.playback);
        if (asset == nullptr || pose == nullptr) {
            continue;
        }
        const scene::runtime::InstanceRecord* record = core_.instance(reg.instance);
        const glm::mat4 worldNow = record != nullptr ? record->world : reg.bindWorld;
        const glm::mat4 prefix = worldNow * reg.invBindWorld;
        const glm::mat4 rootPremix = pose->rootNode != kNoNode
                                         ? asset->world * pose->rootDelta * glm::inverse(asset->world)
                                         : glm::mat4{1.0F};
        if (pose->rootNode != kNoNode) {
            rootMotionBySlot_[reg.slot] = glm::mat3{asset->world} * glm::vec3{pose->rootDelta[3]};
        }
        const uint64_t key = stateKey(reg.asset, reg.state, reg.playback) * 131U + reg.skin;
        auto it = palettes.find(key);
        if (it == palettes.end()) {
            it = palettes.emplace(key, skinMatrices(asset->cpu, pose->worlds, reg.skin, asset->world)).first;
        }
        std::vector<glm::mat4> premixedStorage;
        premixedStorage.resize(it->second.size());
        for (size_t j = 0; j < it->second.size(); ++j) {
            premixedStorage[j] = rootPremix * it->second[j];
        }
        const std::vector<glm::mat4>* premixedPalettePtr = &premixedStorage;
        const std::vector<glm::mat4>& premixedPalette = *premixedPalettePtr;
        const uint32_t count = std::min(reg.jointCount, static_cast<uint32_t>(premixedPalette.size()));
        glm::vec3 boundCenter{0.0F};
        float boundRadius = 0.0F;
        bool boundInit = false;
        for (uint32_t j = 0; j < count; ++j) {
            jointMatricesCpu_[reg.paletteBase + j] = toTransform3x4(prefix * premixedPalette[j]);
            if (j < reg.jointBindSpheres.size() && reg.jointBindSpheres[j].w >= 0.0F) {
                const glm::mat4 world = prefix * premixedPalette[j];
                const glm::vec3 center{world * glm::vec4{glm::vec3{reg.jointBindSpheres[j]}, 1.0F}};
                const glm::vec3 col0{world[0]}, col1{world[1]}, col2{world[2]};
                const float scale = std::max({glm::length(col0), glm::length(col1), glm::length(col2)});
                const float radius = reg.jointBindSpheres[j].w * scale;
                if (!boundInit) {
                    boundCenter = center;
                    boundRadius = radius;
                    boundInit = true;
                } else {
                    const float dist = glm::length(center - boundCenter);
                    if (dist + radius > boundRadius) {
                        const float newRadius = 0.5F * (dist + radius + boundRadius);
                        const float shift = dist > 1e-12F ? (newRadius - radius) / dist : 0.0F;
                        boundCenter += (center - boundCenter) * shift;
                        boundRadius = newRadius;
                    }
                }
            }
        }
        if (reg.slot < entityBoundsCpu_.size()) {
            entityBoundsCpu_[reg.slot] = boundInit ? float4{boundCenter, boundRadius + reg.morphMaxDisp}
                                                   : float4{0.0F, 0.0F, 0.0F, 0.0F};
        }
    }

    for (const AnimLight& entry : animLights_) {
        const scene::runtime::SceneAsset* asset = assets_.tryGet(entry.asset);
        const PoseSample* pose = poseFor(entry.asset, entry.state, entry.playback);
        if (asset == nullptr || pose == nullptr || entry.node >= pose->worlds.size() ||
            entry.cpuLight >= asset->cpu.lights.size()) {
            continue;
        }
        CpuLight light = asset->cpu.lights[entry.cpuLight];
        const glm::mat4 world = asset->world * pose->rootDelta * pose->worlds[entry.node];
        light.position = glm::vec3{world * glm::vec4{light.position, 1.0F}};
        const glm::vec3 dir = glm::mat3{world} * light.direction;
        light.direction = glm::length(dir) > 1e-20F ? glm::normalize(dir) : light.direction;
        const std::vector<GpuLight> converted =
            toGpuLights(std::span<const CpuLight>{&light, 1}, rt_ != nullptr && rt_->hasTlas() ? 0U : LIGHT_FLAG_NO_SHADOW);
        if (!converted.empty()) {
            core_.updateLight(entry.light, converted.front());
        }
    }
    skinPaletteFilled_ = true;
    uploadSkinArrays();
}

void SceneRuntime::registerInstanceResources() {
    if (ctx_ == nullptr) {
        return;
    }
    sceneResourcesChanged_ = true;
    const auto reg = [this](const auto key, const Buffer& buffer) {
        if (resources_.contains(key)) {
            resources_.remove(key);
        }
        if (!buffer) {
            return;
        }
        resources_.addBuffer(key, {.size = buffer.size, .usage = gfx::BufferUsage::Storage},
                             {.buffer = &buffer});
    };
    reg(frame::scene_keys::kEntityTransforms, entityTransforms_);
    reg(frame::scene_keys::kEntityMeshGroups, entityMeshGroups_);
    reg(frame::scene_keys::kEntityPrevTransforms, entityPrevTransforms_);
    reg(frame::scene_keys::kInstanceMaterials, instanceMaterials_);
    reg(frame::scene_keys::kInstanceFlags, instanceFlags_);
    reg(frame::scene_keys::kJointMatrices, jointMatrices_);
    reg(frame::scene_keys::kEntitySkins, entitySkins_);
    reg(frame::scene_keys::kEntityBounds, entityBounds_);
    reg(frame::scene_keys::kMorphWeights, morphWeights_);

    if (resources_.contains(frame::scene_keys::kInstances)) {
        resources_.remove(frame::scene_keys::kInstances);
    }
    if (!instanceRing_.empty()) {
        const gfx::DeviceSize bytes =
            kInstanceHeadBytes + (gfx::DeviceSize{instanceCapacity_} * sizeof(MeshInstance));
        resources_.addBuffer(frame::scene_keys::kInstances,
                             {.size = bytes, .usage = gfx::BufferUsage::Storage},
                             {.buffer = &instanceRing_[0]}, {}, kFramesInFlight);
        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            resources_.setSlot(frame::scene_keys::kInstances, i, {.buffer = &instanceRing_[i]});
        }
    }
}

void SceneRuntime::collectRetired(const uint64_t frameIndex) {
    if (retired_.empty()) {
        return;
    }
    std::vector<Retired> keep;
    keep.reserve(retired_.size());
    for (Retired& entry : retired_) {
        if (frameIndex >= entry.frame + kFramesInFlight) {
            entry.release();
        } else {
            keep.push_back(std::move(entry));
        }
    }
    retired_ = std::move(keep);
}

void SceneRuntime::retireBuffer(Buffer&& buffer) {
    if (!buffer) {
        return;
    }
    retired_.push_back({.frame = frameIndex_,
                        .release = [owned = std::move(buffer)]() mutable { (void)owned; }});
}

auto SceneRuntime::instanceSource() -> InstanceSource {
    if (collection_ == nullptr) {
        return {};
    }
    core_.packIfDirty();
    const std::span<const scene::runtime::PackedInstance> packed = core_.packedInstances();
    packedWorlds_.resize(packed.size());
    packedGroups_.resize(packed.size());
    packedRadii_.resize(packed.size());
    packedSlots_.resize(packed.size());
    packedMaterials_.resize(packed.size());
    packedFlags_.resize(packed.size());
    packedNodes_.resize(packed.size());
    packedSkins_.resize(packed.size());
    packedScenes_.resize(packed.size());
    packedAssetGroups_.resize(packed.size());
    for (size_t i = 0; i < packed.size(); ++i) {
        packedWorlds_[i] = packed[i].world;
        packedGroups_[i] = packed[i].group;
        packedRadii_[i] = packed[i].radiusScale;
        packedSlots_[i] = packed[i].slot;
        packedMaterials_[i] = packed[i].material;
        packedFlags_[i] = packed[i].flags;
        const uint32_t slot = packed[i].slot;
        const auto nodeIt = nodeBySlot_.find(slot);
        packedNodes_[i] = nodeIt != nodeBySlot_.end() ? nodeIt->second : kNoNode;
        const auto skinIt = skinBySlot_.find(slot);
        packedSkins_[i] = skinIt != skinBySlot_.end() ? skinIt->second : kNoSkin;
        const auto sceneIt = sceneBySlot_.find(slot);
        packedScenes_[i] = sceneIt != sceneBySlot_.end() ? sceneIt->second : 0;
        const auto groupIt = assetGroupBySlot_.find(slot);
        packedAssetGroups_[i] = groupIt != assetGroupBySlot_.end() ? groupIt->second : 0;
    }
    const InstanceSource base = collection_->instanceSource();
    return {.entityGroups = packedGroups_,
            .entityWorld = packedWorlds_,
            .meshes = base.meshes,
            .lodCounts = base.lodCounts,
            .materials = base.materials,
            .entityRadiusScale = packedRadii_,
            .entityIndex = packedSlots_,
            .entityMaterial = packedMaterials_,
            .entityFlags = packedFlags_,
            .entityNodes = packedNodes_,
            .entitySkins = packedSkins_,
            .entityScenes = packedScenes_,
            .entityAssetGroups = packedAssetGroups_};
}

auto SceneRuntime::buildInstances(const CameraInfo& camera, const uint32_t frameIndex,
                                  const float pixelErrorThreshold, const float viewportHeight) -> InstanceUpload {
    if (instanceRing_.empty()) {
        return {};
    }
    const Buffer& ring = instanceRing_[frameIndex % kFramesInFlight];
    if (ring.mapped == nullptr) {
        return {};
    }
    const InstanceSource source = instanceSource();
    std::vector<MeshInstance>& instances = instancesScratch_;
    buildMeshInstances(source, camera, pixelErrorThreshold, viewportHeight, instances);
    const size_t capacity = (ring.size - kInstanceHeadBytes) / sizeof(MeshInstance);
    instances.resize(std::min(instances.size(), capacity));
    const MeshInstancesHead head{.count = static_cast<uint32_t>(instances.size()),
                                 .instances = {.slot = instanceSlots_[frameIndex % kFramesInFlight], .elem = 0}};
    std::memcpy(ring.mapped, &head, sizeof(head));
    if (!instances.empty()) {
        std::memcpy(static_cast<std::byte*>(ring.mapped) + kInstanceHeadBytes, instances.data(),
                    instances.size() * sizeof(MeshInstance));
    }
    flushBuffer(*ctx_, ring, 0, kInstanceHeadBytes + (instances.size() * sizeof(MeshInstance)));
    return {.head = {.slot = instanceHeadSlots_[frameIndex % kFramesInFlight], .elem = 0}, .count = head.count, .maxMeshletsPerMesh = maxMeshletsPerMesh(instances, source.meshes)};
}

auto SceneRuntime::gpuScenePointers() const -> GPUScenePointers {
    if (collection_ == nullptr) {
        return {};
    }
    GPUScenePointers pointers = collection_->gpuScenePointers();
    if (entityTransforms_) {
        pointers.entity_transforms = {.slot = entityTransformsSlot_, .elem = 0};
    }
    if (entityMeshGroups_) {
        pointers.entity_mesh_groups = {.slot = entityMeshGroupsSlot_, .elem = 0};
    }
    pointers.entity_prev_transforms = {.slot = entityPrevTransformsSlot_, .elem = 0};
    pointers.instance_flags = {.slot = instanceFlagsSlot_, .elem = 0};
    if (jointMatrices_) {
        pointers.joint_matrices = {.slot = jointMatricesSlot_, .elem = 0};
    }
    if (entitySkins_) {
        pointers.entity_skins = {.slot = entitySkinsSlot_, .elem = 0};
    }
    if (entityBounds_) {
        pointers.entity_bounds = {.slot = entityBoundsSlot_, .elem = 0};
    }
    if (morphWeights_) {
        pointers.morph_weights = {.slot = morphWeightsSlot_, .elem = 0};
    }
    if (materialShaders_) {
        pointers.material_shader = {.slot = materialShadersSlot_, .elem = 0};
    }
    pointers.joint_stride = jointCapacity_;
    pointers.morph_stride = morphStride_;
    if (rt_ != nullptr) {
        pointers.entity_skin_offsets = rt_->skinOffsetsRef();
    }
    return pointers;
}

namespace {

auto builtinCpuScene(const std::string& name) -> CpuScene {
    if (name == kBuiltinCornell) {
        return cornellScene();
    }
    if (name == kBuiltinHall) {
        return hallScene();
    }
    if (name == kBuiltinTintedShadow) {
        return tintedShadowScene();
    }
    return tintStackScene();
}

}

void SceneRuntime::submitAssetJob(const scene::runtime::AssetHandle handle, std::filesystem::path path,
                                  const bool builtin) {
    const SceneLoadSettings settings = lastSettings_;
    assetJobs_.push_back(AssetJob{
        .handle = handle,
        .path = path,
        .result = pool_->submit(
            [path = std::move(path), builtin, settings]() -> std::expected<LoadedAsset, std::string> {
                LoadedAsset loaded;
                if (builtin) {
                    loaded.cpu = builtinCpuScene(path.string());
                } else {
                    bool loadedCustom = false;
                    if (settings.customCpuSceneLoader) {
                        std::string loaderError;
                        if (auto custom = settings.customCpuSceneLoader(path, loaderError)) {
                            loaded.cpu = std::move(*custom);
                            loadedCustom = true;
                        } else if (!loaderError.empty()) {
                            return std::unexpected(std::move(loaderError));
                        }
                    }
                    if (!loadedCustom) {
                        auto cpu = loadScene(path);
                        if (!cpu) {
                            return std::unexpected(cpu.error());
                        }
                        loaded.cpu = std::move(*cpu);
                        const scene::cache::Options cacheOptions{
                            .dir = settings.assetCacheDir,
                            .enabled = settings.useAssetCache,
                            .rebuild = settings.rebuildAssetCache,
                        };
                        loaded.lods = scene::cache::loadLods(path, loaded.cpu, cacheOptions, &loaded.stats);
                    }
                }
                if (loaded.lods.size() != loaded.cpu.meshGroups.size()) {
                    loaded.lods = scene::cache::buildLods(loaded.cpu);
                }
                return loaded;
            })});
}

void SceneRuntime::drainAssets(const bool wait) {
    bool changed = false;
    for (size_t i = 0; i < assetJobs_.size();) {
        AssetJob& job = assetJobs_[i];
        if (!wait && job.result.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            ++i;
            continue;
        }
        std::expected<LoadedAsset, std::string> result = job.result.get();
        scene::runtime::SceneAsset* asset = assets_.tryGet(job.handle);
        if (asset != nullptr) {
            if (result) {
                asset->cpu = std::move(result->cpu);
                asset->lods = std::move(result->lods);
                asset->state = scene::runtime::AssetState::Ready;
                if (result->stats.groups != 0) {
                    const scene::cache::Stats& stats = result->stats;
                    std::println("asset cache: '{}': {} group(s), {} hit, {} built, {:.1f} MB read, {:.1f} MB "
                                 "written, {:.1f} ms read + {:.1f} ms build",
                                 job.path.string(), stats.groups, stats.hits, stats.misses,
                                 static_cast<double>(stats.bytesRead) / (1024.0 * 1024.0),
                                 static_cast<double>(stats.bytesWritten) / (1024.0 * 1024.0),
                                 stats.loadSeconds * 1000.0, stats.buildSeconds * 1000.0);
                }
            } else {
                asset->state = scene::runtime::AssetState::Failed;
                std::println(stderr, "asset '{}': {}", job.path.string(), result.error());
            }
            changed = true;
        }
        assetJobs_.erase(assetJobs_.begin() + static_cast<std::ptrdiff_t>(i));
    }
    if (changed) {
        assetsDirty_ = true;
    }
}

void SceneRuntime::waitForAssets() {
    drainAssets(true);
}

auto SceneRuntime::loadAsset(const std::filesystem::path& path, const glm::mat4& world)
    -> scene::runtime::AssetHandle {
    const auto handle = assets_.emplace(scene::runtime::SceneAsset{
        .path = path,
        .builtin = false,
        .state = scene::runtime::AssetState::Loading,
        .world = world,
    });
    if (auto* asset = assets_.tryGet(handle); asset != nullptr) {
        asset->handle = handle;
    }
    submitAssetJob(handle, path, false);
    return handle;
}

auto SceneRuntime::unloadAsset(const scene::runtime::AssetHandle handle) -> bool {
    if (assets_.tryGet(handle) == nullptr) {
        return false;
    }
    std::erase_if(assetJobs_, [handle](const AssetJob& job) {
        return job.handle.index == handle.index && job.handle.generation == handle.generation;
    });
    assets_.destroy(handle);
    assetsDirty_ = true;
    return true;
}

auto SceneRuntime::assetState(const scene::runtime::AssetHandle handle) const
    -> std::optional<scene::runtime::AssetState> {
    const scene::runtime::SceneAsset* asset = assets_.tryGet(handle);
    if (asset == nullptr) {
        return std::nullopt;
    }
    return asset->state;
}

auto SceneRuntime::load(const SceneLoadSettings& settings) -> LoadResult {
    lastSettings_ = settings;
    assetJobs_.clear();
    assets_.clear();
    assetsDirty_ = false;
    const bool explicitScene = !settings.scene.empty();
    const std::filesystem::path path =
        explicitScene ? std::filesystem::path{settings.scene} : std::filesystem::path{kDefaultScenePath};
    if (!explicitScene && !std::filesystem::exists(path)) {
        std::println("no --scene given and {} does not exist: rendering an empty frame", kDefaultScenePath);
        rt_.reset();
        collection_.reset();
        bounds_.reset();
        label_.clear();
        pgi_.reset();
        removeShadowResources();
        removeCsmResources();
        shadow_.reset();
        csm_.reset();
        caps_ = {};
        lights_->upload(*ctx_, {});
        return LoadResult::Empty;
    }

    std::vector<std::string> skippedAddons;
    const std::vector<std::string> paths = gatherScenePaths(
        path.string(), settings.sceneAdds, settings.sponzaAddons,
        [](const std::string& p) { return std::filesystem::exists(p); }, &skippedAddons);
    for (const std::string& skipped : skippedAddons) {
        std::println("--sponza-addons: {} does not exist, skipped (scripts/fetch_assets.py)", skipped);
    }
    label_ = paths.size() > 1 ? std::format("{} (+{} scene(s))", path.string(), paths.size() - 1) : path.string();
    const bool builtin = explicitScene && (settings.scene == kBuiltinCornell || settings.scene == kBuiltinHall ||
                                          settings.scene == kBuiltinTintedShadow ||
                                          settings.scene == kBuiltinTintStack);
    if (builtin && paths.size() > 1) {
        std::println(stderr, "scene '{}': builtin scenes cannot be combined with add-on scenes", settings.scene);
        return LoadResult::Failed;
    }

    if (settings.useAssetCache && !settings.rebuildAssetCache) {
        scene::cache::prune(settings.assetCacheDir, scene::cache::paramsHash(), std::chrono::hours(24 * 7));
    }
    for (const std::string& p : paths) {
        const auto handle = assets_.emplace(scene::runtime::SceneAsset{
            .path = builtin ? std::filesystem::path{} : std::filesystem::path{p},
            .builtin = builtin,
            .state = scene::runtime::AssetState::Loading,
        });
        if (auto* asset = assets_.tryGet(handle); asset != nullptr) {
            asset->handle = handle;
        }
        submitAssetJob(handle, std::filesystem::path{p}, builtin);
    }
    drainAssets(true);
    assetsDirty_ = false;
    return rebuildFromAssets();
}

auto SceneRuntime::rebuildFromAssets() -> LoadResult {
    if (ctx_ == nullptr) {
        return LoadResult::Empty;
    }
    const SceneLoadSettings& settings = lastSettings_;
    gfx::waitIdle(*ctx_);

    rt_.reset();
    collection_ = std::make_unique<SceneCollection>(*ctx_, *bindless_, *upload_);

    std::optional<CameraPathBounds> combinedBounds;
    const auto includeBounds = [&](const CpuScene& cpu, const glm::mat4& world) {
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

    uint32_t loaded = 0;
    std::vector<CpuLight> cpuLights;
    std::vector<scene::runtime::AssetHandle> cpuLightAssets;
    for (uint32_t i = 0; i < assets_.capacity(); ++i) {
        scene::runtime::SceneAsset* asset = assets_.liveAt(i);
        if (asset == nullptr || asset->state != scene::runtime::AssetState::Ready) {
            continue;
        }
        includeBounds(asset->cpu, asset->world);
        if (!asset->builtin) {
            cpuLights.insert(cpuLights.end(), asset->cpu.lights.begin(), asset->cpu.lights.end());
            const scene::runtime::AssetHandle handle = assets_.handleAt(i);
            for (size_t li = 0; li < asset->cpu.lights.size(); ++li) {
                cpuLightAssets.push_back(handle);
            }
        }
        asset->sceneIndex = collection_->addScene(asset->cpu, asset->lods, settings.maxTextureSize, asset->world,
                                                  settings.transparencyMode, settings.compressTextures,
                                                  settings.textureCacheDir, settings.allowTextureEncode);
        if (asset->sceneIndex >= 0) {
            ++loaded;
        }
    }
    if (loaded == 0) {
        std::println(stderr, "scene '{}': nothing could be loaded", label_);
        assets_.clear();
        collection_.reset();
        rt_.reset();
        bounds_.reset();
        pgi_.reset();
        removeShadowResources();
        removeCsmResources();
        shadow_.reset();
        csm_.reset();
        caps_ = {};
        lights_->upload(*ctx_, {});
        return settings.scene.empty() ? LoadResult::Empty : LoadResult::Failed;
    }
    bounds_ = combinedBounds;

    const auto sceneCounts = collection_->counts();
    std::println("scene '{}': {} entit(ies), {} meshlets (all LODs) across {} scene(s)", label_, sceneCounts.entities,
                 sceneCounts.meshlets, sceneCounts.scenes);
    const scene::runtime::ArenaCore::Stats arena = collection_->meshArenaStats();
    std::println("mesh arena: {} chunk(s), {:.1f} MB capacity, {:.1f} MB used, {} free run(s), largest {:.1f} MB",
                 arena.chunks, static_cast<double>(arena.capacityBytes) / (1024.0 * 1024.0),
                 static_cast<double>(arena.usedBytes) / (1024.0 * 1024.0), arena.freeRuns,
                 static_cast<double>(arena.largestFreeRun) / (1024.0 * 1024.0));

    const bool rayTracingAvailable = ctx_->features.rayQuery && ctx_->features.accelerationStructure;
    if (rayTracingAvailable && !settings.noRt && (!settings.noShadows || settings.buildRt) && sceneCounts.scenes > 0) {
        rt_ = std::make_unique<RtScene>(*ctx_, *bindless_, *upload_);
        rt_->setArena(&collection_->meshArena());
        rt_->setForceAlphaMasked(settings.forceAlphaMasked);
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

    initRuntimeFromCollection();
    {
        std::vector<scene::runtime::LightHandle> lightHandles;
        lightHandles.reserve(poolLights.size());
        for (const GpuLight& light : poolLights) {
            lightHandles.push_back(core_.insertLoadedLight(light));
        }
        if (settings.debugLights == 0) {
            size_t poolIndex = 0;
            for (size_t ci = 0; ci < cpuLights.size(); ++ci) {
                const CpuLight& cpu = cpuLights[ci];
                if (cpu.type == CpuLight::Type::Directional || cpu.intensity <= 0.0F ||
                    (cpu.color.r <= 0.0F && cpu.color.g <= 0.0F && cpu.color.b <= 0.0F)) {
                    continue;
                }
                if (cpu.nodeIndex != kNoNode && poolIndex < lightHandles.size() &&
                    ci < cpuLightAssets.size()) {
                    const scene::runtime::SceneAsset* asset = assets_.tryGet(cpuLightAssets[ci]);
                    uint32_t assetLightIndex = 0;
                    if (asset != nullptr) {
                        for (size_t li = 0; li < asset->cpu.lights.size(); ++li) {
                            if (asset->cpu.lights[li].nodeIndex == cpu.nodeIndex &&
                                asset->cpu.lights[li].type == cpu.type) {
                                assetLightIndex = static_cast<uint32_t>(li);
                            }
                        }
                    }
                    animLights_.push_back({.asset = cpuLightAssets[ci],
                                           .light = lightHandles[poolIndex],
                                           .node = cpu.nodeIndex,
                                           .cpuLight = assetLightIndex,
                                           .state = defaultAnimState()});
                }
                ++poolIndex;
            }
        }
    }

    ensureInstanceCapacity(static_cast<uint32_t>(core_.instanceTable().capacity()));
    uploadInstanceArrays();
    core_.packIfDirty();

    ++runtimeEpoch_;
    const frame::SceneFrameCaps previous = caps_;
    caps_.hasScene = loaded > 0;
    caps_.hasTlas = rt_ && rt_->hasTlas();
    caps_.hasLights = !poolLights.empty();
    const SceneCollection::MaterialCaps materialCaps = collection_->materialCaps();
    caps_.hasTransmissive = materialCaps.hasTransmissive;
    caps_.hasBlended = materialCaps.hasBlended;
    caps_.hasOitEligible = materialCaps.hasOitEligible;
    caps_.hasClearcoat = materialCaps.hasClearcoat;
    if (!declareMode_ &&
        (previous.hasTransmissive != caps_.hasTransmissive || previous.hasBlended != caps_.hasBlended ||
         previous.hasOitEligible != caps_.hasOitEligible || previous.hasClearcoat != caps_.hasClearcoat)) {
        std::println("scene: the asset change altered material routing capabilities; restart to apply "
                     "(pipeline variants are frozen at configureFrame)");
    }
    registerSceneResources();
    return LoadResult::Ok;
}
