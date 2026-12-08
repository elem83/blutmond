#include "scene/scene_runtime.hpp"

#include "scene/asset_cache.hpp"

#include "frame/scene_keys.hpp"

#include "frame/passes/passes.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>

#include "render/cull.hpp"
#include "render/globals.hpp"
#include "scene/builtin_scenes.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/scene_merge.hpp"
#include "settings.hpp"

#include <algorithm>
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
      lights_(std::make_unique<LightsPool>(ctx, bindless)) {}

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
    sceneResourcesChanged_ = true;
    removeSceneResources();
    registerInstanceResources();
    if (rt_ != nullptr && rt_->hasTlas()) {
        const Buffer& tlas = rt_->tlasStorageBuffer(0);
        resources_.addBuffer(frame::scene_keys::kTlas,
                             {.size = tlas.size, .usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR},
                             {.buffer = tlas.handle()}, {}, kFramesInFlight);
        const Buffer& scratch = rt_->tlasScratchBuffer(0);
        resources_.addBuffer(frame::scene_keys::kTlasScratch,
                             {.size = scratch.size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
                             {.buffer = scratch.handle()}, {}, kFramesInFlight);
        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            resources_.setSlot(frame::scene_keys::kTlas.name, i,
                               {.buffer = rt_->tlasStorageBuffer(i).handle()});
            resources_.setSlot(frame::scene_keys::kTlasScratch.name, i,
                               {.buffer = rt_->tlasScratchBuffer(i).handle()});
        }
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
                                       frame::scene_keys::kLights.name, frame::scene_keys::kEntityTransforms.name,
                                       frame::scene_keys::kEntityMeshGroups.name,
                                       frame::scene_keys::kEntityPrevTransforms.name,
                                       frame::scene_keys::kInstanceMaterials.name, frame::scene_keys::kInstanceFlags.name,
                                       frame::scene_keys::kInstances.name,
                                       frame::scene_keys::kPgiIrradiance.name, frame::scene_keys::kPgiVisibility.name,
                                       frame::scene_keys::kPgiGiHalf.name, frame::scene_keys::kPgiProbes.name,
                                       frame::scene_keys::kPgiTrace.name}) {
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
    return core_.spawn({.group = record->group,
                        .material = row,
                        .world = world,
                        .radiusScale = worldRadiusScale(world),
                        .teleport = teleport});
}

void SceneRuntime::despawn(const scene::runtime::InstanceHandle handle) {
    core_.despawn(handle);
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

void SceneRuntime::beginFrame(const uint32_t frameSlot, const uint64_t frameIndex) {
    frameSlot_ = frameSlot;
    frameIndex_ = frameIndex;
    resources_.setFrameSlot(frameSlot);
    collectRetired(frameIndex);
    if (collection_ != nullptr) {
        collection_->beginFrame(frameIndex);
    }
    core_.apply(frameIndex);
    drainAssets(false);
    if (assetsDirty_) {
        assetsDirty_ = false;
        (void)rebuildFromAssets();
    }
    const bool instancesDirty = core_.instancesDirty();
    const bool lightsDirty = core_.lightsDirty();
    core_.packIfDirty();
    if (ctx_ == nullptr) {
        return;
    }
    if (instancesDirty) {
        ensureInstanceCapacity(static_cast<uint32_t>(core_.instanceTable().capacity()));
        uploadInstanceArrays();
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
    if (lastSettings_.spawnLoadedInstances) {
        for (size_t e = 0; e < source.entityGroups.size(); ++e) {
            scene::runtime::InstanceRecord record;
            record.group = source.entityGroups[e];
            record.world = source.entityWorld[e];
            record.prevWorld = record.world;
            record.radiusScale =
                e < source.entityRadiusScale.size() ? source.entityRadiusScale[e] : worldRadiusScale(record.world);
            record.visible = true;
            record.castShadows = true;
            core_.insertLoadedInstance(record);
        }
    }
    entityTransforms_ = {};
    entityMeshGroups_ = {};
    entityPrevTransforms_ = {};
    instanceMaterials_ = {};
    instanceFlags_ = {};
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
    if (ctx_ != nullptr) {
        entityTransforms_ = createBuffer(*ctx_, sizeof(Transform3x4) * capacity,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::HostSequential);
        entityMeshGroups_ = createBuffer(*ctx_, sizeof(uint32_t) * capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                         MemKind::HostSequential);
        entityPrevTransforms_ = createBuffer(*ctx_, sizeof(Transform3x4) * capacity,
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::HostSequential);
        instanceMaterials_ = createBuffer(*ctx_, sizeof(uint32_t) * capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          MemKind::HostSequential);
        instanceFlags_ = createBuffer(*ctx_, sizeof(uint32_t) * capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                      MemKind::HostSequential);
        instanceRing_.resize(kFramesInFlight);
        for (Buffer& buffer : instanceRing_) {
            buffer = createBuffer(*ctx_, kInstanceHeadBytes + (VkDeviceSize{capacity} * sizeof(MeshInstance)),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::HostSequential);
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
        instanceFlagsCpu_[i] = flags;
    }
    const VkDeviceSize transformBytes = sizeof(Transform3x4) * instanceCapacity_;
    const VkDeviceSize elementBytes = sizeof(uint32_t) * instanceCapacity_;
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

void SceneRuntime::registerInstanceResources() {
    if (ctx_ == nullptr) {
        return;
    }
    sceneResourcesChanged_ = true;
    const auto reg = [this](const auto key, const Buffer& buffer) {
        if (resources_.contains(key)) {
            resources_.remove(key);
        }
        if (buffer.handle() == VK_NULL_HANDLE) {
            return;
        }
        resources_.addBuffer(key, {.size = buffer.size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
                             {.buffer = buffer.handle()});
    };
    reg(frame::scene_keys::kEntityTransforms, entityTransforms_);
    reg(frame::scene_keys::kEntityMeshGroups, entityMeshGroups_);
    reg(frame::scene_keys::kEntityPrevTransforms, entityPrevTransforms_);
    reg(frame::scene_keys::kInstanceMaterials, instanceMaterials_);
    reg(frame::scene_keys::kInstanceFlags, instanceFlags_);

    if (resources_.contains(frame::scene_keys::kInstances)) {
        resources_.remove(frame::scene_keys::kInstances);
    }
    if (!instanceRing_.empty()) {
        const VkDeviceSize bytes =
            kInstanceHeadBytes + (VkDeviceSize{instanceCapacity_} * sizeof(MeshInstance));
        resources_.addBuffer(frame::scene_keys::kInstances,
                             {.size = bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
                             {.buffer = instanceRing_[0].handle()}, {}, kFramesInFlight);
        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            resources_.setSlot(frame::scene_keys::kInstances, i, {.buffer = instanceRing_[i].handle()});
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
    if (buffer.handle() == VK_NULL_HANDLE) {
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
    for (size_t i = 0; i < packed.size(); ++i) {
        packedWorlds_[i] = packed[i].world;
        packedGroups_[i] = packed[i].group;
        packedRadii_[i] = packed[i].radiusScale;
        packedSlots_[i] = packed[i].slot;
        packedMaterials_[i] = packed[i].material;
        packedFlags_[i] = packed[i].flags;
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
            .entityFlags = packedFlags_};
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
    std::vector<MeshInstance> instances = buildMeshInstances(source, camera, pixelErrorThreshold, viewportHeight);
    const size_t capacity = (ring.size - kInstanceHeadBytes) / sizeof(MeshInstance);
    instances.resize(std::min(instances.size(), capacity));
    const MeshInstancesHead head{.count = static_cast<uint32_t>(instances.size()),
                                 .instances = {ring.addr + kInstanceHeadBytes}};
    std::memcpy(ring.mapped, &head, sizeof(head));
    if (!instances.empty()) {
        std::memcpy(static_cast<std::byte*>(ring.mapped) + kInstanceHeadBytes, instances.data(),
                    instances.size() * sizeof(MeshInstance));
    }
    flushBuffer(*ctx_, ring, 0, kInstanceHeadBytes + (instances.size() * sizeof(MeshInstance)));
    return {.head = ring.addr, .count = head.count, .maxMeshletsPerMesh = maxMeshletsPerMesh(instances, source.meshes)};
}

auto SceneRuntime::gpuScenePointers() const -> GPUScenePointers {
    if (collection_ == nullptr) {
        return {};
    }
    GPUScenePointers pointers = collection_->gpuScenePointers();
    if (entityTransforms_.handle() != VK_NULL_HANDLE) {
        pointers.entity_transforms = {entityTransforms_.addr};
    }
    if (entityMeshGroups_.handle() != VK_NULL_HANDLE) {
        pointers.entity_mesh_groups = {entityMeshGroups_.addr};
    }
    pointers.entity_prev_transforms = {entityPrevTransforms_.addr};
    pointers.instance_flags = {instanceFlags_.addr};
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
                    auto cpu = loadGltf(path);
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
    vkw::chk(vkDeviceWaitIdle(ctx_->device.get()));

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
    for (uint32_t i = 0; i < assets_.capacity(); ++i) {
        scene::runtime::SceneAsset* asset = assets_.liveAt(i);
        if (asset == nullptr || asset->state != scene::runtime::AssetState::Ready) {
            continue;
        }
        includeBounds(asset->cpu, asset->world);
        if (!asset->builtin) {
            cpuLights.insert(cpuLights.end(), asset->cpu.lights.begin(), asset->cpu.lights.end());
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
        shadow_.reset();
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
    if (rayTracingAvailable && (!settings.noShadows || settings.buildRt) && sceneCounts.scenes > 0) {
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

    initRuntimeFromCollection();
    for (const GpuLight& light : poolLights) {
        (void)core_.insertLoadedLight(light);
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
