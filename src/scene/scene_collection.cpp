#include "scene/scene_collection.hpp"

#include <cstddef>
#include <cstring>

#include "render/cull.hpp"
#include "scene/scene_limits.hpp"
#include "vkwrapper.hpp"

#include <algorithm>
#include <print>
#include <span>

using vkw::chk;

namespace {

constexpr size_t kInstanceHeadBytes = sizeof(MeshInstancesHead);

}  // namespace

SceneCollection::SceneCollection(const Context& ctx, Bindless& bindless, UploadContext& upload)
    : ctx_(&ctx), bindless_(&bindless), upload_(&upload), arena_(ctx, upload, 64ULL << 20, &bindless) {}

void SceneCollection::beginFrame(const uint64_t frameIndex) {
    arena_.beginFrame(frameIndex);
}

auto SceneCollection::meshArenaStats() const -> scene::runtime::ArenaCore::Stats {
    return arena_.stats();
}

SceneCollection::~SceneCollection() = default;

auto SceneCollection::addScene(const CpuScene& cpuScene, const std::vector<std::vector<BuiltLod>>& lods,
                               uint32_t maxTextureSize, const glm::mat4& worldTransform,
                               const TransparencyMode mode, const bool compressTextures,
                               const std::filesystem::path& textureCacheDir, const bool allowTextureEncode) -> int {
    auto scene = std::make_unique<Scene>(*ctx_, *bindless_, *upload_, arena_);
    scene->load(cpuScene, lods, maxTextureSize, worldTransform, mode, compressTextures, textureCacheDir,
                allowTextureEncode);
    scenes_.push_back(SceneEntry{.scene = std::move(scene), .worldTransform = worldTransform, .path = {},
                                 .enabled = true});
    rebuildCombinedBuffers();
    return static_cast<int>(scenes_.size()) - 1;
}

void SceneCollection::removeScene(size_t index) {
    if (index >= scenes_.size()) {
        return;
    }
    scenes_.erase(scenes_.begin() + static_cast<std::ptrdiff_t>(index));
    rebuildCombinedBuffers();
}

void SceneCollection::setSceneEnabled(size_t index, bool enabled) {
    if (index < scenes_.size() && scenes_[index].enabled != enabled) {
        scenes_[index].enabled = enabled;
        rebuildCombinedBuffers();
    }
}

auto SceneCollection::instanceSource() const -> InstanceSource {
    return {.entityGroups = combinedEntityGroups_,
            .entityWorld = combinedEntityWorld_,
            .meshes = combinedMeshes_,
            .lodCounts = combinedLodCounts_,
            .materials = combinedMaterials_,
            .entityRadiusScale = combinedEntityRadius_,
            .entityNodes = combinedEntityNodes_,
            .entitySkins = combinedEntitySkins_,
            .entityScenes = combinedEntityScenes_,
            .entityAssetGroups = combinedEntityAssetGroups_};
}

auto SceneCollection::gpuScenePointers() const -> GPUScenePointers {
    return {.meshes = {.slot = meshesSlot_, .elem = 0},
            .materials = {.slot = materialsSlot_, .elem = 0},
            .entity_transforms = {.slot = entityTransformsSlot_, .elem = 0},
            .entity_mesh_groups = {.slot = entityMeshGroupsSlot_, .elem = 0},
            .mesh_group_lod_counts = {.slot = meshGroupLodCountsSlot_, .elem = 0},
            .material_count = static_cast<uint32_t>(std::max<size_t>(combinedMaterials_.size(), 1))};
}

auto SceneCollection::buildInstances(const CameraInfo& camera, uint32_t frameIndex, float pixelErrorThreshold,
                                     float viewportHeight) -> InstanceUpload {
    const Buffer& ring = instanceRing_[frameIndex % kFramesInFlight];
    if (ring.mapped == nullptr) {
        return {};
    }
    const InstanceSource source = instanceSource();
    std::vector<MeshInstance>& instances = instancesScratch_;
    buildMeshInstances(source, camera, pixelErrorThreshold, viewportHeight, instances);
    const size_t capacity = (ring.size - kInstanceHeadBytes) / sizeof(MeshInstance);
    instances.resize(std::min(instances.size(), capacity));  // never write past the ring

    const MeshInstancesHead head{.count = static_cast<uint32_t>(instances.size()),
                                 .instances = {.slot = instanceSlots_[frameIndex % kFramesInFlight], .elem = 0}};
    std::memcpy(ring.mapped, &head, sizeof(head));
    if (!instances.empty()) {
        std::memcpy(static_cast<std::byte*>(ring.mapped) + kInstanceHeadBytes, instances.data(),
                    instances.size() * sizeof(MeshInstance));
    }
    flushBuffer(*ctx_, ring, 0, kInstanceHeadBytes + (instances.size() * sizeof(MeshInstance)));
    return {
        .head = {.slot = instanceHeadSlots_[frameIndex % kFramesInFlight], .elem = 0}, .count = head.count, .maxMeshletsPerMesh = maxMeshletsPerMesh(instances, combinedMeshes_)};
}

auto SceneCollection::materialCaps() const -> MaterialCaps {
    MaterialCaps caps;
    struct Sphere {
        glm::vec3 center;
        float radius;
    };
    std::vector<Sphere> blended;
    for (size_t e = 0; e < combinedEntityGroups_.size(); ++e) {
        const uint32_t group = combinedEntityGroups_[e];
        if (group >= combinedLodCounts_.size()) {
            continue;
        }
        const GPUMesh& mesh = combinedMeshes_[static_cast<size_t>(group) * MAX_LODS];
        if (mesh.material_index >= combinedMaterials_.size()) {
            continue;
        }
        const GPUMaterial& material = combinedMaterials_[mesh.material_index];
        if (material.material_class == MATERIAL_CLASS_TRANSMISSIVE) {
            caps.hasTransmissive = true;
        }
        if (material.clearcoat > 0.0F) {
            caps.hasClearcoat = true;
        }
        if (material.material_class != MATERIAL_CLASS_BLENDED) {
            continue;
        }
        caps.hasBlended = true;
        const glm::mat4& world = combinedEntityWorld_[e];
        const glm::vec3 center{world * glm::vec4{mesh.bounding_sphere.center.x, mesh.bounding_sphere.center.y,
                                                mesh.bounding_sphere.center.z, 1.0F}};
        const float radius = mesh.bounding_sphere.radius * combinedEntityRadius_[e];
        blended.push_back({center, radius});
    }
    for (size_t i = 0; i < blended.size() && !caps.hasOitEligible; ++i) {
        for (size_t j = i + 1; j < blended.size(); ++j) {
            if (glm::distance(blended[i].center, blended[j].center) <= blended[i].radius + blended[j].radius) {
                caps.hasOitEligible = true;
                break;
            }
        }
    }
    return caps;
}

auto SceneCollection::counts() const -> Counts {
    Counts c{};
    c.meshGroups = static_cast<uint32_t>(combinedLodCounts_.size());
    c.materials = static_cast<uint32_t>(combinedMaterials_.size());
    c.entities = static_cast<uint32_t>(combinedEntityGroups_.size());
    for (const auto& entry : scenes_) {
        if (!entry.enabled || !entry.scene) {
            continue;
        }
        const auto& sc = entry.scene->counts();
        ++c.scenes;
        c.meshlets += sc.meshlets;
        c.triangles += sc.triangles;
    }
    return c;
}

void SceneCollection::rebuildCombinedBuffers() {
    struct Input {
        const SceneEntry* entry;
        InstanceSource src;
        uint32_t sceneIndex = 0;
    };
    std::vector<Input> inputs;
    inputs.reserve(scenes_.size());
    size_t totalGroups = 0;
    size_t totalMaterials = 0;
    size_t totalEntities = 0;
    for (uint32_t sceneIndex = 0; sceneIndex < scenes_.size(); ++sceneIndex) {
        const SceneEntry& entry = scenes_[sceneIndex];
        if (!entry.enabled || !entry.scene) {
            continue;
        }
        inputs.push_back({&entry, entry.scene->instanceSource(), sceneIndex});
        totalGroups += inputs.back().src.lodCounts.size();
        totalMaterials += inputs.back().src.materials.size();
        totalEntities += inputs.back().src.entityGroups.size();
    }

    const SceneLimits limits;
    const CountLimit groupLimit = limitCount(totalGroups, limits.maxGroups);
    const CountLimit materialLimit = limitCount(totalMaterials, limits.maxMaterials);
    const CountLimit entityLimit = limitCount(totalEntities, limits.maxEntities);
    if (groupLimit.dropped != 0 || materialLimit.dropped != 0 || entityLimit.dropped != 0) {
        std::println(stderr,
                     "scene_collection: combined scene exceeds the manifest limits; dropping {} group(s), {} "
                     "material(s), {} entit(ies)",
                     groupLimit.dropped, materialLimit.dropped, entityLimit.dropped);
    }

    combinedMeshes_.assign(static_cast<size_t>(groupLimit.kept) * MAX_LODS, GPUMesh{});
    combinedLodCounts_.assign(groupLimit.kept, 0);
    combinedMaterials_.clear();
    combinedMaterials_.reserve(materialLimit.kept);
    combinedMaterialNames_.clear();
    combinedMaterialNames_.reserve(materialLimit.kept);
    combinedEntityGroups_.clear();
    combinedEntityNodes_.clear();
    combinedEntitySkins_.clear();
    combinedEntityScenes_.clear();
    combinedEntityAssetGroups_.clear();
    combinedEntityWorld_.clear();
    combinedEntityRadius_.clear();
    combinedEntityGroups_.reserve(entityLimit.kept);
    combinedEntityNodes_.reserve(entityLimit.kept);
    combinedEntitySkins_.reserve(entityLimit.kept);
    combinedEntityScenes_.reserve(entityLimit.kept);
    combinedEntityAssetGroups_.reserve(entityLimit.kept);
    combinedEntityWorld_.reserve(entityLimit.kept);
    combinedEntityRadius_.reserve(entityLimit.kept);

    uint32_t groupOffset = 0;
    uint32_t materialOffset = 0;
    uint32_t entityOffset = 0;
    for (const Input& in : inputs) {
        const InstanceSource& src = in.src;

        std::vector<uint32_t> groupRemap(src.lodCounts.size(), kDroppedGroup);
        for (size_t g = 0; g < src.lodCounts.size(); ++g) {
            if (src.lodCounts[g] == 0) {
                continue;
            }
            if (groupOffset < groupLimit.kept) {
                groupRemap[g] = groupOffset++;
            }
        }

        std::vector<uint32_t> materialRemap(src.materials.size(), 0);
        for (size_t m = 0; m < src.materials.size(); ++m) {
            if (materialOffset < materialLimit.kept) {
                materialRemap[m] = materialOffset++;
                combinedMaterials_.push_back(src.materials[m]);
                const auto* names = in.entry != nullptr && in.entry->scene ? &in.entry->scene->materialNames() : nullptr;
                combinedMaterialNames_.push_back(names != nullptr && m < names->size()
                                                     ? (*names)[m]
                                                     : "material" + std::to_string(m));
            }
        }

        // Meshes (LOD chains), material indices remapped.
        for (size_t g = 0; g < groupRemap.size(); ++g) {
            if (groupRemap[g] == kDroppedGroup) {
                continue;
            }
            const uint8_t lodCount = src.lodCounts[g];
            combinedLodCounts_[groupRemap[g]] = lodCount;
            for (uint8_t l = 0; l < lodCount && l < MAX_LODS; ++l) {
                GPUMesh mesh = src.meshes[static_cast<size_t>(g) * MAX_LODS + l];
                mesh.material_index =
                    mesh.material_index < materialRemap.size() ? materialRemap[mesh.material_index] : 0U;
                combinedMeshes_[static_cast<size_t>(groupRemap[g]) * MAX_LODS + l] = mesh;
            }
        }

        for (size_t e = 0; e < src.entityGroups.size(); ++e) {
            if (entityOffset >= entityLimit.kept) {
                break;
            }
            const uint32_t localGroup = src.entityGroups[e];
            if (localGroup >= groupRemap.size() || groupRemap[localGroup] == kDroppedGroup) {
                continue;  // entity of a dropped group
            }
            combinedEntityGroups_.push_back(groupRemap[localGroup]);
            combinedEntityWorld_.push_back(src.entityWorld[e]);
            combinedEntityRadius_.push_back(e < src.entityRadiusScale.size() ? src.entityRadiusScale[e]
                                                                              : worldRadiusScale(src.entityWorld[e]));
            combinedEntityNodes_.push_back(e < src.entityNodes.size() ? src.entityNodes[e] : kNoNode);
            combinedEntitySkins_.push_back(e < src.entitySkins.size() ? src.entitySkins[e] : kNoSkin);
            combinedEntityScenes_.push_back(in.sceneIndex);
            combinedEntityAssetGroups_.push_back(e < src.entityAssetGroups.size() ? src.entityAssetGroups[e] : 0U);
            ++entityOffset;
        }
    }

    built_ = !combinedLodCounts_.empty();

    // GPU manifests. A zero-sized buffer is invalid, so always allocate at least one element.
    if (combinedMeshes_.empty()) {
        combinedMeshes_.assign(MAX_LODS, GPUMesh{});
        combinedLodCounts_.assign(1, 0);
        combinedMaterials_.assign(1, defaultGPUMaterial());
        combinedEntityWorld_.assign(1, glm::mat4{1.0F});
        combinedEntityGroups_.assign(1, 0);
        combinedEntityRadius_.assign(1, 1.0F);
        combinedEntityNodes_.assign(1, kNoNode);
        combinedEntitySkins_.assign(1, kNoSkin);
        combinedEntityScenes_.assign(1, 0);
        combinedEntityAssetGroups_.assign(1, 0);
    }
    if (combinedMaterials_.empty()) {
        combinedMaterials_.assign(1, defaultGPUMaterial());
    }
    if (combinedEntityWorld_.empty()) {
        combinedEntityWorld_.assign(1, glm::mat4{1.0F});
        combinedEntityGroups_.assign(1, 0);
        combinedEntityRadius_.assign(1, 1.0F);
        combinedEntityNodes_.assign(1, kNoNode);
        combinedEntitySkins_.assign(1, kNoSkin);
        combinedEntityScenes_.assign(1, 0);
        combinedEntityAssetGroups_.assign(1, 0);
    }

    combinedMeshManifest_ = createBuffer(*ctx_, combinedMeshes_.size() * sizeof(GPUMesh),
                                         gfx::BufferUsage::Storage, MemKind::Device);
    upload_->uploadBuffer(combinedMeshManifest_, 0, std::as_bytes(std::span{combinedMeshes_}));
    registerHeapBuffer(bindless_, BufferHeapKind::GPUMesh, combinedMeshManifest_, meshesSlot_);

    combinedMaterialManifest_ = createBuffer(*ctx_, combinedMaterials_.size() * sizeof(GPUMaterial),
                                             gfx::BufferUsage::Storage, MemKind::Device);
    upload_->uploadBuffer(combinedMaterialManifest_, 0, std::as_bytes(std::span{combinedMaterials_}));
    registerHeapBuffer(bindless_, BufferHeapKind::GPUMaterial, combinedMaterialManifest_, materialsSlot_);

    std::vector<Transform3x4> transforms(combinedEntityWorld_.size());
    for (size_t i = 0; i < combinedEntityWorld_.size(); ++i) {
        transforms[i] = toTransform3x4(combinedEntityWorld_[i]);
    }
    combinedEntityTransforms_ = createBuffer(*ctx_, transforms.size() * sizeof(Transform3x4),
                                             gfx::BufferUsage::Storage, MemKind::Device);
    upload_->uploadBuffer(combinedEntityTransforms_, 0, std::as_bytes(std::span{transforms}));
    registerHeapBuffer(bindless_, BufferHeapKind::Transform3x4, combinedEntityTransforms_, entityTransformsSlot_);

    combinedEntityMeshGroups_ = createBuffer(*ctx_, combinedEntityGroups_.size() * sizeof(uint32_t),
                                             gfx::BufferUsage::Storage, MemKind::Device);
    upload_->uploadBuffer(combinedEntityMeshGroups_, 0, std::as_bytes(std::span{combinedEntityGroups_}));
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, combinedEntityMeshGroups_, entityMeshGroupsSlot_);

    std::vector<uint32_t> lodCountsGpu(combinedLodCounts_.size(), 0U);
    std::ranges::copy(combinedLodCounts_, lodCountsGpu.begin());
    combinedMeshGroupLodCounts_ = createBuffer(*ctx_, lodCountsGpu.size() * sizeof(uint32_t),
                                               gfx::BufferUsage::Storage, MemKind::Device);
    upload_->uploadBuffer(combinedMeshGroupLodCounts_, 0, std::as_bytes(std::span{lodCountsGpu}));
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, combinedMeshGroupLodCounts_, meshGroupLodCountsSlot_);

    // One mesh instance per entity at most, per frame in flight.
    const size_t instanceCapacity = std::max<size_t>(1, combinedEntityWorld_.size());
    for (Buffer& b : instanceRing_) {
        b = createBuffer(*ctx_, kInstanceHeadBytes + (instanceCapacity * sizeof(MeshInstance)),
                         gfx::BufferUsage::Storage, MemKind::HostSequential);
    }
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        registerHeapBuffer(bindless_, BufferHeapKind::MeshInstancesHead, instanceRing_[i], instanceHeadSlots_[i]);
        registerHeapBuffer(bindless_, BufferHeapKind::MeshInstance, instanceRing_[i], instanceSlots_[i], kInstanceHeadBytes);
    }

    upload_->flush();
}
