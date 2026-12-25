#pragma once
#include <cstdint>

#include "core/instance_source.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/material_rules.hpp"
#include "scene/mesh_arena.hpp"
#include "scene/scene.hpp"
#include "shared/globals.inl"
#include "shared/scene.inl"

#include <array>
#include <filesystem>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

class SceneCollection {
   public:
    struct SceneEntry {
        std::unique_ptr<Scene> scene;
        glm::mat4 worldTransform{1.0F};  // baked into the scene's entity transforms at load time
        std::filesystem::path path;      // for diagnostics (empty for procedural scenes)
        bool enabled = true;
    };

    struct Counts {
        uint32_t scenes = 0;  // enabled scenes
        uint32_t meshGroups = 0;
        uint32_t materials = 0;
        uint32_t entities = 0;
        uint64_t meshlets = 0;
        uint64_t triangles = 0;
    };

    // Routing facts derived from the combined manifests. Cheap enough to recompute after a load; never per frame.
    struct MaterialCaps {
        bool hasTransmissive = false;
        bool hasBlended = false;
        bool hasOitEligible = false;
        bool hasClearcoat = false;
    };

    SceneCollection(const Context& ctx, Bindless& bindless, UploadContext& upload);
    auto meshArena() -> MeshArena& { return arena_; }
    ~SceneCollection();
    SceneCollection(const SceneCollection&) = delete;
    auto operator=(const SceneCollection&) -> SceneCollection& = delete;
    SceneCollection(SceneCollection&&) = delete;
    auto operator=(SceneCollection&&) -> SceneCollection& = delete;

    auto addScene(const CpuScene& cpuScene, const std::vector<std::vector<BuiltLod>>& lods,
                  uint32_t maxTextureSize = 2048, const glm::mat4& worldTransform = glm::mat4{1.0F},
                  TransparencyMode mode = TransparencyMode::LegacyCutout, bool compressTextures = false,
                  const std::filesystem::path& textureCacheDir = "cache/textures",
                  bool allowTextureEncode = false) -> int;

    // Removes a scene (no-op when out of range) and rebuilds the combined manifests.
    void removeScene(size_t index);
    void setSceneEnabled(size_t index, bool enabled);

    auto sceneCount() const -> size_t {
        return scenes_.size();
    }
    auto getScene(size_t index) -> SceneEntry& {
        return scenes_[index];
    }
    auto getScene(size_t index) const -> const SceneEntry& {
        return scenes_[index];
    }

    void beginFrame(uint64_t frameIndex);
    auto meshArenaStats() const -> scene::runtime::ArenaCore::Stats;

    auto instanceSource() const -> InstanceSource;
    auto gpuScenePointers() const -> GPUScenePointers;

    auto buildInstances(const CameraInfo& camera, uint32_t frameIndex, float pixelErrorThreshold = 1.0F,
                        float viewportHeight = 1080.0F) -> InstanceUpload;

    auto counts() const -> Counts;
    auto materialCaps() const -> MaterialCaps;
    auto materialNames() const -> const std::vector<std::string>& {
        return combinedMaterialNames_;
    }

   private:
    // Recomposes combined manifests from the enabled scenes (device idle assumed: called at load).
    void rebuildCombinedBuffers();

    const Context* ctx_;
    Bindless* bindless_;
    UploadContext* upload_;
    MeshArena arena_;
    std::vector<SceneEntry> scenes_;

    // Combined manifests + CPU copies (indices are scene-concatenated, see the header comment).
    std::array<uint32_t, 2> instanceHeadSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
    std::array<uint32_t, 2> instanceSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
    Buffer combinedMeshManifest_;
    Buffer combinedMaterialManifest_;
    Buffer combinedEntityTransforms_;
    Buffer combinedEntityMeshGroups_;
    Buffer combinedMeshGroupLodCounts_;
    uint32_t meshesSlot_ = 0xFFFFFFFFU;
    uint32_t materialsSlot_ = 0xFFFFFFFFU;
    uint32_t entityTransformsSlot_ = 0xFFFFFFFFU;
    uint32_t entityMeshGroupsSlot_ = 0xFFFFFFFFU;
    uint32_t meshGroupLodCountsSlot_ = 0xFFFFFFFFU;
    std::vector<GPUMesh> combinedMeshes_;  // groups * MAX_LODS, material indices remapped
    std::vector<GPUMaterial> combinedMaterials_;
    std::vector<std::string> combinedMaterialNames_;
    std::vector<uint32_t> combinedEntityGroups_;
    std::vector<uint32_t> combinedEntityNodes_;
    std::vector<int32_t> combinedEntitySkins_;
    std::vector<uint32_t> combinedEntityScenes_;
    std::vector<uint32_t> combinedEntityAssetGroups_;
    std::vector<glm::mat4> combinedEntityWorld_;
    std::vector<float> combinedEntityRadius_;
    std::vector<uint8_t> combinedLodCounts_;  // per combined mesh group
    std::array<Buffer, kFramesInFlight> instanceRing_;
    std::vector<MeshInstance> instancesScratch_;

    bool built_ = false;
};
