#pragma once
#include <cstdint>

#include "core/instance_source.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/material_rules.hpp"
#include "scene/runtime/arena_core.hpp"
#include "scene/scene_limits.hpp"
#include "shared/cull.inl"
#include "shared/globals.inl"
#include "shared/scene.inl"

#include <array>
#include <expected>
#include <filesystem>
#include <optional>
#include <vector>

// RGBA8 pixels, tightly packed, row-major.
struct DecodedImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;
};

struct LoadedTexture2D {
    Image image;
    uint32_t slot = 0xFFFFFFFFU;
};

auto loadTexture2D(const Context& ctx, Bindless& bindless, UploadContext& upload,
                   const std::filesystem::path& path, bool srgb = false)
    -> std::expected<LoadedTexture2D, std::string>;
auto boxDownscale(const DecodedImage& src, bool srgb) -> DecodedImage;
void limitSize(DecodedImage& image, uint32_t maxSize, bool srgb);
auto decodeTexture(const CpuTexture& texture, uint32_t maxSize) -> std::optional<DecodedImage>;
// Bytes of a full RGBA8 mip chain (sum of all levels).
auto mipChainBytes(uint32_t width, uint32_t height) -> uint64_t;

// Result of Scene::buildInstances: the per-frame mesh instance list in a host-visible ring buffer.
struct InstanceUpload {
    DeviceRef<MeshInstancesHead> head{};
    uint32_t count = 0;               // MeshInstance entries
    uint32_t maxMeshletsPerMesh = 0;  // CullRgInputs::maxMeshletsPerMesh (0 when empty)
};

class MeshArena;

class Scene {
   public:
    struct Counts {
        uint32_t meshGroups = 0;  // LOD chains uploaded
        uint32_t meshLods = 0;    // GPUMesh entries with data (all LODs)
        uint64_t meshlets = 0;    // over all LODs
        uint64_t triangles = 0;   // over all LODs
        uint64_t trianglesLod0 = 0;
        uint64_t meshBytes = 0;  // LOD blobs on the GPU
        uint32_t materials = 0;
        uint32_t textures = 0;  // uploaded to the bindless array
        uint32_t texturesFailed =
            0;                      // valid in the CpuScene but undecodable / no bindless slot: use the white fallback
        uint64_t textureBytes = 0;  // GPU memory of the uploaded textures including mips
        uint32_t entities = 0;
        uint32_t lights = 0;
        double textureSeconds = 0.0;
        double meshSeconds = 0.0;
        double totalSeconds = 0.0;
    };

    Scene(const Context& ctx, Bindless& bindless, UploadContext& upload, MeshArena& arena);
    ~Scene();
    Scene(const Scene&) = delete;
    auto operator=(const Scene&) -> Scene& = delete;
    Scene(Scene&&) = delete;
    auto operator=(Scene&&) -> Scene& = delete;

    void load(const CpuScene& scene, const std::vector<std::vector<BuiltLod>>& lods, uint32_t maxTextureSize = 2048,
              const glm::mat4& worldTransform = glm::mat4{1.0F}, TransparencyMode mode = TransparencyMode::LegacyCutout,
              bool compressTextures = false, const std::filesystem::path& textureCacheDir = "cache/textures",
              bool allowTextureEncode = false);

    // Device buffers (valid after load()). Index = mesh_group * MAX_LODS + lod / material / entity.
    std::array<uint32_t, 2> instanceHeadSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
    std::array<uint32_t, 2> instanceSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
    Buffer meshManifest;
    Buffer materialManifest;
    Buffer entityTransforms;
    Buffer entityMeshGroups;
    Buffer meshGroupLodCounts;  // uint per mesh group
    uint32_t meshesSlot_ = 0xFFFFFFFFU;
    uint32_t materialsSlot_ = 0xFFFFFFFFU;
    uint32_t entityTransformsSlot_ = 0xFFFFFFFFU;
    uint32_t entityMeshGroupsSlot_ = 0xFFFFFFFFU;
    uint32_t meshGroupLodCountsSlot_ = 0xFFFFFFFFU;

    auto lodCounts() const -> const std::vector<uint8_t>& {
        return lodCounts_;
    }
    // Bindless sampler slots of the scene's three samplers, indexed by SamplerKind.
    auto samplerSlots() const -> const std::array<uint32_t, 3>& {
        return samplerSlots_;
    }

    auto counts() const -> const Counts& {
        return counts_;
    }
    auto materialNames() const -> const std::vector<std::string>& {
        return cpuMaterialNames_;
    }
    auto instanceSource() const -> InstanceSource {
        return {.entityGroups = cpuEntityGroups_,
                .entityWorld = cpuEntityWorld_,
                .meshes = cpuMeshes_,
                .lodCounts = lodCounts_,
                .materials = cpuMaterials_,
                .entityRadiusScale = cpuEntityRadius_,
                .entityNodes = cpuEntityNodes_,
                .entitySkins = cpuEntitySkins_,
                .entityAssetGroups = cpuEntityAssetGroups_};
    }
    auto gpuScenePointers() const -> GPUScenePointers;

    auto buildInstances(const CameraInfo& camera, uint32_t frameIndex, float pixelErrorThreshold = 1.0F,
                        float viewportHeight = 1080.0F) -> InstanceUpload;

   private:
    void clear(bool shutdown);
    void createSamplers();
    void loadTextures(const CpuScene& scene, uint32_t maxTextureSize, bool compress,
                      const std::filesystem::path& cacheDir, bool allowEncode, std::vector<uint32_t>& slotOf);
    void loadMeshes(const CpuScene& scene, const std::vector<std::vector<BuiltLod>>& lods, uint32_t groupCount,
                    uint32_t materialLimit, std::vector<uint8_t>& lodCounts, std::vector<GPUMesh>& entries);

    const Context* ctx_;
    Bindless* bindless_;
    UploadContext* upload_;
    MeshArena* arena_;
    Counts counts_;
    std::vector<Image> textures_;         // kept alive: bindless slots point at them
    std::vector<uint32_t> textureSlots_;  // slots handed out by Bindless (for retirement in clear())
    std::vector<scene::runtime::ArenaCore::Range> lodRanges_;
    std::vector<uint8_t> lodCounts_;
    std::vector<GPUMesh> cpuMeshes_;
    std::vector<GPUMaterial> cpuMaterials_;
    std::vector<std::string> cpuMaterialNames_;
    std::vector<uint32_t> cpuEntityGroups_;
    std::vector<uint32_t> cpuEntityNodes_;
    std::vector<int32_t> cpuEntitySkins_;
    std::vector<uint32_t> cpuEntityAssetGroups_;
    std::vector<glm::mat4> cpuEntityWorld_;
    std::vector<float> cpuEntityRadius_;  // worldRadiusScale of every entity
    std::array<Buffer, kFramesInFlight>
        instanceRing_;  // MeshInstancesHead + MeshInstance[entities], per frame in flight
    std::vector<MeshInstance> instancesScratch_;
    std::array<Sampler, 3> samplers_;
    std::array<uint32_t, 3> samplerSlots_{};
};
