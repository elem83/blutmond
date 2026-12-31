#pragma once
// Owns the loaded SceneCollection, RtScene and punctual lights.
#include <cstdint>

#include "frame/frame.hpp"
#include "frame/resources.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"
#include "render/lights.hpp"
#include "render/pgi.hpp"
#include "render/csm_shadow.hpp"
#include "render/shadow_sun.hpp"
#include "shared/volumetrics.inl"
#include "scene/animation.hpp"
#include "scene/asset_cache.hpp"
#include "scene/camera.hpp"
#include "scene/rt_scene.hpp"
#include "scene/thread_pool.hpp"
#include "scene/runtime/handles.hpp"
#include "scene/runtime/runtime_core.hpp"
#include "scene/runtime/scene_asset.hpp"
#include "scene/scene_collection.hpp"
#include "shared/types.inl"

#include <array>
#include <unordered_map>
#include <expected>
#include <filesystem>
#include <future>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <volk.h>

// RenderSettings projects onto this scene-layer subset.
struct RenderSettings;
struct SunSettings;
class ShaderSystem;

struct EnvironmentValues {
    std::optional<float> sunElevation;
    std::optional<float> sunAzimuth;
    std::optional<float> ambient;
    std::optional<float> exposure;
};

inline constexpr const char* kDefaultScenePath = "assets/scenes/intel-sponza/scene.gltf";

struct SceneLoadSettings {
    using CpuSceneLoader =
        std::function<std::optional<CpuScene>(const std::filesystem::path&, std::string& error)>;
    std::string scene;                   // --scene <path | name>
    std::vector<std::string> sceneAdds;  // --scene-add / repeated --scene / "a+b"
    bool sponzaAddons = false;           // --sponza-addons
    uint32_t maxTextureSize = 2048;
    bool compressTextures = false;  // --bc: load BC7/BC5 blobs instead of RGBA8 (never encodes)
    bool allowTextureEncode = false;  // --bc-encode: encode on a cache miss instead of falling back
    std::filesystem::path textureCacheDir = "cache/textures";  // encoded BC blobs, keyed by content
    bool useAssetCache = true;
    bool rebuildAssetCache = false;
    std::filesystem::path assetCacheDir = "cache/assets";
    bool animate = true;
    uint32_t animateClip = 0;
    int32_t animateClip2 = -1;
    float animateBlend = 0.0F;
    float animateSpeed = 1.0F;
    AnimMode animateMode = AnimMode::Loop;
    float animateRootMotion = 0.0F;
    bool noShadows = false;
    bool noRt = false;
    bool forceAlphaMasked = false;
    bool buildRt = false;      // build the RtScene even with noShadows (the DEBUG_VIEW_TRACE_PRIMARY raster-match test)
    bool spawnLoadedInstances = true;
    uint32_t debugLights = 0;  // --debug-lights N
    TransparencyMode transparencyMode = TransparencyMode::LegacyCutout;  // --transparency: load-time routing
    CpuSceneLoader customCpuSceneLoader;
};

class SceneRuntime {
   public:
    enum class LoadResult {
        Ok,      // at least one scene loaded
        Empty,   // no scene (default Sponza missing / nothing could be loaded but not explicitly requested)
        Failed,  // an explicitly requested scene could not be loaded
    };

    SceneRuntime(const Context& ctx, Bindless& bindless, UploadContext& upload);
    SceneRuntime(frame::CreateMode mode, frame::SceneFrameCaps caps);
    ~SceneRuntime();
    SceneRuntime(const SceneRuntime&) = delete;
    auto operator=(const SceneRuntime&) -> SceneRuntime& = delete;
    SceneRuntime(SceneRuntime&&) = delete;
    auto operator=(SceneRuntime&&) -> SceneRuntime& = delete;

    // Replaces the current scene set (device must be idle).
    auto load(const SceneLoadSettings& settings) -> LoadResult;

    auto collection() -> SceneCollection* {
        return collection_.get();
    }
    auto collection() const -> const SceneCollection* {
        return collection_.get();
    }
    auto rt() -> RtScene* {
        return rt_.get();
    }
    auto rt() const -> const RtScene* {
        return rt_.get();
    }
    auto lights() -> LightsPool& {
        return *lights_;
    }
    auto pgi() -> Pgi* {
        return pgi_.get();
    }
    auto brixelizer() -> Brixelizer* {
        return brixelizer_.get();
    }
    auto shadow() -> ShadowSun* {
        return shadow_.get();
    }
    auto csm() -> CsmShadow* {
        return csm_.get();
    }
    auto csm() const -> const CsmShadow* {
        return csm_.get();
    }
    void registerCsmResources();
    void removeCsmResources();
    void registerShadowResources();
    void removeShadowResources();
    void registerSceneResources();
    void removeSceneResources();
    void afterResize() {
        registerSceneResources();
    }

    auto resources() -> frame::FrameResources& {
        return resources_;
    }
    auto resources() const -> const frame::FrameResources& {
        return resources_;
    }
    void configureFrame(const RenderSettings& settings, gfx::Extent2D extent,
                        const std::function<void(ScreenResources*)>& registerScreen);
    auto hasTlas() const -> bool {
        return declareMode_ ? caps_.hasTlas : (rt_ && rt_->hasTlas());
    }
    auto caps() const -> const frame::SceneFrameCaps& {
        return caps_;
    }
    auto declareMode() const -> bool {
        return declareMode_;
    }
    auto bounds() const -> const std::optional<CameraPathBounds>& {
        return bounds_;
    }
    auto label() const -> const std::string& {
        return label_;
    }
    auto counts() const -> SceneCollection::Counts;
    auto materialNames() const -> const std::vector<std::string>&;
    void setMaterialShaderInstances(const std::vector<uint32_t>& ids);
    void setAllMaterialShaderInstance(uint32_t id);
    void setInstanceShader(scene::runtime::InstanceHandle handle, uint32_t id);

    auto assets() -> scene::runtime::SlotTable<scene::runtime::SceneAsset, scene::runtime::AssetHandle>& {
        return assets_;
    }
    auto assets() const -> const scene::runtime::SlotTable<scene::runtime::SceneAsset, scene::runtime::AssetHandle>& {
        return assets_;
    }
    auto asset(scene::runtime::AssetHandle handle) -> scene::runtime::SceneAsset* {
        return assets_.tryGet(handle);
    }
    auto asset(scene::runtime::AssetHandle handle) const -> const scene::runtime::SceneAsset* {
        return assets_.tryGet(handle);
    }
    auto assetCount() const -> size_t {
        return assets_.size();
    }

    auto loadAsset(const std::filesystem::path& path, const glm::mat4& world = glm::mat4{1.0F})
        -> scene::runtime::AssetHandle;
    auto unloadAsset(scene::runtime::AssetHandle handle) -> bool;
    auto assetState(scene::runtime::AssetHandle handle) const -> std::optional<scene::runtime::AssetState>;
    void waitForAssets();
    auto runtimeEpoch() const -> uint32_t {
        return runtimeEpoch_;
    }
    auto takeSceneResourceChange() -> bool {
        const bool changed = sceneResourcesChanged_;
        sceneResourcesChanged_ = false;
        return changed;
    }

    auto meshHandle(uint32_t combinedGroup) -> scene::runtime::MeshHandle;
    auto materialHandle(uint32_t materialRow) -> scene::runtime::MaterialHandle;
    auto spawn(scene::runtime::MeshHandle mesh, std::optional<scene::runtime::MaterialHandle> material,
               const glm::mat4& world, bool teleport = false) -> scene::runtime::InstanceHandle;
    void despawn(scene::runtime::InstanceHandle handle);
    void setTransform(scene::runtime::InstanceHandle handle, const glm::mat4& world, bool teleport = false);
    void setMaterial(scene::runtime::InstanceHandle handle, scene::runtime::MaterialHandle material);
    void setVisible(scene::runtime::InstanceHandle handle, bool visible);
    void setCastShadows(scene::runtime::InstanceHandle handle, bool castShadows);
    auto addLight(const GpuLight& light) -> scene::runtime::LightHandle;
    void updateLight(scene::runtime::LightHandle handle, const GpuLight& light);
    void removeLight(scene::runtime::LightHandle handle);
    auto addFogVolume(const FogVolume& volume) -> uint32_t;
    void updateFogVolume(uint32_t handle, const FogVolume& volume);
    void removeFogVolume(uint32_t handle);
    void clearFogVolumes();
    auto fogVolumes() const -> std::span<const FogVolume>;
    void setSun(const EnvironmentValues& values);
    void setEnvironment(const EnvironmentValues& values);
    void setShaderSystem(ShaderSystem* system) {
        shaderSystem_ = system;
    }
    void applyEnvironment(SunSettings& sun) const;
    auto commandStats() const -> const scene::runtime::CommandStats& {
        return core_.stats();
    }

    void beginFrame(uint32_t frameSlot, uint64_t frameIndex, float dt = 1.0F / 60.0F);
    void setInstanceAnimation(scene::runtime::InstanceHandle handle, const AnimState& state);
    auto instanceRootMotionOffset(scene::runtime::InstanceHandle handle) const -> glm::vec3;

    struct InstanceAnimationState {
        bool hasClip = false;
        bool playing = false;
        bool finished = false;
        uint32_t clip = 0;
        int32_t clip2 = -1;
        float blend = 0.0F;
        float speed = 1.0F;
        AnimMode mode = AnimMode::Loop;
        float rootMotion = 0.0F;
        float time = 0.0F;
        float duration = 0.0F;
        float normalizedTime = 0.0F;
    };

    auto instanceClipCount(scene::runtime::InstanceHandle handle) const -> uint32_t;
    auto instanceClipName(scene::runtime::InstanceHandle handle, uint32_t clip) const -> std::string;
    auto instanceClipDuration(scene::runtime::InstanceHandle handle, uint32_t clip) const -> float;
    auto instanceClipIndex(scene::runtime::InstanceHandle handle, std::string_view name) const -> int32_t;
    auto playAnimation(scene::runtime::InstanceHandle handle, uint32_t clip, AnimMode mode = AnimMode::Loop,
                       float speed = 1.0F) -> bool;
    auto playAnimation(scene::runtime::InstanceHandle handle, std::string_view clipName,
                       AnimMode mode = AnimMode::Loop, float speed = 1.0F) -> bool;
    void pauseAnimation(scene::runtime::InstanceHandle handle);
    void resumeAnimation(scene::runtime::InstanceHandle handle);
    void stopAnimation(scene::runtime::InstanceHandle handle);
    void seekAnimation(scene::runtime::InstanceHandle handle, float seconds);
    void setAnimationSpeed(scene::runtime::InstanceHandle handle, float speed);
    auto setAnimationBlend(scene::runtime::InstanceHandle handle, uint32_t clip, float weight) -> bool;
    auto setAnimationBlend(scene::runtime::InstanceHandle handle, std::string_view clipName, float weight) -> bool;
    void setAnimationRootMotion(scene::runtime::InstanceHandle handle, float factor);
    auto instanceAnimationState(scene::runtime::InstanceHandle handle) const -> std::optional<InstanceAnimationState>;

    auto instanceSource() -> InstanceSource;
    auto buildInstances(const CameraInfo& camera, uint32_t frameIndex, float pixelErrorThreshold = 1.0F,
                        float viewportHeight = 1080.0F) -> InstanceUpload;
    auto gpuScenePointers() const -> GPUScenePointers;
    auto instanceMaterialsRef() const -> DeviceRef<uint> {
        return {.slot = instanceMaterialsSlot_, .elem = 0};
    }
    auto instanceMaterialAddress() const -> gfx::DeviceAddress {
        return instanceMaterials_.addr;
    }

   private:
    struct LoadedAsset {
        CpuScene cpu;
        std::vector<std::vector<BuiltLod>> lods;
        scene::cache::Stats stats;
    };
    struct AssetJob {
        scene::runtime::AssetHandle handle{};
        std::filesystem::path path;
        std::future<std::expected<LoadedAsset, std::string>> result;
    };
    auto addAsset(std::filesystem::path path, CpuScene cpu, bool builtin) -> scene::runtime::AssetHandle;
    void submitAssetJob(scene::runtime::AssetHandle handle, std::filesystem::path path, bool builtin);
    void drainAssets(bool wait);
    auto rebuildFromAssets() -> LoadResult;
    void initRuntimeFromCollection();
    void ensureInstanceCapacity(uint32_t needed);
    void uploadInstanceArrays();
    struct AnimPlayback {
        float localTime = 0.0F;
        bool playing = true;
        bool hasClip = true;
    };
    struct AnimEntity {
        scene::runtime::AssetHandle asset{};
        scene::runtime::InstanceHandle instance{};
        uint32_t node = kNoNode;
        uint32_t assetGroup = 0;
        uint32_t group = 0;
        AnimState state{};
        AnimPlayback playback{};
    };
    struct SkinInstance {
        scene::runtime::AssetHandle asset{};
        scene::runtime::InstanceHandle instance{};
        uint32_t slot = 0;
        uint32_t skin = 0;
        uint32_t assetGroup = 0;
        uint32_t group = 0;
        uint32_t paletteBase = 0;
        uint32_t jointCount = 0;
        glm::mat4 bindWorld{1.0F};
        glm::mat4 invBindWorld{1.0F};
        AnimState state{};
        AnimPlayback playback{};
        std::vector<glm::vec4> jointBindSpheres;
        float morphMaxDisp = 0.0F;
    };
    struct MorphEntity {
        scene::runtime::AssetHandle asset{};
        scene::runtime::InstanceHandle instance{};
        uint32_t slot = 0;
        uint32_t node = kNoNode;
        uint32_t assetGroup = 0;
        uint32_t group = 0;
        AnimState state{};
        AnimPlayback playback{};
    };
    struct AnimLight {
        scene::runtime::AssetHandle asset{};
        scene::runtime::LightHandle light{};
        uint32_t node = kNoNode;
        uint32_t cpuLight = 0;
        AnimState state{};
        AnimPlayback playback{};
    };
    struct GroupSkin {
        scene::runtime::AssetHandle asset{};
        uint32_t skin = 0;
        uint32_t assetGroup = 0;
        uint32_t node = kNoNode;
        glm::mat4 bindWorld{1.0F};
    };
    void registerSkinInstance(const SkinInstance& reg);
    void ensureJointCapacity(uint32_t needed);
    void uploadSkinArrays();
    void updateAnimation(float dt);
    void updateMorphWeights(const PoseSample& pose, const MorphEntity& entry, const scene::runtime::SceneAsset& asset);

    void registerInstanceResources();
    void collectRetired(uint64_t frameIndex);
    void retireBuffer(Buffer&& buffer);

    struct MeshRecord {
        uint32_t group = 0;
    };
    struct MaterialRecord {
        uint32_t row = 0;
    };
    struct Retired {
        uint64_t frame = 0;
        MoveOnlyFunction<void()> release;
    };

    scene::runtime::RuntimeCore core_;
    scene::runtime::SlotTable<MeshRecord, scene::runtime::MeshHandle> meshTable_;
    scene::runtime::SlotTable<MaterialRecord, scene::runtime::MaterialHandle> materialTable_;
    std::vector<Buffer> instanceRing_;
    std::array<uint32_t, 2> instanceHeadSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
    std::array<uint32_t, 2> instanceSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
    uint32_t instanceMaterialsSlot_ = 0xFFFFFFFFU;
    Buffer entityTransforms_;
    Buffer entityMeshGroups_;
    Buffer entityPrevTransforms_;
    Buffer instanceMaterials_;
    Buffer instanceFlags_;
    Buffer jointMatrices_;
    Buffer entitySkins_;
    Buffer entityBounds_;
    Buffer morphWeights_;
    uint32_t entityTransformsSlot_ = 0xFFFFFFFFU;
    uint32_t entityMeshGroupsSlot_ = 0xFFFFFFFFU;
    uint32_t entityPrevTransformsSlot_ = 0xFFFFFFFFU;
    uint32_t instanceFlagsSlot_ = 0xFFFFFFFFU;
    uint32_t jointMatricesSlot_ = 0xFFFFFFFFU;
    uint32_t entitySkinsSlot_ = 0xFFFFFFFFU;
    uint32_t entityBoundsSlot_ = 0xFFFFFFFFU;
    uint32_t morphWeightsSlot_ = 0xFFFFFFFFU;
    std::vector<AnimEntity> animEntities_;
    std::vector<SkinInstance> skinInstances_;
    std::vector<MorphEntity> morphEntities_;
    std::vector<AnimLight> animLights_;
    std::vector<FogVolume> fogVolumes_;
    std::vector<uint8_t> fogVolumeAlive_;
    std::unordered_map<uint32_t, GroupSkin> groupSkins_;
    std::unordered_map<uint32_t, GroupSkin> groupAssets_;
    auto defaultAnimState() const -> AnimState;
    auto assetForInstance(scene::runtime::InstanceHandle handle) const -> const scene::runtime::SceneAsset*;
    std::unordered_map<uint32_t, int32_t> skinBySlot_;
    std::unordered_map<uint32_t, uint32_t> nodeBySlot_;
    std::unordered_map<uint32_t, uint32_t> assetGroupBySlot_;
    std::unordered_map<uint32_t, uint32_t> sceneBySlot_;
    std::unordered_map<uint32_t, glm::vec3> rootMotionBySlot_;
    std::unordered_map<uint64_t, PoseSample> poseCache_;
    std::vector<Transform3x4> jointMatricesCpu_;
    std::vector<uint32_t> entitySkinsCpu_;
    std::vector<float4> entityBoundsCpu_;
    std::vector<float> morphWeightsCpu_;
    uint32_t morphStride_ = 0;
    uint32_t jointCapacity_ = 0;
    uint32_t jointUsed_ = 0;
    bool skinPaletteFilled_ = false;
    std::vector<Transform3x4> entityTransformsCpu_;
    std::vector<uint32_t> entityMeshGroupsCpu_;
    std::vector<Transform3x4> entityPrevTransformsCpu_;
    std::vector<uint32_t> instanceMaterialsCpu_;
    std::vector<uint32_t> instanceFlagsCpu_;
    std::unordered_map<uint32_t, uint32_t> instanceShaderIds_;
    bool instanceShaderDirty_ = false;
    Buffer materialShaders_;
    uint32_t materialShadersSlot_ = 0xFFFFFFFFU;
    std::vector<uint32_t> materialShaderIds_;
    uint32_t instanceCapacity_ = 0;
    std::vector<glm::mat4> packedWorlds_;
    std::vector<uint32_t> packedGroups_;
    std::vector<float> packedRadii_;
    std::vector<uint32_t> packedSlots_;
    std::vector<uint32_t> packedMaterials_;
    std::vector<uint32_t> packedFlags_;
    std::vector<uint32_t> packedNodes_;
    std::vector<int32_t> packedSkins_;
    std::vector<uint32_t> packedScenes_;
    std::vector<uint32_t> packedAssetGroups_;
    std::vector<MeshInstance> instancesScratch_;
    std::vector<Retired> retired_;
    uint32_t frameSlot_ = 0;
    uint64_t frameIndex_ = 0;
    EnvironmentValues environment_;

    ShaderSystem* shaderSystem_ = nullptr;
    const Context* ctx_ = nullptr;
    Bindless* bindless_ = nullptr;
    UploadContext* upload_ = nullptr;
    bool declareMode_ = false;
    frame::SceneFrameCaps caps_{};
    SceneLoadSettings lastSettings_{};
    std::unique_ptr<ThreadPool> pool_;
    std::vector<AssetJob> assetJobs_;
    uint32_t runtimeEpoch_ = 0;
    bool assetsDirty_ = false;
    bool sceneResourcesChanged_ = false;
    std::unique_ptr<SceneCollection> collection_;
    std::unique_ptr<RtScene> rt_;
    std::unique_ptr<LightsPool> lights_;
    std::unique_ptr<Pgi> pgi_;
    std::unique_ptr<Brixelizer> brixelizer_;
    std::unique_ptr<ShadowSun> shadow_;
    std::unique_ptr<CsmShadow> csm_;
    scene::runtime::SlotTable<scene::runtime::SceneAsset, scene::runtime::AssetHandle> assets_;
    frame::FrameResources resources_{frame::ResourceScope::Scene};
    std::optional<CameraPathBounds> bounds_;
    std::string label_;
};
