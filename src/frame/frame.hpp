#pragma once

#include <cstdint>

#include "gfx/graph.hpp"
#include "shared/globals.inl"
#include "shared/csm.inl"
#include "shared/volumetrics.inl"

#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

class View;
class SceneRuntime;
struct RenderSettings;

namespace frame {

class FrameResources;

enum class CreateMode { Device, Declare };

class FrameBlackboard;
class FrameFallbacks;
enum class FallbackTexture : uint32_t;
class GraphBuilder;

struct SceneFrameCaps {
    bool hasTlas = false;
    bool hasScene = false;
    bool hasLights = false;
    bool hasTransmissive = false;
    bool hasBlended = false;
    bool hasOitEligible = false;  // conservative: >= 2 ClassBlended instances with overlapping spheres
    bool hasClearcoat = false;
};

using Scene = SceneRuntime;

struct ShadingRuntime {
    DeviceRef<GlobalData> globals{};  // this frame's GlobalData upload (GlobalsRing::upload)
    gfx::Extent2D extent{};          // HDR / dispatch extent (falls back to the declared extent when 0)
    uint32_t aoScale = 1;         // GTAO working-resolution divisor (--ao-scale)
    uint32_t shadowScale = 1;     // sun shadow resolution divisor (--shadow-scale)
};

struct GtaoRuntime {
    DeviceRef<GlobalData> globals{};
    gfx::Extent2D extent{};  // working extent (falls back to the declared extent when 0)
    uint32_t scale = 2;
    float radius = 0.6F;
    float falloff = 0.615F;
    float finalPower = 2.2F;
    float thinOccluder = 0.0F;
};

struct ShadowRuntime {
    DeviceRef<GlobalData> globals{};
    uint32_t scale = 1;
};

struct CsmRuntime {
    DeviceRef<GlobalData> globals{};
    DeviceRef<CsmData> data{};
    uint32_t frameSlot = 0;
};

struct PgiRuntime {
    DeviceRef<GlobalData> globals{};
};

struct TaaRuntime {
    DeviceRef<GlobalData> globals{};
    float jitterX = 0.0F;
    float jitterY = 0.0F;
    bool reset = false;
};

struct ExposureRuntime {
    DeviceRef<GlobalData> globals{};
    float dt = 1.0F / 60.0F;
};

struct BloomRuntime {
    DeviceRef<GlobalData> globals{};
    uint32_t samplerSlot = 0;
};

struct TonemapRuntime {
    DeviceRef<GlobalData> globals{};
};

struct DebugViewRuntime {
    DeviceRef<GlobalData> globals{};
    uint32_t view = 0;
    uint32_t hizMip = 0;
};

struct SceneChainRuntime {
    DeviceRef<GlobalData> globals{};
    DeviceRef<MeshInstancesHead> meshInstances{};
    DeviceRef<MeshletInstancesHead> meshletInstancesHead{};
    DeviceRef<uint> instanceMaterials{};
    uint32_t meshInstanceCount = 0;
    uint32_t maxMeshletsPerMesh = 0;
    uint32_t cullSettings = 0;
    uint32_t drawCapacity = 0;
    gfx::AccelerationStructure tlas;
    gfx::DeviceAddress tlasScratch = 0;
    gfx::DeviceAddress tlasInstances = 0;
    uint32_t tlasInstanceCount = 0;
    bool tlasBuild = false;
    bool tlasUpdate = false;
    DeviceRef<RtInstance> rtInstances{};
    uint32_t rtInstanceCount = 0;
};

struct ReflectionRuntime {
    DeviceRef<GlobalData> globals{};
    gfx::Extent2D extent{};  // full render extent (the reflection working extent is render / reflectionScale)
};

struct TransparencyRuntime {
    DeviceRef<GlobalData> globals{};
    uint32_t drawCount = 0;
    gfx::Extent2D extent{};
};

struct LightsRuntime {
    DeviceRef<GlobalData> globals{};
};

struct VolumetricRuntime {
    DeviceRef<GlobalData> globals{};
    DeviceRef<VolumetricData> data{};
    gfx::Extent2D extent{};
};

struct ToolingRuntime {
    gfx::TimestampPool timestampPool;
    uint32_t timestampBase = 0;
    gfx::CommandEncoder* cmd = nullptr;
    void (*overlayRecord)(gfx::CommandEncoder&) = nullptr;
    const gfx::Image* targetImage = nullptr;
    gfx::Format targetFormat = gfx::Format::Undefined;
    gfx::Extent2D targetExtent{};
    gfx::ImageState targetFinalLayout = gfx::ImageState::Present;
    gfx::Stage targetFinalStage = gfx::Stage::None;
    gfx::Access targetFinalAccess = gfx::Access::None;
    bool targetPresent = false;
};

struct FrameRuntime {
    static constexpr uint32_t kVersion = 17;

    uint32_t version = kVersion;
    uint64_t frameIndex = 0;
    uint32_t frameSlot = 0;
    float dt = 1.0F / 60.0F;
    const FrameResources* viewResources = nullptr;
    const FrameResources* sceneResources = nullptr;
    ShadingRuntime shading;
    GtaoRuntime gtao;
    ShadowRuntime shadow;
    CsmRuntime csm;
    PgiRuntime pgi;
    TaaRuntime taa;
    ExposureRuntime exposure;
    BloomRuntime bloom;
    TonemapRuntime tonemap;
    DebugViewRuntime debugView;
    SceneChainRuntime scene;
    ReflectionRuntime reflection;
    TransparencyRuntime transparent;
    LightsRuntime lights;
    VolumetricRuntime volumetrics;
    ToolingRuntime tooling;
};

struct FrameOutputs {
    rg::TextureHandle ldr{};
};

class FrameBlackboard {
   public:
    void setTexture(std::string_view name, rg::TextureHandle handle, uint32_t sampledSlot = rg::kInvalidHandle);
    void setBuffer(std::string_view name, rg::BufferHandle handle);
    void clear();
    [[nodiscard]] auto texture(std::string_view name) const -> std::optional<rg::TextureHandle>;
    [[nodiscard]] auto buffer(std::string_view name) const -> std::optional<rg::BufferHandle>;
    [[nodiscard]] auto sampledSlot(std::string_view name) const -> uint32_t;

    void setFallbacks(FrameFallbacks* fallbacks);
    [[nodiscard]] auto white(std::string_view key = {}) const -> rg::TextureHandle;
    [[nodiscard]] auto black(std::string_view key = {}) const -> rg::TextureHandle;
    [[nodiscard]] auto zero(std::string_view key = {}) const -> rg::TextureHandle;
    [[nodiscard]] auto fallbackSamplerSlot() const -> uint32_t;
    [[nodiscard]] auto clearCount() const -> uint32_t {
        return clearCount_;
    }
    void noteClearedProducer() {
        ++clearCount_;
    }

   private:
    friend class GraphBuilder;
    void attachBuilder(GraphBuilder* builder) {
        builder_ = builder;
    }
    [[nodiscard]] auto fallback(FallbackTexture which, std::string_view name) const -> rg::TextureHandle;

    std::unordered_map<std::string, rg::TextureHandle> textures_;
    std::unordered_map<std::string, rg::BufferHandle> buffers_;
    mutable std::unordered_map<std::string, uint32_t> slots_;
    mutable std::unordered_map<std::string, rg::TextureHandle> cachedFallbacks_;
    GraphBuilder* builder_ = nullptr;
    FrameFallbacks* fallbacks_ = nullptr;
    uint32_t clearCount_ = 0;
};

class GraphBuilder {
   public:
    GraphBuilder(rg::RenderGraph& graph, FrameBlackboard& blackboard, FrameRuntime& runtime, gfx::Extent2D extent);

    auto graph() -> rg::RenderGraph& {
        return *graph_;
    }
    auto blackboard() -> FrameBlackboard& {
        return *blackboard_;
    }
    auto runtime() -> FrameRuntime& {
        return *runtime_;
    }
    auto runtime() const -> const FrameRuntime& {
        return *runtime_;
    }
    auto outputs() -> FrameOutputs& {
        return outputs_;
    }
    auto extent() const -> gfx::Extent2D {
        return extent_;
    }

    auto createTexture(const rg::TextureDesc& desc, std::string name = {}) -> rg::TextureHandle;
    auto createTransient(const rg::TransientDesc& desc) -> rg::TextureHandle;
    auto createBuffer(const rg::BufferDesc& desc, std::string name = {}) -> rg::BufferHandle;
    auto importTexture(const gfx::Image& image, const rg::TextureDesc& desc, ResourceState init = {},
                       std::string name = {}) -> rg::TextureHandle;
    auto importTexture(const gfx::Image& image, const gfx::ImageView& view, const rg::TextureDesc& desc,
                       ResourceState init = {}, std::string name = {}) -> rg::TextureHandle;
    auto importTexture(const gfx::Image& image, const rg::TextureDesc& desc, const rg::TextureImport& import,
                       ResourceState init = {}, std::string name = {}) -> rg::TextureHandle;
    auto importTexture(const rg::TextureDesc& desc, ResourceState init = {}, std::string name = {})
        -> rg::TextureHandle;
    auto importBuffer(const gfx::Buffer& buffer, const rg::BufferDesc& desc, ResourceState init = {},
                      std::string name = {}) -> rg::BufferHandle;

    [[nodiscard]] auto imports() const -> const rg::ImportBindings& {
        return imports_;
    }

    void timestamp(uint32_t index);

   private:
    rg::RenderGraph* graph_ = nullptr;
    FrameBlackboard* blackboard_ = nullptr;
    FrameRuntime* runtime_ = nullptr;
    FrameOutputs outputs_;
    gfx::Extent2D extent_{};
    rg::ImportBindings imports_;
};

using FrameBuilder = void (*)(GraphBuilder&, View&, Scene&, const RenderSettings&);

void registerFrame(std::string_view id, FrameBuilder fn);
auto findFrame(std::string_view id) -> FrameBuilder;
auto frameIds() -> std::vector<std::string_view>;
auto defaultFrameId() -> std::string_view;

// The default frame builder (src/frame/default_frame.cpp).
void defaultFrame(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings);
void glassFrame(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings);
// The same frame without the GTAO passes: shading reads the white AO fallback.
void noGtaoFrame(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings);
void menuFrame(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings);

}  // namespace frame
