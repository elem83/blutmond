#pragma once

#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/resources.hpp"
#include "shared/globals.inl"

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

class Visbuffer;
class Shading;
class CsmShadow;
class Reflection;
class Pgi;
class Transparent;
class ShadowSun;
class Transmittance;
class SceneRuntime;
class View;

// Artist shader system (project / asset shaders).
//
// A source file is a small Slang subset with a metadata line and optional hook functions:
//
//   shader_type post;                       // post-process pass on the LDR image
//   uniform float strength = 0.5;           // push-constant uniform (float/int/vec2/vec3/vec4)
//   vec4 post_process(vec4 color, vec2 uv) { ... }
//
//   shader_type spatial;                    // vertex + material hooks
//   uniform float amplitude = 0.2;
//   void vertex(inout vec3 world_pos, vec3 local_pos, inout vec3 normal, vec2 uv) { ... }
//   void surface(inout vec3 albedo, inout float roughness, inout float metalness,
//                inout vec3 emission, inout float alpha, vec3 world_pos,
//                inout vec3 normal, vec2 uv) { ... }
//
// Slang aliases vec2/vec3/vec4 are available, plus TIME, DELTA_TIME, FRAME_INDEX and
// SCREEN_SIZE. Uniform values are read/written through ShaderEffect::setParam.

enum class ShaderType : uint8_t { Post, Spatial };

enum class ShaderRenderMode : uint32_t {
    None = 0,
    Unlit = 1U << 0,
    Masked = 1U << 1,
    Translucent = 1U << 2,
    Additive = 1U << 3,
    TwoSided = 1U << 4,
    DepthWrite = 1U << 5,
    NoShadow = 1U << 6,
};

struct ShaderFileInfo {
    ShaderType type = ShaderType::Post;
    bool hasPost = false;
    bool hasVertex = false;
    bool hasSurface = false;
    bool hasAlpha = false;
    bool isMaterialLayer = false;
    bool isMaterialLayerBlend = false;
};

struct ShaderFeature {
    std::string name;
    bool defaultValue = false;
};

struct ShaderUniform {
    std::string name;
    uint32_t components = 1;  // 1..4 floats
    uint32_t offset = 0;      // byte offset in the packed parameter block
    bool isInt = false;
    bool isSampler = false;
    std::string hint;
    std::array<float, 4> defaultValue{};
};

inline constexpr uint32_t kShaderParamBudget = 1024;
inline constexpr uint32_t kArtistParamBlockFloats = 256;
inline constexpr uint32_t kArtistParamBlocks = 64;
inline constexpr uint32_t kArtistParamBufferFloats = kArtistParamBlockFloats * kArtistParamBlocks;

class ShaderEffect {
   public:
    auto setParam(std::string_view name, const float* values, size_t count) -> bool;
    auto setParam(std::string_view name, float value) -> bool;
    auto setParam(std::string_view name, const glm::vec2& value) -> bool;
    auto setParam(std::string_view name, const glm::vec3& value) -> bool;
    auto setParam(std::string_view name, const glm::vec4& value) -> bool;
    auto getParam(std::string_view name, float* values, size_t count) const -> bool;
    auto setTexture(std::string_view name, uint32_t sampledSlot) -> bool;
    auto getTexture(std::string_view name, uint32_t& sampledSlot) const -> bool;

    [[nodiscard]] auto name() const -> const std::string& {
        return name_;
    }
    [[nodiscard]] auto path() const -> const std::filesystem::path& {
        return path_;
    }
    [[nodiscard]] auto type() const -> ShaderType {
        return type_;
    }
    [[nodiscard]] auto hasVertexHook() const -> bool {
        return hasVertex_;
    }
    [[nodiscard]] auto hasSurfaceHook() const -> bool {
        return hasSurface_;
    }
    [[nodiscard]] auto hasPostHook() const -> bool {
        return hasPost_;
    }
    [[nodiscard]] auto hasAlphaHook() const -> bool {
        return hasAlpha_;
    }
    [[nodiscard]] auto renderModes() const -> uint32_t {
        return renderModes_;
    }
    [[nodiscard]] auto hasRenderMode(ShaderRenderMode mode) const -> bool {
        return (renderModes_ & static_cast<uint32_t>(mode)) != 0U;
    }
    [[nodiscard]] auto isUnlit() const -> bool {
        return hasRenderMode(ShaderRenderMode::Unlit);
    }
    [[nodiscard]] auto isMasked() const -> bool {
        return hasRenderMode(ShaderRenderMode::Masked);
    }
    [[nodiscard]] auto isTranslucent() const -> bool {
        return hasRenderMode(ShaderRenderMode::Translucent);
    }
    [[nodiscard]] auto isAdditive() const -> bool {
        return hasRenderMode(ShaderRenderMode::Additive);
    }
    [[nodiscard]] auto isTwoSided() const -> bool {
        return hasRenderMode(ShaderRenderMode::TwoSided);
    }
    [[nodiscard]] auto disablesShadow() const -> bool {
        return hasRenderMode(ShaderRenderMode::NoShadow);
    }
    [[nodiscard]] auto kindCode() const -> uint32_t {
        return kindCode_;
    }
    [[nodiscard]] auto uniforms() const -> const std::vector<ShaderUniform>& {
        return uniforms_;
    }
    [[nodiscard]] auto features() const -> const std::vector<ShaderFeature>& {
        return features_;
    }
    [[nodiscard]] auto paramBytes() const -> std::span<const std::byte> {
        return std::span<const std::byte>{params_.data(), paramSize_};
    }
    [[nodiscard]] auto maxParamBytes() const -> uint32_t {
        return maxParamBytes_;
    }
    [[nodiscard]] auto paramOffsetFloats() const -> uint32_t {
        return paramBlock_ * kArtistParamBlockFloats;
    }
    [[nodiscard]] auto instanceId() const -> uint32_t {
        return (programSlot_ << 8) | (paramBlock_ & 0xFFU);
    }
    [[nodiscard]] auto paramBlockId() const -> uint32_t {
        return paramBlock_;
    }
    [[nodiscard]] auto paramSlot() const -> uint32_t {
        return paramSlot_;
    }
    [[nodiscard]] auto artistSamplerSlot() const -> uint32_t {
        return samplerSlot_;
    }

   public:

    std::string name_;
    std::filesystem::path path_;
    ShaderType type_ = ShaderType::Post;
    uint32_t kindCode_ = 1;
    bool hasVertex_ = false;
    bool hasSurface_ = false;
    bool hasPost_ = false;
    bool hasAlpha_ = false;
    uint32_t renderModes_ = 0;
    uint32_t paramSize_ = 0;
    uint32_t maxParamBytes_ = kShaderParamBudget;
    uint32_t paramBlock_ = 0xFFFFFFFFU;
    uint32_t programSlot_ = 0;
    uint32_t paramSlot_ = 0;
    uint32_t samplerSlot_ = 0;
    std::vector<ShaderUniform> uniforms_;
    std::vector<ShaderFeature> features_;
    std::array<std::byte, kShaderParamBudget> params_{};
    gfx::Pipeline postPipeline_{};
};

class ShaderSystem {
   public:
    ShaderSystem(const Context& ctx, Bindless& bindless, Visbuffer& visbuffer, Shading& shading);
    explicit ShaderSystem(frame::CreateMode mode);
    ~ShaderSystem();
    ShaderSystem(const ShaderSystem&) = delete;
    auto operator=(const ShaderSystem&) -> ShaderSystem& = delete;
    ShaderSystem(ShaderSystem&&) = delete;
    auto operator=(ShaderSystem&&) -> ShaderSystem& = delete;

    // Compile a post-process shader and append it to the post chain (after tonemap, before present).
    auto addPostShader(const std::filesystem::path& path, std::string name = {})
        -> std::expected<ShaderEffect*, std::string>;
    // Compile and activate a spatial shader:
    //   auto = the file's hooks decide (vertex and/or surface);
    //   the explicit variants fail if the hook is absent.
    auto setSpatialShader(const std::filesystem::path& path) -> std::expected<ShaderEffect*, std::string>;
    auto setVertexShader(const std::filesystem::path& path, bool bound = false)
        -> std::expected<ShaderEffect*, std::string>;
    auto setMaterialShader(const std::filesystem::path& path) -> std::expected<ShaderEffect*, std::string>;
    auto setMaterialPrograms(const std::vector<std::filesystem::path>& paths) -> std::expected<void, std::string>;
    auto createMaterialInstance(const std::filesystem::path& path)
        -> std::expected<ShaderEffect*, std::string>;
    static auto fileDependencies(const std::filesystem::path& path) -> std::vector<std::filesystem::path>;

    void setCsmShadow(CsmShadow* csm);
    void bindScenePasses(SceneRuntime& scene, View& view);
    void prepareFrame(uint32_t frameSlot);
    void clearPostShaders();
    void clearVertexShader();
    void clearMaterialShader();
    void clearMaterialPrograms() { clearMaterialShader(); }
    void clearAll();

    [[nodiscard]] auto findPost(std::string_view name) const -> ShaderEffect*;
    [[nodiscard]] auto postEffects() const -> std::span<const std::shared_ptr<ShaderEffect>> {
        return posts_;
    }
    [[nodiscard]] auto vertexEffect() const -> ShaderEffect* {
        return vertex_.get();
    }
    [[nodiscard]] auto materialEffect() const -> ShaderEffect* {
        return material_.get();
    }
    [[nodiscard]] auto materialInstances() const -> std::span<const std::shared_ptr<ShaderEffect>> {
        return materialInstances_;
    }
    [[nodiscard]] auto hasMaterialAlpha() const -> bool;
    [[nodiscard]] auto materialProgramCount() const -> size_t {
        return programs_.size();
    }
    [[nodiscard]] auto materialProgramHasVertex(uint32_t slot) const -> bool;
    [[nodiscard]] auto hasDisplacePipeline() const -> bool {
        return static_cast<bool>(displacePipeline_);
    }
    [[nodiscard]] auto displacePipeline() const -> const gfx::Pipeline& {
        return displacePipeline_;
    }
    [[nodiscard]] auto artistParamSlot(uint32_t frameSlot) const -> uint32_t {
        return paramSlots_[frameSlot % kFramesInFlight];
    }
    [[nodiscard]] auto fallbackVertexParamOffset() const -> uint32_t {
        return vertex_ != nullptr ? vertex_->paramOffsetFloats() : 0U;
    }
    [[nodiscard]] auto artistSamplerSlot() const -> uint32_t {
        return samplerSlot_;
    }
    [[nodiscard]] auto materialProgramEffect(const std::filesystem::path& path) -> ShaderEffect*;
    [[nodiscard]] auto vertexBound() const -> bool {
        return vertexBound_;
    }
    [[nodiscard]] auto revision() const -> uint64_t {
        return revision_;
    }
    [[nodiscard]] auto declareMode() const -> bool {
        return ctx_ == nullptr;
    }

    // Declares one compute pass per post effect, in order, reading/writing the LDR image in place.
    void recordPostPasses(rg::RenderGraph& graph, rg::TextureHandle ldr, DeviceRef<GlobalData> globals,
                          gfx::Extent2D extent) const;

    static auto validateFile(const std::filesystem::path& path) -> std::expected<void, std::string>;
    static auto inspectFile(const std::filesystem::path& path) -> std::expected<ShaderFileInfo, std::string>;
    static auto compileFile(const std::filesystem::path& path, ShaderType expected,
                            const Context* ctx, bool raster, bool meshShader,
                            std::shared_ptr<ShaderEffect>& infoOut) -> std::expected<std::vector<uint32_t>, std::string>;

   private:
    auto compileForHook(const std::filesystem::path& path, ShaderType type, bool wantVertex, bool wantSurface,
                        bool bound = false)
        -> std::expected<std::shared_ptr<ShaderEffect>, std::string>;
    auto makeModule(const std::vector<uint32_t>& spirv) -> gfx::ShaderModule;
    auto allocateParamBlock() -> std::optional<uint32_t>;
    auto allocateMaterialParamBlock() -> std::optional<uint32_t>;
    void releaseParamBlock(const ShaderEffect* effect);
    struct MaterialProgram {
        std::filesystem::path path;
        std::shared_ptr<ShaderEffect> base;
        uint32_t slot = 0;
        bool hasVertex = false;
        bool hasSurface = false;
        bool hasAlpha = false;
    };
    auto compileCollectionArtifact(const std::vector<std::filesystem::path>& paths, std::string_view hook,
                                   bool raster, ShaderEffect& effect, std::string_view wrap = {},
                                   bool fallbackVertex = false)
        -> std::expected<std::vector<uint32_t>, std::string>;
    auto compileRtAlphaModules(const std::filesystem::path& path,
                               std::vector<std::pair<std::string, std::vector<uint32_t>>>& out)
        -> std::expected<void, std::string>;
    auto compileRtCollection(const std::vector<std::filesystem::path>& paths, bool fallbackVertex,
                             std::vector<std::pair<std::string, std::vector<uint32_t>>>& out)
        -> std::expected<void, std::string>;
    auto installRtAlphaModules(const std::vector<std::pair<std::string, std::vector<uint32_t>>>& modules,
                               const ShaderEffect* effect) -> std::expected<void, std::string>;
    auto installMaterialRtWrappers() -> std::expected<void, std::string>;
    auto installAlphaWrappers(const std::filesystem::path& path, const ShaderEffect* effect)
        -> std::expected<void, std::string>;
    void clearRtMaterialPasses();
    void waitIdleForPipelineSwap();
    auto programIndexForPath(const std::filesystem::path& path) const -> size_t;

    const Context* ctx_ = nullptr;
    Bindless* bindless_ = nullptr;
    Visbuffer* visbuffer_ = nullptr;
    Shading* shading_ = nullptr;
    CsmShadow* csmShadow_ = nullptr;
    Reflection* reflection_ = nullptr;
    Pgi* pgi_ = nullptr;
    Transparent* transparent_ = nullptr;
    ShadowSun* shadowSun_ = nullptr;
    Transmittance* transmittance_ = nullptr;

    std::vector<std::shared_ptr<ShaderEffect>> posts_;
    std::shared_ptr<ShaderEffect> vertex_;
    std::shared_ptr<ShaderEffect> material_;
    std::vector<MaterialProgram> programs_;
    std::vector<std::shared_ptr<ShaderEffect>> materialInstances_;
    std::vector<std::pair<std::string, std::vector<uint32_t>>> rtAlphaCode_;
    gfx::Pipeline displacePipeline_{};
    bool vertexBound_ = false;
    bool materialFallback_ = false;
    uint64_t revision_ = 1;
    std::array<bool, kArtistParamBlocks> paramBlockUsed_{};
    std::array<Buffer, kFramesInFlight> paramBuffers_{};
    std::array<uint32_t, kFramesInFlight> paramSlots_{};
    gfx::Sampler artistSampler_{};
    uint32_t samplerSlot_ = 0;
    gfx::Pipeline copyPipeline_{};
};
