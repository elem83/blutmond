#pragma once
#include <cstdint>

#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/csm_math.hpp"
#include "render/cull.hpp"
#include "shared/csm.inl"
#include "vkwrapper.hpp"

#include <array>
#include <glm/glm.hpp>
#include <optional>

class ShaderEffect;

inline constexpr gfx::Format kCsmDepthFormat = gfx::Format::D32Sfloat;

struct CsmOptions {
    uint32_t size = 2048;
    uint32_t cascades = 4;
    float distance = 0.0F;
    bool hard = false;
};

struct CsmRgTargets {
    std::array<rg::TextureHandle, CSM_MAX_CASCADES> depth{};
    rg::BufferHandle work{};
    rg::BufferHandle meshlets{};
    rg::BufferHandle commands{};
    rg::BufferHandle data{};
};

struct CsmRgInputs {
    DeviceRef<GlobalData> globals{};
    DeviceRef<MeshInstancesHead> meshInstances{};
    uint32_t meshInstanceCount = 0;
    uint32_t maxMeshletsPerMesh = 0;
    uint32_t settings = 0;
    DeviceRef<uint> instanceMaterials{};
    uint32_t frameSlot = 0;
    glm::mat4 cameraViewProj{1.0F};
    glm::vec3 sunDirection{0.0F, 1.0F, 0.0F};
    float cameraNear = 0.1F;
    float sceneDistance = 0.0F;
    glm::vec3 sceneMin{};
    glm::vec3 sceneMax{};
    bool hasSceneBounds = false;
};

class CsmShadow final : public ScreenResources {
   public:
    CsmShadow(const Context& ctx, Bindless& bindless, const CsmOptions& options);
    CsmShadow(frame::CreateMode mode, const CsmOptions& options);
    ~CsmShadow() override;

    void resize(gfx::Extent2D extent) override;
    void setVertexShader(const Context& ctx, const Bindless& bindless, const gfx::ShaderModule& module,
                         const ShaderEffect* effect);
    void clearVertexShader();
    [[nodiscard]] auto hasVertexShader() const -> bool {
        return vertexEffect_ != nullptr;
    }

    void record(rg::RenderGraph& graph, const CsmRgTargets& targets, const CsmRgInputs& in);
    auto prepare(uint32_t frameSlot, const CsmFitParams& ignored) -> DeviceRef<CsmData>;
    void updateSchedule(const CsmRgInputs& in);

    auto dataBuffer() const -> const Buffer& {
        return data_[0];
    }
    auto dataBufferAt(uint32_t slot) const -> const Buffer& {
        return data_[slot % kFramesInFlight];
    }
    auto workBuffer() const -> const Buffer& {
        return work_;
    }
    auto meshletBuffer() const -> const Buffer& {
        return meshlets_;
    }
    auto commandBuffer() const -> const Buffer& {
        return commands_;
    }
    auto depthImage(uint32_t cascade) const -> const Image& {
        return depth_[cascade];
    }
    auto depthSlot(uint32_t cascade) const -> uint32_t {
        return depthSlots_[cascade];
    }
    auto cascadeCount() const -> uint32_t {
        return cascadeCount_;
    }
    auto size() const -> uint32_t {
        return size_;
    }
    auto samplerSlot() const -> uint32_t {
        return samplerSlot_;
    }
    auto dataRefForSlot(uint32_t slot) const -> DeviceRef<CsmData> {
        return {.slot = dataSlots_[slot % kFramesInFlight], .elem = 0};
    }

   private:
    void createTargets();
    void releaseSlots();
    void setDepthSlots(CsmData& data) const;

    const Context* ctx_ = nullptr;
    Bindless* bindless_ = nullptr;
    CsmOptions options_{};
    uint32_t size_ = 2048;
    uint32_t cascadeCount_ = 4;
    bool raster_ = false;

    std::array<Image, CSM_MAX_CASCADES> depth_{};
    std::array<uint32_t, CSM_MAX_CASCADES> depthSlots_{};
    std::array<CsmCascade, CSM_MAX_CASCADES> cachedCascades_{};
    std::array<bool, CSM_MAX_CASCADES> cascadeValid_{};
    std::array<bool, CSM_MAX_CASCADES> dirty_{};
    glm::vec3 cachedSun_{0.0F};
    uint32_t cachedInstanceCount_ = 0;
    uint32_t roundRobinCursor_ = 1;
    Sampler sampler_;
    uint32_t samplerSlot_ = 0;

    Buffer work_;
    Buffer meshlets_;
    Buffer commands_;
    std::array<Buffer, kFramesInFlight> data_{};

    Pipeline cullMeshes_;
    Pipeline cullMeshlets_;
    Pipeline writeCommands_;
    Pipeline opaque_;
    Pipeline masked_;
    Pipeline rasterOpaque_;
    Pipeline rasterMasked_;
    Pipeline opaqueCustom_;
    Pipeline maskedCustom_;
    Pipeline rasterOpaqueCustom_;
    Pipeline rasterMaskedCustom_;
    const ShaderEffect* vertexEffect_ = nullptr;

    uint32_t workHeadSlot_ = 0xFFFFFFFFU;
    uint32_t workUint2Slot_ = 0xFFFFFFFFU;
    uint32_t workUintSlot_ = 0xFFFFFFFFU;
    uint32_t meshletHeadSlot_ = 0xFFFFFFFFU;
    uint32_t meshletInstanceSlot_ = 0xFFFFFFFFU;
    uint32_t meshletsUintSlot_ = 0xFFFFFFFFU;
    uint32_t commandsSlot_ = 0xFFFFFFFFU;
    uint32_t commandsUintSlot_ = 0xFFFFFFFFU;
    std::array<uint32_t, kFramesInFlight> dataSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
};
