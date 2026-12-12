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
#include <volk.h>

inline constexpr VkFormat kCsmDepthFormat = VK_FORMAT_D32_SFLOAT;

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
    VkDeviceAddress globals = 0;
    VkDeviceAddress meshInstances = 0;
    uint32_t meshInstanceCount = 0;
    uint32_t maxMeshletsPerMesh = 0;
    uint32_t settings = 0;
    VkDeviceAddress instanceMaterials = 0;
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

    void resize(VkExtent2D extent) override;

    void record(rg::RenderGraph& graph, const CsmRgTargets& targets, const CsmRgInputs& in);
    auto prepare(uint32_t frameSlot, const CsmFitParams& ignored) -> VkDeviceAddress;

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
    auto dataAddressForSlot(uint32_t slot) const -> VkDeviceAddress {
        if (ctx_ == nullptr) {
            return 0x2000U + static_cast<VkDeviceAddress>(slot % kFramesInFlight) * sizeof(CsmData);
        }
        return data_[slot % kFramesInFlight].addr;
    }
    auto ringAddress(uint32_t frameSlot) const -> VkDeviceAddress {
        return dataAddressForSlot(frameSlot);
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
    vkw::Sampler sampler_;
    uint32_t samplerSlot_ = 0;

    Buffer work_;
    Buffer meshlets_;
    Buffer commands_;
    std::array<Buffer, kFramesInFlight> data_{};

    vkw::Pipeline cullMeshes_;
    vkw::Pipeline cullMeshlets_;
    vkw::Pipeline writeCommands_;
    vkw::Pipeline opaque_;
    vkw::Pipeline masked_;
    vkw::Pipeline rasterOpaque_;
    vkw::Pipeline rasterMasked_;

    VkDeviceAddress workAddr_ = 0;
    VkDeviceAddress meshletsAddr_ = 0;
    VkDeviceAddress commandsAddr_ = 0;
};
