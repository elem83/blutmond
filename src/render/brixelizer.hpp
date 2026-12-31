#pragma once

#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/resources.hpp"
#include "shared/brixelizer.inl"

#include <array>
#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <vector>

struct BrixelizerMeshDesc {
    const Buffer* positions = nullptr;
    const Buffer* indices = nullptr;
    uint32_t vertexOffsetBytes = 0;
    uint32_t vertexStrideBytes = 12;
    uint32_t vertexCount = 0;
    uint32_t indexOffsetBytes = 0;
    uint32_t triangleCount = 0;
    bool index16 = false;
    glm::mat4 transform{1.0F};
    glm::vec3 aabbMin{0.0F};
    glm::vec3 aabbMax{0.0F};
};

class Brixelizer {
   public:
    Brixelizer(const Context& ctx, Bindless& bindless, const glm::vec3& center, uint32_t cascadeCount = 3U,
               float baseVoxelSize = 0.25F);
    ~Brixelizer();

    Brixelizer(const Brixelizer&) = delete;
    auto operator=(const Brixelizer&) -> Brixelizer& = delete;

    auto available() const -> bool {
        return available_;
    }

    auto setStaticScene(const std::vector<BrixelizerMeshDesc>& meshes) -> bool;
    auto update(gfx::CommandEncoder& cmd, uint32_t frameIndex, const glm::vec3& center) -> bool;
    auto tracePush(DeviceRef<GlobalData> globals) const -> BrixPgiTracePush;
    auto tracePipeline() const -> const Pipeline& {
        return tracePipeline_;
    }

    auto cascadeCount() const -> uint32_t {
        return cascadeCount_;
    }
    auto ready() const -> bool {
        return available_ && updated_;
    }

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const Context* ctx_ = nullptr;
    Bindless* bindless_ = nullptr;
    bool available_ = false;
    bool updated_ = false;
    uint32_t cascadeCount_ = 0;
    glm::vec3 lastCenter_{0.0F};
    uint32_t updateCount_ = 0;
    Image sdfAtlas_{};
    Sampler sdfSampler_{};
    Buffer brickAabbs_{};
    Buffer contextInfoBuf_{};
    Buffer scratchBuf_{};
    std::array<Buffer, BRIX_MAX_CASCADES> aabbTrees_{};
    std::array<Buffer, BRIX_MAX_CASCADES> brickMaps_{};
    uint32_t sdfAtlasSlot_ = 0xFFFFFFFFU;
    uint32_t sdfSamplerSlot_ = 0xFFFFFFFFU;
    uint32_t brickAabbsSlot_ = 0xFFFFFFFFU;
    uint32_t contextInfoSlot_ = 0xFFFFFFFFU;
    std::array<BrixCascadeSlots, BRIX_MAX_CASCADES> cascadeSlots_{};
    Pipeline tracePipeline_{};
};
