#pragma once
#include <cstdint>

#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "scene/blas_input.hpp"
#include "scene/scene.hpp"
#include "shared/types.inl"
#include "vkwrapper.hpp"

#include <array>
#include <span>
#include <vector>
#include <volk.h>

constexpr auto alignUp(uint64_t value, uint64_t alignment) -> uint64_t {
    return alignment <= 1 ? value : ((value + alignment - 1) / alignment) * alignment;
}

// A run of consecutive BLAS builds recorded as one build call that share the scratch buffer.
struct BuildBatch {
    size_t first = 0;
    size_t count = 0;
    uint64_t scratchBytes = 0;  // sum of the (already aligned) scratch sizes of its items
};

auto planBuildBatches(std::span<const uint64_t> scratchSizes, uint64_t budget) -> std::vector<BuildBatch>;
auto maxBatchScratch(std::span<const BuildBatch> batches) -> uint64_t;

// Transform3x4 rows are exactly the rows of VkTransformMatrixKHR (row-major 3x4 affine).
auto toVkTransform(const Transform3x4& t) -> VkTransformMatrixKHR;

class SceneCollection;

struct RtRgTlasTargets {
    rg::BufferHandle tlas{};
    rg::BufferHandle scratch{};
};

class RtScene {
   public:
    struct Stats {
        uint32_t blasCount = 0;
        uint64_t blasTriangles = 0;
        uint64_t blasBytesBuilt = 0;  // storage before compaction
        uint64_t blasBytes = 0;       // final storage (after compaction when enabled)
        uint64_t blasScratchBytes = 0;
        uint32_t blasBatches = 0;
        double blasSeconds = 0.0;
        uint32_t tlasInstances = 0;
        uint64_t tlasBytes = 0;
        uint64_t tlasScratchBytes = 0;
        double tlasSeconds = 0.0;  // the initial build (wall clock incl. the wait)
    };

    RtScene(const Context& ctx, Bindless& bindless, UploadContext& upload);
    ~RtScene();
    RtScene(const RtScene&) = delete;
    auto operator=(const RtScene&) -> RtScene& = delete;
    RtScene(RtScene&&) = delete;
    auto operator=(RtScene&&) -> RtScene& = delete;

    void build(const Scene& scene, bool compact = true);
    // Build from a SceneCollection (combines all enabled scenes).
    void build(const SceneCollection& collection, bool compact = true);
    // One BLAS per mesh group (LOD 0), blocking (immediate submits through UploadContext).
    void buildBlas(const Scene& scene, bool compact = true);
    void buildBlas(const SceneCollection& collection, bool compact = true);
    void buildTlas();

    // Entity transforms changed: the next recordTlasBuild() rebuilds the TLAS in place.
    void markDirty() {
        dirty_ = true;
    }
    auto dirty() const -> bool {
        return dirty_;
    }

    auto recordTlasBuild(rg::RenderGraph& graph, const RtRgTlasTargets& targets, uint32_t frameIndex) -> bool;
    auto hasTlas() const -> bool {
        return static_cast<bool>(tlas_);
    }
    auto tlas() const -> VkAccelerationStructureKHR {
        return tlas_.get();
    }
    auto tlasStorageBuffer() const -> const Buffer& {
        return tlasBuffer_;
    }
    // The build scratch buffer (device local, written by the AS build).
    auto tlasScratchBuffer() const -> const Buffer& {
        return tlasScratch_;
    }
    auto rtInstances(uint32_t frameIndex) const -> VkDeviceAddress {
        return rtInstanceBuffers_[frameIndex % kFramesInFlight].addr;
    }
    auto rtInstanceCount() const -> uint32_t {
        return tlasInstanceCount_;
    }
    auto tlasState() const -> const ResourceState& {
        return tlasState_;
    }
    auto scratchState() const -> const ResourceState& {
        return scratchState_;
    }
    auto stats() const -> const Stats& {
        return stats_;
    }

   private:
    void commitTlas(const rg::FinalStates& states, rg::BufferHandle tlas);
    void commitScratch(const rg::FinalStates& states, rg::BufferHandle scratch);
    void buildBlasFromSource(const InstanceSource& source, bool compact);
    void fillInstances(std::span<VkAccelerationStructureInstanceKHR> out, size_t& count) const;
    void fillInstances(const SceneCollection& collection, std::span<VkAccelerationStructureInstanceKHR> out,
                       size_t& count) const;
    void fillRtInstances(std::span<RtInstance> out, size_t& count) const;
    void fillRtInstances(const SceneCollection& collection, std::span<RtInstance> out, size_t& count) const;

    const Context* ctx_;
    Bindless* bindless_;
    UploadContext* upload_;
    const Scene* scene_ = nullptr;
    const SceneCollection* collection_ = nullptr;
    Stats stats_;

    std::vector<Buffer> blasStorage_;
    std::vector<vkw::AccelerationStructure> blas_;
    std::vector<VkDeviceAddress> blasAddress_;  // per mesh group, 0 = no BLAS
    Buffer tlasBuffer_;
    vkw::AccelerationStructure tlas_;
    Buffer tlasScratch_;
    VkDeviceAddress tlasScratchAddress_ = 0;  // tlasScratch_ rounded up to the scratch offset alignment
    std::array<Buffer, kFramesInFlight> instanceBuffers_;
    std::array<Buffer, kFramesInFlight> rtInstanceBuffers_;
    uint32_t tlasInstanceCount_ = 0;
    ResourceState tlasState_;
    ResourceState scratchState_;
    bool dirty_ = false;
};
