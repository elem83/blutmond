#pragma once
#include <cstdint>

#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "shared/skinjob.inl"
#include "scene/blas_input.hpp"
#include "scene/scene.hpp"
#include "shared/types.inl"
#include "vkwrapper.hpp"

#include <array>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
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

struct TlasRuntime {
    gfx::AccelerationStructure tlas;
    gfx::DeviceAddress scratch = 0;
    gfx::DeviceAddress instances = 0;
    uint32_t primitiveCount = 0;
    DeviceRef<RtInstance> rtInstances{};
    uint32_t rtInstanceCount = 0;
    bool build = false;
    bool update = false;
};

class MeshArena;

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
        uint32_t tlasBuilds = 0;
        uint32_t tlasUpdates = 0;
        uint32_t tlasGrowths = 0;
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

    void setForceAlphaMasked(bool enabled);

    // Entity transforms changed: the next recordTlasBuild() rebuilds the TLAS in place.
    void markDirty() {
        dirty_ = true;
    }
    auto dirty() const -> bool {
        return dirty_;
    }

    auto recordTlasBuild(rg::RenderGraph& graph, const RtRgTlasTargets& targets, uint32_t slot) -> bool;
    void prepareTlas(const InstanceSource& source, uint32_t frameSlot, uint64_t frameIndex);
    void prepareDynamicBlas(const InstanceSource& source);
    auto recordBlasRefit(rg::RenderGraph& graph) -> std::vector<rg::BufferHandle>;
    void recordSkinCompute(rg::RenderGraph& graph);
    void recordDisplaceCompute(rg::RenderGraph& graph);
    void setSkinJobs(std::span<const SkinJob> jobs);
    void setDisplaceJobs(std::span<const SkinJob> jobs);
    void setDisplaceSlots(std::span<const uint32_t> slots);
    void setDisplacePipeline(const gfx::Pipeline& pipeline, uint32_t artistSlot, uint32_t artistOffset,
                             uint32_t samplerSlot);
    auto skinVertsRefFor(uint32_t slot) const -> DeviceRef<float3>;
    void setArena(MeshArena* arena) { arena_ = arena; }
    auto skinOffsetsRef() const -> DeviceRef<uint> {
        return {.slot = skinVertSlotsSlot_, .elem = 0};
    }
    auto hasDynamicBlas() const -> bool {
        return !dynBlas_.empty();
    }
    auto tlasRuntime(uint32_t frameSlot) const -> const TlasRuntime& {
        return tlasRuntime_[frameSlot % kFramesInFlight];
    }
    auto tlasRegistryDirty() const -> bool {
        return registryDirty_;
    }
    void clearTlasRegistryDirty() {
        registryDirty_ = false;
    }
    auto hasTlas() const -> bool {
        return static_cast<bool>(tlas_[0]);
    }
    auto tlas(uint32_t frameSlot) const -> const gfx::AccelerationStructure& {
        return tlas_[frameSlot % kFramesInFlight];
    }
    auto tlasStorageBuffer(uint32_t frameSlot) const -> const Buffer& {
        return tlasBuffers_[frameSlot % kFramesInFlight];
    }
    // The build scratch buffer (device local, written by the AS build).
    auto tlasScratchBuffer(uint32_t frameSlot) const -> const Buffer& {
        return tlasScratch_[frameSlot % kFramesInFlight];
    }
    auto rtInstances(uint32_t frameIndex) const -> gfx::DeviceAddress {
        return rtInstanceBuffers_[frameIndex % kFramesInFlight].addr;
    }
    auto rtInstanceCount() const -> uint32_t {
        return tlasInstanceCount_;
    }
    auto tlasState(uint32_t frameSlot) const -> const ResourceState& {
        return tlasStates_[frameSlot % kFramesInFlight];
    }
    auto scratchState(uint32_t frameSlot) const -> const ResourceState& {
        return scratchStates_[frameSlot % kFramesInFlight];
    }
    auto stats() const -> const Stats& {
        return stats_;
    }

   private:
    void commitTlas(uint32_t frameSlot, const rg::FinalStates& states, rg::BufferHandle tlas);
    void commitScratch(uint32_t frameSlot, const rg::FinalStates& states, rg::BufferHandle scratch);
    void buildBlasFromSource(const InstanceSource& source, bool compact);
    void ensureDynamicBlas(uint32_t slot, const GPUMesh& mesh, bool opaque);
    void ensureSkinVertCapacity(uint32_t slot);
    void growDynScratch(uint64_t needed);
    void fillInstances(std::span<VkAccelerationStructureInstanceKHR> out, size_t& count) const;
    void fillInstances(const SceneCollection& collection, std::span<VkAccelerationStructureInstanceKHR> out,
                       size_t& count) const;
    void fillRtInstances(std::span<RtInstance> out, size_t& count) const;
    void fillRtInstances(const SceneCollection& collection, std::span<RtInstance> out, size_t& count) const;
    void fillTlasData(const InstanceSource& source, std::vector<VkAccelerationStructureInstanceKHR>& instances,
                      std::vector<RtInstance>& table) const;
    void growTlas(uint32_t required, uint64_t frameIndex, bool allowUpdate);
    void collectTlasRetired(uint64_t frameIndex);

    struct RetiredTlas {
        uint64_t frame = 0;
        Buffer buffer;
        std::optional<gfx::AccelerationStructure> as;
    };

    const Context* ctx_;
    Bindless* bindless_;
    MeshArena* arena_ = nullptr;
    UploadContext* upload_;
    const Scene* scene_ = nullptr;
    const SceneCollection* collection_ = nullptr;
    Stats stats_;

    std::vector<Buffer> blasStorage_;
    std::vector<gfx::AccelerationStructure> blas_;
    std::vector<gfx::DeviceAddress> blasAddress_;
    struct DynBlas {
        Buffer verts;
        uint32_t vertsSlot = 0xFFFFFFFFU;
        Buffer storage;
        gfx::AccelerationStructure blas;
        gfx::DeviceAddress address = 0;
        gfx::DeviceAddress indexAddress = 0;
        uint32_t vertexCount = 0;
        uint32_t primitiveCount = 0;
        uint64_t scratchSize = 0;
        bool opaque = true;
        bool dirty = false;
    };
    std::unordered_map<uint32_t, DynBlas> dynBlas_;
    Buffer dynScratch_;
    uint64_t dynScratchBytes_ = 0;
    Buffer skinVertAddrs_;
    std::vector<uint32_t> skinVertAddrCpu_;
    uint32_t skinVertCapacity_ = 0;
    uint32_t skinVertSlotsSlot_ = 0xFFFFFFFFU;
    Pipeline skinPipeline_;
    Buffer skinJobsBuffer_;
    uint32_t skinJobsSlot_ = 0xFFFFFFFFU;
    std::vector<SkinJob> skinJobsCpu_;
    uint32_t skinJobMaxVerts_ = 0;
    Pipeline displacePipeline_;
    Buffer displaceJobsBuffer_;
    uint32_t displaceJobsSlot_ = 0xFFFFFFFFU;
    std::vector<SkinJob> displaceJobsCpu_;
    uint32_t displaceJobMaxVerts_ = 0;
    std::unordered_set<uint32_t> displaceSlots_;
    uint32_t displaceArtistSlot_ = 0;
    uint32_t displaceArtistOffset_ = 0;
    uint32_t displaceSamplerSlot_ = 0;
    std::array<Buffer, kFramesInFlight> tlasBuffers_;
    std::array<gfx::AccelerationStructure, kFramesInFlight> tlas_;
    std::array<Buffer, kFramesInFlight> tlasScratch_;
    std::array<gfx::DeviceAddress, kFramesInFlight> tlasScratchAddresses_{};
    std::array<Buffer, kFramesInFlight> instanceBuffers_;
    std::array<Buffer, kFramesInFlight> rtInstanceBuffers_;
    std::array<uint32_t, kFramesInFlight> rtInstanceSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
    uint32_t tlasInstanceCount_ = 0;
    std::array<ResourceState, kFramesInFlight> tlasStates_{};
    std::array<ResourceState, kFramesInFlight> scratchStates_{};
    bool dirty_ = false;
    bool forceAlphaMasked_ = false;
    std::array<TlasRuntime, kFramesInFlight> tlasRuntime_{};
    std::vector<RetiredTlas> tlasRetired_;
    std::array<std::vector<RtInstance>, kFramesInFlight> lastTable_;
    std::array<std::vector<VkAccelerationStructureInstanceKHR>, kFramesInFlight> lastInstances_;
    uint32_t tlasCapacity_ = 0;
    bool updatable_ = false;
    std::array<uint32_t, kFramesInFlight> consecutiveUpdates_{};
    bool registryDirty_ = false;
    std::array<bool, kFramesInFlight> forceFullBuild_{};
};
