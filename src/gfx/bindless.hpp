#pragma once

#include <cstddef>
#include <cstdint>

#include "gfx/api/types.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"

#include <memory>
#include <optional>
#include <vector>

class Bindless;

namespace gfx {
namespace backend::vulkan {
auto vkBindlessSet(const ::Bindless&) -> void*;
auto vkBindlessLayout(const ::Bindless&) -> void*;
}
}

class SlotAllocator {
   public:
    explicit SlotAllocator(uint32_t cap, uint32_t reserved = 0);

    auto alloc() -> std::optional<uint32_t>;
    void free(uint32_t slot);

    void retire(uint32_t slot, uint64_t frame);
    auto collect(uint64_t currentFrame, uint64_t delay) -> std::vector<uint32_t>;
    auto collectAll() -> std::vector<uint32_t>;
    auto retiredCount() const -> size_t {
        return retired_.size();
    }
    [[nodiscard]] auto isActive(uint32_t slot) const -> bool {
        return slot < cap_ && used_[slot] && !retiredFlag_[slot];
    }

   private:
    struct Retired {
        uint32_t slot;
        uint64_t frame;
    };

    uint32_t cap_;
    uint32_t reserved_;
    uint32_t next_;
    std::vector<uint32_t> freed_;
    std::vector<bool> used_;
    std::vector<bool> retiredFlag_;
    std::vector<Retired> retired_;
};

enum class BufferHeapKind : uint32_t {
    Readback = 0,
    GlobalData = 1,
    GPUMesh = 2,
    GPUMaterial = 3,
    Transform3x4 = 4,
    Uint = 5,
    Float4 = 6,
    Float3 = 7,
    Float = 8,
    Meshlet = 9,
    BoundingSphere = 10,
    Aabb = 11,
    Float2 = 12,
    Uint4 = 13,
    Uint2 = 14,
    MeshInstance = 15,
    MeshletInstance = 16,
    MeshInstancesHead = 17,
    WorkExpansionHead = 18,
    MeshletInstancesHead = 19,
    VisbufferDrawCommand = 20,
    CsmData = 21,
    AutoExposureState = 22,
    PgiData = 23,
    PgiProbeState = 24,
    GpuLight = 25,
    RtInstance = 26,
    TransparentDraw = 27,
    SkinJob = 28,
    LayoutCheck = 29,
    ProbePtrs = 30,
    CameraInfo = 31,
    GPUScenePointers = 32,
    LightsRegion = 33,
    CsmCullMeshesPush = 34,
    CsmCullMeshletsPush = 35,
    CsmDrawPush = 36,
    ImguiVertex = 37,
    ArtistParams = 38,
    FogVolume = 39,
    VolumetricData = 40,
    Count = 41,
};

class Bindless {
   public:
    static constexpr uint32_t kMaxSampled = 16384;
    static constexpr uint32_t kMaxSampledCube = 256;
    static constexpr uint32_t kMaxSamplers = 64;
    static constexpr uint32_t kMaxStorage = 4096;
    static constexpr uint32_t kPushConstantBytes = 128;
    static constexpr uint32_t kBufferHeapBindingBase = 4;
    static constexpr uint32_t kSampledCubeBinding =
        kBufferHeapBindingBase + static_cast<uint32_t>(BufferHeapKind::Count);
    static constexpr uint32_t kBufferHeapCaps[static_cast<uint32_t>(BufferHeapKind::Count)] = {
        64, 64, 64, 64, 256, 256, 256, 1024, 256, 64, 64, 64, 64, 64, 256,
        256, 256, 256, 256, 256, 64, 64, 64, 64, 1024, 64, 64, 64, 64, 64,
        64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64};

    Bindless(const gfx::Context& ctx, UploadContext& upload);
    ~Bindless();
    Bindless(const Bindless&) = delete;
    auto operator=(const Bindless&) -> Bindless& = delete;
    Bindless(Bindless&&) = delete;
    auto operator=(Bindless&&) -> Bindless& = delete;

    static constexpr uint64_t kRetireDelay = gfx::kFramesInFlight + 8;

    auto addSampled(const gfx::ImageView& view) -> std::optional<uint32_t>;
    auto addSampledCube(const gfx::ImageView& view) -> std::optional<uint32_t>;
    auto addStorage(const gfx::ImageView& view) -> std::optional<uint32_t>;
    void removeStorage(uint32_t storageIdx);
    auto addSampler(const gfx::Sampler& sampler) -> uint32_t;
    auto addHeapBuffer(BufferHeapKind kind, const gfx::Buffer& buffer, uint64_t byteOffset = 0)
        -> std::optional<uint32_t>;
    void removeHeapBuffer(BufferHeapKind kind, uint32_t slot);
    void setTlas(uint32_t slot, const gfx::AccelerationStructure& tlas);
    void remove(uint32_t sampledIdx);
    void removeCube(uint32_t cubeIdx);

    void advanceFrame(uint64_t frame);
    void flushRetired();

    [[nodiscard]] auto sampledCapacity() const -> uint32_t { return sampledCap_; }
    [[nodiscard]] auto samplerCapacity() const -> uint32_t { return samplerCap_; }
    [[nodiscard]] auto storageCapacity() const -> uint32_t { return storageCap_; }

    [[nodiscard]] auto generation() const -> uint64_t { return generation_; }
    auto sampledViewAt(uint32_t slot) const -> const gfx::ImageView&;
    auto storageViewAt(uint32_t slot) const -> const gfx::ImageView&;
    auto samplerAt(uint32_t slot) const -> const gfx::Sampler&;
    auto heapBufferAt(BufferHeapKind kind, uint32_t slot) const -> const gfx::Buffer&;
    auto heapBufferOffsetAt(BufferHeapKind kind, uint32_t slot) const -> uint64_t;

   private:
    struct Limits {
        uint32_t sampled;
        uint32_t samplers;
        uint32_t storage;
    };
    Bindless(const gfx::Context& ctx, UploadContext& upload, Limits limits);
    void writeSampled(uint32_t slot, const gfx::ImageView& view);
    void writeSampledCube(uint32_t slot, const gfx::ImageView& view);
    void recycle(const std::vector<uint32_t>& slots);

    friend auto gfx::backend::vulkan::vkBindlessSet(const ::Bindless&) -> void*;
    friend auto gfx::backend::vulkan::vkBindlessLayout(const ::Bindless&) -> void*;

    struct Impl;
    std::unique_ptr<Impl> impl_;
    const gfx::Context* ctx_;
    uint32_t sampledCap_;
    uint32_t samplerCap_;
    uint32_t storageCap_;
    uint64_t currentFrame_ = 0;
    SlotAllocator sampled_;
    SlotAllocator sampledCube_{kMaxSampledCube, 1};
    SlotAllocator samplers_;
    SlotAllocator storage_;
    std::vector<SlotAllocator> heapBuffers_;
    gfx::Image fallback_;
    bool accelerationBinding_ = false;
    uint64_t generation_ = 0;
};

inline auto registerHeapBuffer(Bindless* bindless, const BufferHeapKind kind, const gfx::Buffer& buffer,
                               uint32_t& slot, const uint64_t byteOffset = 0) -> void {
    if (slot != 0xFFFFFFFFU && bindless != nullptr) {
        bindless->removeHeapBuffer(kind, slot);
    }
    slot = bindless != nullptr && buffer
               ? bindless->addHeapBuffer(kind, buffer, byteOffset).value_or(0xFFFFFFFFU)
               : 0xFFFFFFFFU;
}
