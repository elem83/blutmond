#pragma once
#include <cstdint>

#include "core/instance_source.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/resources.hpp"
#include "render/hiz.hpp"
#include "shared/cull.inl"
#include "vkwrapper.hpp"

#include <array>
#include <glm/glm.hpp>
#include <span>
#include <vector>

auto selectLod(const Aabb& aabb, const glm::mat4& world, const CameraInfo& camera, std::span<const float> lodErrors,
               float pixelErrorThreshold, float viewportHeight = 1080.0F) -> uint;

auto selectLod(const Aabb& aabb, const glm::mat4& world, const CameraInfo& camera, float lodError, uint lodCount,
               float pixelErrorThreshold, float viewportHeight = 1080.0F) -> uint;

auto worldRadiusScale(const glm::mat4& world) -> float;

auto buildMeshInstances(const InstanceSource& source, const CameraInfo& camera, float pixelErrorThreshold,
                        float viewportHeight = 1080.0F) -> std::vector<MeshInstance>;

auto maxMeshletsPerMesh(std::span<const MeshInstance> instances, std::span<const GPUMesh> meshes) -> uint32_t;

constexpr auto drawGroupsY(uint32_t begin, uint32_t count) -> uint32_t {
    return count > begin ? (count - begin + DRAW_LIST_WIDTH - 1U) / DRAW_LIST_WIDTH : 0U;
}

struct CullRgBuffers {
    rg::BufferHandle work{};
    rg::BufferHandle meshlets{};
    rg::BufferHandle bits{};
    rg::BufferHandle commands{};
    rg::BufferHandle stats{};
};

// The rg inputs of the culling passes.
struct CullRgInputs {
    DeviceRef<GlobalData> globals{};        // GlobalData (render/globals.hpp)
    DeviceRef<MeshInstancesHead> meshInstances{};
    uint32_t meshInstanceCount = 0;     // sizes the cull_meshes dispatch; clamped to CullPasses::maxMeshInstances()
    uint32_t maxMeshletsPerMesh = 0;    // sizes the first-pass bit key; 0 is treated as 1
    uint32_t settings = 0;              // CULL_SETTING_*; CULL_SETTING_HIZ needs `hiz` below
    std::optional<rg::TextureHandle> hiz{};  // the pyramid the occlusion pass reads
    uint32_t hizMips = 0;                     // its mip count (the read covers all of them)
    uint32_t capacity = 0;              // meshlet instance capacity override; 0 = MESHLET_INSTANCE_CAPACITY
    std::span<const rg::BufferHandle> readBuffers{};  // graph buffers the culling shaders read
};

class CullPasses {
   public:
    // `maxMeshInstances`: capacity of the work expansion args (one per surviving mesh instance).
    CullPasses(const Context& ctx, Bindless& bindless, uint32_t maxMeshInstances = MAX_ENTITIES);
    // Declare mode: no device objects; keeps the work-expansion capacity for dispatch sizing.
    CullPasses(frame::CreateMode mode, uint32_t maxMeshInstances = MAX_ENTITIES);

    void record(rg::RenderGraph& graph, const CullRgBuffers& buffers, const CullRgInputs& inputs, int pass);

    struct Outputs {
        ResId work = 0;
        ResId meshlets = 0;  // MeshletInstancesHead + instances + both lists
        ResId bits = 0;
        ResId commands = 0;  // four VisbufferDrawCommand (indirect draw args), see commandOffset
        ResId stats = 0;     // Readback counters of this frame (pass 2), see shared/globals.inl
    };
    // Graph ids of this frame's buffers (valid after record(.., 1)).
    auto outputs() const -> const Outputs& {
        return ids_;
    }

    auto maxMeshInstances() const -> uint32_t {
        return maxMeshInstances_;
    }
    // Byte sizes of the registry entries, for the declare-mode (device-less) description.
    static constexpr uint32_t kOwnersCapacity = MAX_DISPATCH_GROUPS * CULL_MESHLETS_GROUP_SIZE;
    static constexpr auto workBufferSize(uint32_t maxMeshInstances) -> gfx::DeviceSize {
        return kWorkHeadBytes + gfx::DeviceSize{maxMeshInstances} * sizeof(uint2) +
               gfx::DeviceSize{kOwnersCapacity} * sizeof(uint32_t);
    }
    static constexpr auto meshletBufferSize() -> gfx::DeviceSize {
        return listOffset(2);
    }
    static constexpr auto bitsBufferSize() -> gfx::DeviceSize {
        return gfx::DeviceSize{FIRST_PASS_BITFIELD_WORDS} * sizeof(uint32_t);
    }
    static constexpr auto commandBufferSize() -> gfx::DeviceSize {
        return kCommandBytes;
    }
    static constexpr auto statsBufferSize() -> gfx::DeviceSize {
        return sizeof(Readback);
    }
    // Buffers / device addresses for the passes that consume the culling result.
    auto workBuffer() const -> const Buffer& {
        return work_;
    }
    auto meshletBuffer() const -> const Buffer& {
        return meshlets_;
    }
    auto commandBuffer() const -> const Buffer& {
        return commands_;
    }
    auto meshletInstancesHead() const -> DeviceRef<MeshletInstancesHead> {
        return {.slot = meshletHeadSlot_, .elem = 0};
    }
    auto workRef() const -> DeviceRef<WorkExpansionHead> {
        return {.slot = workHeadSlot_, .elem = 0};
    }
    auto bitsRef() const -> DeviceRef<uint> {
        return {.slot = bitsSlot_, .elem = 0};
    }
    auto commandsRef() const -> DeviceRef<VisbufferDrawCommand> {
        return {.slot = commandsSlot_, .elem = 0};
    }
    auto rasterCommandsRef() const -> DeviceRef<uint> {
        return {.slot = commandsUintSlot_,
                .elem = static_cast<uint32_t>(VISBUFFER_RASTER_COMMAND_OFFSET / sizeof(uint32_t))};
    }
    auto statsBuffer() const -> const Buffer& {
        return stats_;
    }
    auto statsRef() const -> DeviceRef<Readback> {
        return {.slot = statsSlot_, .elem = 0};
    }
    // The other buffers of the chain (the renderer imports them for the rg tail).
    auto bitsBuffer() const -> const Buffer& {
        return bits_;
    }
    // CULL_SETTING_* of the last record() call (the draw passes need them too).
    auto settings() const -> uint32_t {
        return settings_;
    }
    static constexpr auto commandOffset(uint32_t pass, uint32_t list) -> gfx::DeviceSize {
        return static_cast<gfx::DeviceSize>((pass - 1U) * 2U + list) * sizeof(VisbufferDrawCommand);
    }
    static constexpr auto rasterCommandOffset(uint32_t pass, uint32_t list) -> gfx::DeviceSize {
        return VISBUFFER_RASTER_COMMAND_OFFSET +
               static_cast<gfx::DeviceSize>((pass - 1U) * 2U + list) * VISBUFFER_RASTER_COMMAND_STRIDE;
    }
    static constexpr gfx::DeviceSize kCommandBytes = 4 * sizeof(VisbufferDrawCommand) + VISBUFFER_RASTER_COMMAND_BYTES;
    // Byte layout of the meshlet buffer (head, instances, list 0, list 1).
    static constexpr gfx::DeviceSize kMeshletHeadBytes = 64;
    static constexpr gfx::DeviceSize kInstancesOffset = kMeshletHeadBytes;
    static constexpr auto listOffset(uint32_t list) -> gfx::DeviceSize {
        return kInstancesOffset + (gfx::DeviceSize{MESHLET_INSTANCE_CAPACITY} * sizeof(MeshletInstance)) +
               (gfx::DeviceSize{list} * MESHLET_INSTANCE_CAPACITY * sizeof(uint32_t));
    }
    static constexpr gfx::DeviceSize kWorkHeadBytes = 40;

   private:
    Bindless* bindless_;
    uint32_t maxMeshInstances_;
    Buffer work_;
    Buffer meshlets_;
    Buffer bits_;
    Buffer commands_;
    Buffer stats_;
    uint32_t statsSlot_ = 0xFFFFFFFFU;
    uint32_t workHeadSlot_ = 0xFFFFFFFFU;
    uint32_t workUint2Slot_ = 0xFFFFFFFFU;
    uint32_t workUintSlot_ = 0xFFFFFFFFU;
    uint32_t meshletHeadSlot_ = 0xFFFFFFFFU;
    uint32_t meshletInstanceSlot_ = 0xFFFFFFFFU;
    uint32_t meshletsUintSlot_ = 0xFFFFFFFFU;
    uint32_t bitsSlot_ = 0xFFFFFFFFU;
    uint32_t commandsSlot_ = 0xFFFFFFFFU;
    uint32_t commandsUintSlot_ = 0xFFFFFFFFU;
    Pipeline cullMeshes_;
    Pipeline cullMeshlets_;
    Pipeline writeCommands_;

    uint32_t settings_ = 0;
    Outputs ids_;
    bool loggedTruncation_ = false;  // each warning is printed once, not every frame
    bool loggedUntracked_ = false;
};
