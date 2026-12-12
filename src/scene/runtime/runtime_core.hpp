#pragma once
#include <cstdint>
#include <glm/glm.hpp>
#include <span>
#include <vector>

#include "scene/runtime/handles.hpp"
#include "shared/lights.inl"

namespace scene::runtime {

inline constexpr uint32_t kUseMeshMaterial = 0xFFFFFFFFU;

struct InstanceRecord {
    uint32_t group = 0;
    uint32_t material = kUseMeshMaterial;
    glm::mat4 world{1.0F};
    glm::mat4 prevWorld{1.0F};
    float radiusScale = 1.0F;
    bool visible = true;
    bool castShadows = true;
    bool loaded = false;
    bool pending = false;
    bool moved = false;
    bool teleport = false;
    uint64_t prevFrame = UINT64_MAX;
};

struct CommandStats {
    uint32_t applied = 0;
    uint32_t droppedStale = 0;
    uint32_t droppedConflict = 0;
    uint32_t droppedOverLimit = 0;
};

struct SpawnDesc {
    uint32_t group = 0;
    uint32_t material = kUseMeshMaterial;
    glm::mat4 world{1.0F};
    float radiusScale = 1.0F;
    bool teleport = false;
};

struct LightDesc {
    GpuLight light{};
};

struct PackedInstance {
    uint32_t slot = 0;
    uint32_t group = 0;
    uint32_t material = kUseMeshMaterial;
    uint32_t flags = 1;
    float radiusScale = 1.0F;
    glm::mat4 world{1.0F};
};

class RuntimeCore {
   public:
    auto spawn(const SpawnDesc& desc) -> InstanceHandle;
    void despawn(InstanceHandle handle);
    void setTransform(InstanceHandle handle, const glm::mat4& world, bool teleport = false);
    void setLoadedWorld(InstanceHandle handle, const glm::mat4& world);
    void setMaterial(InstanceHandle handle, uint32_t materialRow);
    void setVisible(InstanceHandle handle, bool visible);
    void setCastShadows(InstanceHandle handle, bool castShadows);

    auto addLight(const GpuLight& light) -> LightHandle;
    void updateLight(LightHandle handle, const GpuLight& light);
    void removeLight(LightHandle handle);

    void apply(uint64_t frame);

    auto instance(InstanceHandle handle) const -> const InstanceRecord* {
        return instances_.tryGet(handle);
    }
    auto instance(InstanceHandle handle) -> InstanceRecord* {
        return instances_.tryGet(handle);
    }
    auto light(LightHandle handle) const -> const GpuLight* {
        return lights_.tryGet(handle);
    }
    auto liveLightCount() const -> uint32_t {
        return static_cast<uint32_t>(lights_.liveCount());
    }
    auto stats() const -> const CommandStats& {
        return stats_;
    }

    void packIfDirty();
    auto packedInstances() const -> std::span<const PackedInstance> {
        return packed_;
    }
    auto packedLights() const -> std::span<const GpuLight> {
        return packedLights_;
    }
    auto instancesDirty() const -> bool {
        return instancesDirty_;
    }
    auto lightsDirty() const -> bool {
        return lightsDirty_;
    }
    void clearDirty() {
        instancesDirty_ = false;
        lightsDirty_ = false;
    }
    auto instanceTable() -> SlotTable<InstanceRecord, InstanceHandle>& {
        return instances_;
    }

    void reset();

    auto insertLoadedInstance(const InstanceRecord& record) -> InstanceHandle;
    auto insertLoadedLight(const GpuLight& light) -> LightHandle;

   private:
    enum class Kind : uint8_t { Spawn, Despawn, Transform, Material, Visible, Shadows, AddLight, UpdateLight, RemoveLight };
    struct Command {
        Kind kind = Kind::Spawn;
        InstanceHandle instance{};
        LightHandle light{};
        SpawnDesc spawn{};
        glm::mat4 world{1.0F};
        GpuLight gpuLight{};
        uint32_t value = 0;
        bool flag = false;
    };

    void markInstancesDirty() {
        instancesDirty_ = true;
    }
    void markLightsDirty() {
        lightsDirty_ = true;
    }

    SlotTable<InstanceRecord, InstanceHandle> instances_;
    SlotTable<GpuLight, LightHandle> lights_;
    std::vector<Command> commands_;
    std::vector<PackedInstance> packed_;
    std::vector<GpuLight> packedLights_;
    CommandStats stats_;
    bool instancesDirty_ = true;
    bool lightsDirty_ = true;
    uint64_t frame_ = 0;
};

}
