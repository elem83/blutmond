#include "scene/runtime/runtime_core.hpp"

#include <algorithm>
#include <limits>

namespace scene::runtime {

auto RuntimeCore::spawn(const SpawnDesc& desc) -> InstanceHandle {
    InstanceRecord record;
    record.group = desc.group;
    record.material = desc.material;
    record.world = desc.world;
    record.prevWorld = desc.world;
    record.radiusScale = desc.radiusScale;
    record.pending = true;
    record.moved = desc.teleport;
    record.teleport = desc.teleport;
    record.prevFrame = frame_;
    const InstanceHandle handle = instances_.emplace(std::move(record));
    Command cmd;
    cmd.kind = Kind::Spawn;
    cmd.instance = handle;
    cmd.spawn = desc;
    commands_.push_back(cmd);
    markInstancesDirty();
    return handle;
}

void RuntimeCore::despawn(const InstanceHandle handle) {
    Command cmd;
    cmd.kind = Kind::Despawn;
    cmd.instance = handle;
    commands_.push_back(cmd);
}

void RuntimeCore::setTransform(const InstanceHandle handle, const glm::mat4& world, const bool teleport) {
    Command cmd;
    cmd.kind = Kind::Transform;
    cmd.instance = handle;
    cmd.world = world;
    cmd.flag = teleport;
    commands_.push_back(cmd);
}

void RuntimeCore::setLoadedWorld(const InstanceHandle handle, const glm::mat4& world) {
    InstanceRecord* record = instances_.tryGet(handle);
    if (record == nullptr) {
        return;
    }
    if (record->prevFrame != frame_) {
        record->prevWorld = record->world;
        record->prevFrame = frame_;
    }
    record->world = world;
    record->moved = record->world != record->prevWorld;
    record->teleport = false;
    markInstancesDirty();
}

void RuntimeCore::setMaterial(const InstanceHandle handle, const uint32_t materialRow) {
    Command cmd;
    cmd.kind = Kind::Material;
    cmd.instance = handle;
    cmd.value = materialRow;
    commands_.push_back(cmd);
}

void RuntimeCore::setVisible(const InstanceHandle handle, const bool visible) {
    Command cmd;
    cmd.kind = Kind::Visible;
    cmd.instance = handle;
    cmd.flag = visible;
    commands_.push_back(cmd);
}

void RuntimeCore::setCastShadows(const InstanceHandle handle, const bool castShadows) {
    Command cmd;
    cmd.kind = Kind::Shadows;
    cmd.instance = handle;
    cmd.flag = castShadows;
    commands_.push_back(cmd);
}

auto RuntimeCore::addLight(const GpuLight& light) -> LightHandle {
    if (lights_.liveCount() >= MAX_LIGHTS) {
        ++stats_.droppedOverLimit;
        return LightHandle{};
    }
    const LightHandle handle = lights_.emplace(GpuLight{light});
    Command cmd;
    cmd.kind = Kind::AddLight;
    cmd.light = handle;
    commands_.push_back(cmd);
    markLightsDirty();
    return handle;
}

void RuntimeCore::updateLight(const LightHandle handle, const GpuLight& light) {
    Command cmd;
    cmd.kind = Kind::UpdateLight;
    cmd.light = handle;
    cmd.gpuLight = light;
    commands_.push_back(cmd);
}

void RuntimeCore::removeLight(const LightHandle handle) {
    Command cmd;
    cmd.kind = Kind::RemoveLight;
    cmd.light = handle;
    commands_.push_back(cmd);
}

void RuntimeCore::apply(const uint64_t frame) {
    frame_ = frame;
    for (const Command& cmd : commands_) {
        switch (cmd.kind) {
            case Kind::Spawn: {
                InstanceRecord* record = instances_.tryGet(cmd.instance);
                if (record == nullptr) {
                    ++stats_.droppedStale;
                    break;
                }
                record->pending = false;
                record->prevWorld = record->world;
                record->prevFrame = frame;
                markInstancesDirty();
                ++stats_.applied;
                break;
            }
            case Kind::Despawn: {
                const InstanceRecord* record = instances_.tryGet(cmd.instance);
                if (record == nullptr || record->loaded) {
                    ++stats_.droppedStale;
                    break;
                }
                instances_.destroy(cmd.instance);
                markInstancesDirty();
                ++stats_.applied;
                break;
            }
            case Kind::Transform: {
                InstanceRecord* record = instances_.tryGet(cmd.instance);
                if (record == nullptr || record->loaded) {
                    ++stats_.droppedStale;
                    break;
                }
                if (record->prevFrame != frame) {
                    record->prevWorld = record->world;
                    record->prevFrame = frame;
                }
                record->world = cmd.world;
                record->teleport = record->teleport || cmd.flag;
                record->moved = record->teleport || (record->world != record->prevWorld);
                markInstancesDirty();
                ++stats_.applied;
                break;
            }
            case Kind::Material: {
                InstanceRecord* record = instances_.tryGet(cmd.instance);
                if (record == nullptr || record->loaded) {
                    ++stats_.droppedStale;
                    break;
                }
                record->material = cmd.value;
                markInstancesDirty();
                ++stats_.applied;
                break;
            }
            case Kind::Visible: {
                InstanceRecord* record = instances_.tryGet(cmd.instance);
                if (record == nullptr || record->loaded) {
                    ++stats_.droppedStale;
                    break;
                }
                record->visible = cmd.flag;
                markInstancesDirty();
                ++stats_.applied;
                break;
            }
            case Kind::Shadows: {
                InstanceRecord* record = instances_.tryGet(cmd.instance);
                if (record == nullptr || record->loaded) {
                    ++stats_.droppedStale;
                    break;
                }
                record->castShadows = cmd.flag;
                markInstancesDirty();
                ++stats_.applied;
                break;
            }
            case Kind::AddLight: {
                if (lights_.tryGet(cmd.light) == nullptr) {
                    ++stats_.droppedStale;
                    break;
                }
                markLightsDirty();
                ++stats_.applied;
                break;
            }
            case Kind::UpdateLight: {
                GpuLight* light = lights_.tryGet(cmd.light);
                if (light == nullptr) {
                    ++stats_.droppedStale;
                    break;
                }
                *light = cmd.gpuLight;
                markLightsDirty();
                ++stats_.applied;
                break;
            }
            case Kind::RemoveLight: {
                if (lights_.tryGet(cmd.light) == nullptr) {
                    ++stats_.droppedStale;
                    break;
                }
                lights_.destroy(cmd.light);
                markLightsDirty();
                ++stats_.applied;
                break;
            }
        }
    }
    commands_.clear();
}

void RuntimeCore::packIfDirty() {
    if (instancesDirty_) {
        packed_.clear();
        packed_.reserve(instances_.liveCount());
        for (uint32_t i = 0; i < instances_.capacity(); ++i) {
            const InstanceRecord* record = instances_.liveAt(i);
            if (record == nullptr || record->pending || !record->visible) {
                continue;
            }
            packed_.push_back({.slot = i,
                               .group = record->group,
                               .material = record->material,
                               .flags = record->castShadows ? 1U : 0U,
                               .radiusScale = record->radiusScale,
                               .world = record->world});
        }
        instancesDirty_ = false;
    }
    if (lightsDirty_) {
        packedLights_.clear();
        packedLights_.reserve(lights_.liveCount());
        for (uint32_t i = 0; i < lights_.capacity(); ++i) {
            if (const GpuLight* light = lights_.liveAt(i); light != nullptr) {
                packedLights_.push_back(*light);
            }
        }
        lightsDirty_ = false;
    }
}

void RuntimeCore::reset() {
    instances_.clear();
    lights_.clear();
    commands_.clear();
    packed_.clear();
    packedLights_.clear();
    stats_ = {};
    instancesDirty_ = true;
    lightsDirty_ = true;
    frame_ = 0;
}

auto RuntimeCore::insertLoadedInstance(const InstanceRecord& record) -> InstanceHandle {
    InstanceRecord copy = record;
    copy.loaded = true;
    copy.pending = false;
    copy.moved = false;
    copy.prevFrame = frame_;
    InstanceHandle handle = instances_.emplace(std::move(copy));
    markInstancesDirty();
    return handle;
}

auto RuntimeCore::insertLoadedLight(const GpuLight& light) -> LightHandle {
    const LightHandle handle = lights_.emplace(GpuLight{light});
    markLightsDirty();
    return handle;
}

}
