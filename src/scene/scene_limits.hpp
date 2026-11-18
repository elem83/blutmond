#pragma once
#include <cstdint>

#include "shared/scene.inl"

#include <algorithm>
#include <span>
#include <vector>

struct SceneLimits {
    uint32_t maxGroups = MAX_MESHES / MAX_LODS;  // GPUMesh slots are group * MAX_LODS + lod
    uint32_t maxMaterials = MAX_MATERIALS;
    uint32_t maxEntities = MAX_ENTITIES;
};

constexpr uint32_t kDroppedGroup = 0xFFFFFFFFU;

struct CountLimit {
    uint32_t kept = 0;
    uint64_t dropped = 0;
};

// Keeps the first `limit` of `count` items.
inline auto limitCount(uint64_t count, uint32_t limit) -> CountLimit {
    const uint64_t kept = std::min<uint64_t>(count, limit);
    return {.kept = static_cast<uint32_t>(kept), .dropped = count - kept};
}

// A material index that does not exist in the kept materials becomes the default material (0).
inline auto clampMaterialIndex(uint32_t index, uint32_t keptMaterials) -> uint32_t {
    return index < keptMaterials ? index : 0U;
}

struct GroupRemap {
    std::vector<uint32_t> newIndex;  // per input group: compact index, or kDroppedGroup
    uint32_t kept = 0;
    uint32_t droppedEmpty = 0;      // no LOD at all (build failed): an entity must never point at an all-zero LOD 0
    uint32_t droppedOverLimit = 0;  // beyond maxGroups
};

inline auto buildGroupRemap(std::span<const uint8_t> lodCounts, uint32_t maxGroups) -> GroupRemap {
    GroupRemap r;
    r.newIndex.assign(lodCounts.size(), kDroppedGroup);
    for (size_t i = 0; i < lodCounts.size(); ++i) {
        if (lodCounts[i] == 0) {
            ++r.droppedEmpty;
        } else if (r.kept >= maxGroups) {
            ++r.droppedOverLimit;
        } else {
            r.newIndex[i] = r.kept++;
        }
    }
    return r;
}

struct EntityFilter {
    std::vector<uint32_t> kept;     // indices into the input entity list, in order
    std::vector<uint32_t> groups;   // remapped mesh group of each kept entity
    uint64_t droppedNoGroup = 0;    // group dropped or index out of range
    uint64_t droppedOverLimit = 0;  // beyond maxEntities
};

inline auto filterEntities(std::span<const uint32_t> entityGroups, std::span<const uint32_t> groupRemap,
                           uint32_t maxEntities) -> EntityFilter {
    EntityFilter f;
    for (size_t i = 0; i < entityGroups.size(); ++i) {
        const uint32_t g = entityGroups[i];
        if (g >= groupRemap.size() || groupRemap[g] == kDroppedGroup) {
            ++f.droppedNoGroup;
        } else if (f.kept.size() >= maxEntities) {
            ++f.droppedOverLimit;
        } else {
            f.kept.push_back(static_cast<uint32_t>(i));
            f.groups.push_back(groupRemap[g]);
        }
    }
    return f;
}

struct BlendDecision {
    uint32_t flags = 0;      // GPUMaterial::flags to upload: ALPHA_DISCARD added for BLEND, the original bits kept
    bool blend = false;      // the material is alpha-BLEND (counted / logged by the caller)
    bool invisible = false;  // BLEND and base_color.a < alpha_cutoff (or NaN): no pixel can pass
};

inline auto decideBlendMaterial(uint32_t flags, float baseAlpha, float alphaCutoff) -> BlendDecision {
    BlendDecision d;
    d.flags = flags;
    if ((flags & MATERIAL_FLAG_BLEND) == 0) {
        return d;
    }
    d.blend = true;
    d.flags |= MATERIAL_FLAG_ALPHA_DISCARD;
    d.invisible = !(baseAlpha >= alphaCutoff && alphaCutoff <= 1.0F);  // `!(x >= y)` also catches NaN
    return d;
}

inline auto hideEntitiesOfGroups(std::span<uint32_t> entityGroups, std::span<const uint8_t> hidden) -> uint64_t {
    uint64_t n = 0;
    for (uint32_t& g : entityGroups) {
        if (g < hidden.size() && hidden[g] != 0) {
            g = kDroppedGroup;
            ++n;
        }
    }
    return n;
}
