#pragma once
#include <cstdint>

#include "scene/meshlets.hpp"

struct BlasGeometry {
    uint32_t vertexCount = 0;     // entries of the positions section
    uint32_t primitiveCount = 0;  // triangles of the index section
    uint64_t vertexOffset = 0;    // BYTE offset of the positions section inside the blob
    uint64_t indexOffset = 0;     // BYTE offset of the primitive index section inside the blob
};

inline auto blasGeometryDesc(const BuiltLod& lod) -> BlasGeometry {
    return {.vertexCount = lod.vertexCount,
            .primitiveCount = lod.triangleCount,
            .vertexOffset = lod.offsets.positions,
            .indexOffset = lod.offsets.primitive};
}
