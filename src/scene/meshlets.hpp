#pragma once
#include <cstddef>
#include <cstdint>

#include "shared/geometry.inl"

#include <vector>

struct MeshInput {
    std::vector<float3> positions;
    std::vector<float3> normals;    // empty or one per position
    std::vector<float2> uvs;        // empty or one per position
    std::vector<float4> colors;
    std::vector<uint4> joints;
    std::vector<float4> weights;
    std::vector<uint4> joints2;
    std::vector<float4> weights2;
    std::vector<std::vector<float3>> morphPositions;
    std::vector<std::vector<float3>> morphNormals;
    std::vector<uint32_t> indices;
};

struct BuiltLod {
    std::vector<std::byte> blob;
    uint32_t meshletCount = 0;
    uint32_t vertexCount = 0;
    uint32_t triangleCount = 0;
    float lodError = 0.0F;
    Aabb aabb{};  // union of the meshlet AABBs
    BoundingSphere sphere{};
    std::vector<uint32_t> primitiveIndices;  // same data as the `primitive` section (indices local to this LOD)
    bool hasUvs = false;
    bool hasNormals = false;
    bool hasColors = false;
    bool hasJoints = false;
    uint32_t morphCount = 0;
    struct Offsets {
        uint64_t meshlets = 0;
        uint64_t bounds = 0;
        uint64_t aabbs = 0;
        uint64_t micro = 0;
        uint64_t indirect = 0;
        uint64_t primitive = 0;
        uint64_t positions = 0;
        uint64_t uvs = 0;
        uint64_t normals = 0;
        uint64_t colors = 0;
        uint64_t joints = 0;
        uint64_t weights = 0;
        uint64_t morphPositions = 0;
        uint64_t morphNormals = 0;
    } offsets;

    auto meshletsView() const -> std::vector<Meshlet>;  // copy of the meshlet section
};

auto buildMeshLods(const MeshInput& input) -> std::vector<BuiltLod>;
