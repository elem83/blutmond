#pragma once
#include "types.inl"

#ifdef __SLANG__
static const uint MAX_MESHLET_VERTICES = 64;
static const uint MAX_MESHLET_TRIANGLES = 64;
static const uint MAX_LODS = 16;
#else
constexpr uint MAX_MESHLET_VERTICES = 64;
constexpr uint MAX_MESHLET_TRIANGLES = 64;
constexpr uint MAX_LODS = 16;
#endif

struct Meshlet {
    uint indirect_vertex_offset;
    uint micro_indices_offset;
    uint vertex_count;
    uint triangle_count;
};

struct BoundingSphere {
    float3 center;
    float radius;
};

struct Aabb {
    float3 min;
    float3 max;
};

struct GPUMesh {
    uint material_index;
    uint meshlet_count;
    uint vertex_count;
    uint primitive_count;
    float lod_error;  // object-space units (positions' units): extent-relative error * mesh scale; 0 for LOD 0
    Aabb aabb;
    BoundingSphere bounding_sphere;
    BM_REF(Meshlet) meshlets;
    BM_REF(BoundingSphere) meshlet_bounds;
    BM_REF(Aabb) meshlet_aabbs;
    BM_REF(uint) micro_indices;
    BM_REF(uint) indirect_vertices;
    BM_REF(uint) primitive_indices;
    BM_REF(float3) positions;
    BM_REF(float2) uvs;
    BM_REF(float3) normals;
    BM_REF(uint4) joints;
    BM_REF(float4) weights;
    BM_REF(float3) morph_positions;
    BM_REF(float3) morph_normals;
    BM_REF(float4) colors;
    uint morph_count;
    uint pad_;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(Meshlet) == 16 && alignof(Meshlet) == 4);
static_assert(offsetof(Meshlet, indirect_vertex_offset) == 0);
static_assert(offsetof(Meshlet, micro_indices_offset) == 4);
static_assert(offsetof(Meshlet, vertex_count) == 8);
static_assert(offsetof(Meshlet, triangle_count) == 12);

static_assert(sizeof(BoundingSphere) == 16 && alignof(BoundingSphere) == 4);
static_assert(offsetof(BoundingSphere, center) == 0);
static_assert(offsetof(BoundingSphere, radius) == 12);

static_assert(sizeof(Aabb) == 24 && alignof(Aabb) == 4);
static_assert(offsetof(Aabb, min) == 0);
static_assert(offsetof(Aabb, max) == 12);

static_assert(offsetof(GPUMesh, material_index) == 0);
static_assert(offsetof(GPUMesh, meshlet_count) == 4);
static_assert(offsetof(GPUMesh, vertex_count) == 8);
static_assert(offsetof(GPUMesh, primitive_count) == 12);
static_assert(offsetof(GPUMesh, lod_error) == 16);
static_assert(offsetof(GPUMesh, aabb) == 20);
static_assert(offsetof(GPUMesh, bounding_sphere) == 44);
static_assert(offsetof(GPUMesh, meshlets) == 60);
static_assert(offsetof(GPUMesh, meshlet_bounds) == 68);
static_assert(offsetof(GPUMesh, meshlet_aabbs) == 76);
static_assert(offsetof(GPUMesh, micro_indices) == 84);
static_assert(offsetof(GPUMesh, indirect_vertices) == 92);
static_assert(offsetof(GPUMesh, primitive_indices) == 100);
static_assert(offsetof(GPUMesh, positions) == 108);
static_assert(offsetof(GPUMesh, uvs) == 116);
static_assert(offsetof(GPUMesh, normals) == 124);
static_assert(offsetof(GPUMesh, joints) == 132);
static_assert(offsetof(GPUMesh, weights) == 140);
static_assert(offsetof(GPUMesh, morph_positions) == 148);
static_assert(offsetof(GPUMesh, morph_normals) == 156);
static_assert(offsetof(GPUMesh, colors) == 164);
static_assert(offsetof(GPUMesh, morph_count) == 172);
static_assert(sizeof(GPUMesh) == 180 && alignof(GPUMesh) == 4);
#endif
