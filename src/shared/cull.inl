#pragma once
#include "globals.inl"

#ifdef __SLANG__
static const uint MESHLET_INSTANCE_CAPACITY = 1u << 20;     // MeshletInstancesHead::instances and each list
static const uint FIRST_PASS_BITFIELD_WORDS = 1u << 22;     // uints in the first-pass bitfield (2^27 bits)
static const uint MESH_INSTANCE_FLAG_ALPHA_MASKED = 1u;
static const uint MESH_INSTANCE_FLAG_TRANSPARENT = 2u;  // excluded from the opaque cull; drawn by the glass pass
static const uint MESH_INSTANCE_FLAG_MOVED = 4u;
static const uint MESH_INSTANCE_FLAG_TELEPORT = 8u;
static const uint MESH_INSTANCE_MATERIAL_USE_MESH = 0xFFFFFFFFu;
static const uint CULL_SETTING_DISABLE_CULLING = 1u;        // every instance / meshlet is accepted (selftests)
static const uint CULL_SETTING_HIZ = 2u;                    // HiZ occlusion tests (meshes, meshlets, large triangles in pass 2)
static const uint CULL_SETTING_TEST_PASS1_ODD = 4u;         // selftests: pass 1 accepts only odd meshlet indices (pass 2 gets the rest)
static const uint CULL_SETTING_DISABLE_TRI_CULL = 8u;       // diagnostics: the mesh shader skips back-face, sub-pixel and HiZ triangle culling
static const uint CULL_SETTING_NO_HIZ_MESHES = 16u;         // diagnostics: cull_meshes does not run its HiZ test (frustum only)
static const uint CULL_SETTING_NO_HIZ_MESHLETS = 32u;       // diagnostics: cull_meshlets does not run its HiZ test (frustum only)
static const float HIZ_TRIANGLE_MIN_AREA = 128.0;           // pass 2: triangles larger than this many pixels get the HiZ test
static const float HIZ_DEPTH_BIAS = 0.005;                   // relative reverse-Z margin of the occlusion test (see
static const uint CULL_OVERFLOW_INSTANCES = 1u;             // MeshletInstancesHead::overflow bits
static const uint CULL_OVERFLOW_WORK = 2u;
static const uint CULL_OVERFLOW_ARGS = 4u;
static const uint MESHLET_LIST_OPAQUE = 0u;
static const uint MESHLET_LIST_MASKED = 1u;
static const uint CULL_MESHES_GROUP_SIZE = 64u;             // one thread per mesh instance
static const uint CULL_MESHLETS_GROUP_SIZE = 128u;          // one thread per meshlet of a surviving mesh instance
static const uint DRAW_LIST_WIDTH = 1024u;                  // VisbufferDrawCommand::x
static const uint MAX_DISPATCH_GROUPS = 65535u;             // guaranteed minimum of maxComputeWorkGroupCount[0]
static const uint VISBUFFER_RASTER_COMMAND_OFFSET = 48u;
static const uint VISBUFFER_RASTER_COMMAND_STRIDE = 16u;
#else
constexpr uint MESHLET_INSTANCE_CAPACITY = 1u << 20;
constexpr uint FIRST_PASS_BITFIELD_WORDS = 1u << 22;
constexpr uint MESH_INSTANCE_FLAG_ALPHA_MASKED = 1u;
constexpr uint MESH_INSTANCE_FLAG_TRANSPARENT = 2u;
constexpr uint MESH_INSTANCE_FLAG_MOVED = 4u;
constexpr uint MESH_INSTANCE_FLAG_TELEPORT = 8u;
constexpr uint MESH_INSTANCE_MATERIAL_USE_MESH = 0xFFFFFFFFU;
constexpr uint CULL_SETTING_DISABLE_CULLING = 1u;
constexpr uint CULL_SETTING_HIZ = 2u;
constexpr uint CULL_SETTING_TEST_PASS1_ODD = 4u;
constexpr uint CULL_SETTING_DISABLE_TRI_CULL = 8u;
constexpr uint CULL_SETTING_NO_HIZ_MESHES = 16u;
constexpr uint CULL_SETTING_NO_HIZ_MESHLETS = 32u;
constexpr float HIZ_TRIANGLE_MIN_AREA = 128.0F;
constexpr float HIZ_DEPTH_BIAS = 0.005F;
constexpr uint CULL_OVERFLOW_INSTANCES = 1u;
constexpr uint CULL_OVERFLOW_WORK = 2u;
constexpr uint CULL_OVERFLOW_ARGS = 4u;
constexpr uint MESHLET_LIST_OPAQUE = 0u;
constexpr uint MESHLET_LIST_MASKED = 1u;
constexpr uint CULL_MESHES_GROUP_SIZE = 64u;
constexpr uint CULL_MESHLETS_GROUP_SIZE = 128u;
constexpr uint DRAW_LIST_WIDTH = 1024u;
constexpr uint MAX_DISPATCH_GROUPS = 65535u;
constexpr uint VISBUFFER_RASTER_COMMAND_OFFSET = 48U;
constexpr uint VISBUFFER_RASTER_COMMAND_STRIDE = 16U;
constexpr uint VISBUFFER_RASTER_COMMAND_BYTES = 4U * VISBUFFER_RASTER_COMMAND_STRIDE;
#endif

struct MeshInstance {
    uint entity_index;
    uint mesh_index;
    uint in_mesh_group_index;
    uint flags;
    float radius_scale;
};

struct MeshletInstance {
    uint entity_index;
    uint meshlet_index;  // inside mesh_index
    uint mesh_index;
    uint material_index;
    uint in_mesh_group_index;
    uint mesh_instance_index;  // index into MeshInstancesHead::instances
};

// Host-written mesh instance list.
struct MeshInstancesHead {
    uint count;
    BM_PTR(MeshInstance) instances;
};

struct WorkExpansionHead {
    uint thread_count;
    uint arg_count;
    uint dispatchX;
    uint dispatchY;
    uint dispatchZ;
    uint pad;
    BM_PTR(uint2) args;  // (mesh_instance_index, first_thread)
    BM_PTR(uint) owners;  // args slot per thread
};

struct MeshletInstancesHead {
    uint count;
    uint overflow;  // CULL_OVERFLOW_* bits
    uint list_count[2];  // 0 opaque, 1 masked
    BM_PTR(MeshletInstance) instances;
    BM_PTR(uint) lists[2];
    uint pass_begin[2];  // first list entry of pass 2's range (written by write_commands pass 1, zero before)
};

struct VisbufferDrawCommand {
    uint x;
    uint y;
    uint z;
};

// Push constants (scalar layout, <= 128 bytes).
struct CullMeshesPush {
    BM_REF(GlobalData) globals;
    BM_PTR(MeshInstancesHead) mesh_instances;
    BM_PTR(WorkExpansionHead) work;
    BM_PTR(MeshletInstancesHead) meshlet_head;
    uint settings;       // CULL_SETTING_*
    uint pass;           // 1 or 2
    uint args_capacity;  // entries in WorkExpansionHead::args
    uint owners_capacity;
};

struct CullMeshletsPush {
    BM_REF(GlobalData) globals;
    BM_PTR(MeshInstancesHead) mesh_instances;
    BM_PTR(WorkExpansionHead) work;
    BM_PTR(MeshletInstancesHead) meshlet_head;
    BM_PTR(uint) first_pass_bits;
    uint settings;
    uint pass;
    uint capacity;        // meshlet instance capacity (<= MESHLET_INSTANCE_CAPACITY)
    uint args_capacity;
    uint key_stride;      // first-pass bit of (mesh instance i, meshlet m) = i * key_stride + m
    uint key_bits;        // bits available in first_pass_bits; keys beyond are not tracked
    BM_PTR(uint) instance_materials;
};

struct WriteCommandsPush {
    BM_PTR(MeshletInstancesHead) head;
    BM_PTR(VisbufferDrawCommand) commands;  // [4], slot (pass - 1) * 2 + list
    uint capacity;
    uint pass;  // 1 or 2
    BM_PTR(uint) raster_commands;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(MeshInstance) == 20 && alignof(MeshInstance) == 4);
static_assert(offsetof(MeshInstance, flags) == 12);
static_assert(offsetof(MeshInstance, radius_scale) == 16);
static_assert(sizeof(MeshletInstance) == 24 && alignof(MeshletInstance) == 4);
static_assert(offsetof(MeshletInstance, meshlet_index) == 4);
static_assert(offsetof(MeshletInstance, mesh_instance_index) == 20);

static_assert(offsetof(MeshInstancesHead, count) == 0);
static_assert(offsetof(MeshInstancesHead, instances) == 8);
static_assert(sizeof(MeshInstancesHead) == 16 && alignof(MeshInstancesHead) == 8);

static_assert(offsetof(WorkExpansionHead, thread_count) == 0);
static_assert(offsetof(WorkExpansionHead, arg_count) == 4);
static_assert(offsetof(WorkExpansionHead, dispatchX) == 8);
static_assert(offsetof(WorkExpansionHead, dispatchY) == 12);
static_assert(offsetof(WorkExpansionHead, dispatchZ) == 16);
static_assert(offsetof(WorkExpansionHead, pad) == 20);
static_assert(offsetof(WorkExpansionHead, args) == 24);
static_assert(offsetof(WorkExpansionHead, owners) == 32);
static_assert(sizeof(WorkExpansionHead) == 40 && alignof(WorkExpansionHead) == 8);

static_assert(offsetof(MeshletInstancesHead, count) == 0);
static_assert(offsetof(MeshletInstancesHead, overflow) == 4);
static_assert(offsetof(MeshletInstancesHead, list_count) == 8);
static_assert(offsetof(MeshletInstancesHead, instances) == 16);
static_assert(offsetof(MeshletInstancesHead, lists) == 24);
static_assert(offsetof(MeshletInstancesHead, pass_begin) == 40);
static_assert(sizeof(MeshletInstancesHead) == 48 && alignof(MeshletInstancesHead) == 8);

static_assert(sizeof(VisbufferDrawCommand) == 12 && alignof(VisbufferDrawCommand) == 4);

static_assert(sizeof(CullMeshesPush) == 48);
static_assert(offsetof(CullMeshesPush, settings) == 32);
static_assert(offsetof(CullMeshesPush, args_capacity) == 40);
static_assert(sizeof(CullMeshletsPush) == 72);
static_assert(offsetof(CullMeshletsPush, first_pass_bits) == 32);
static_assert(offsetof(CullMeshletsPush, settings) == 40);
static_assert(offsetof(CullMeshletsPush, key_bits) == 60);
static_assert(offsetof(CullMeshletsPush, instance_materials) == 64);
static_assert(sizeof(WriteCommandsPush) == 32);
static_assert(offsetof(WriteCommandsPush, capacity) == 16);
static_assert(offsetof(WriteCommandsPush, raster_commands) == 24);
static_assert(sizeof(CullMeshesPush) <= 128 && sizeof(CullMeshletsPush) <= 128 && sizeof(WriteCommandsPush) <= 128);
#endif
