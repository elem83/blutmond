#pragma once
#include "cull.inl"

#ifdef __SLANG__
static const uint INVALID_TRIANGLE_ID = 0xFFFFFFFFu;
static const uint TRIANGLE_ID_BITS = 7u;
static const uint TRIANGLE_ID_MASK = 127u;
static const uint DEBUG_VIEW_FINAL = 0u;         // the shaded image (shade_opaque + tonemap); never drawn by debug_view.slang
static const uint DEBUG_VIEW_TRIANGLE_ID = 1u;   // hash colour of the triangle id
static const uint DEBUG_VIEW_MESHLET = 2u;       // hash colour of the meshlet instance index
static const uint DEBUG_VIEW_WORLD_NORMAL = 3u;  // interpolated world-space normal * 0.5 + 0.5
static const uint DEBUG_VIEW_DEPTH = 4u;         // view distance (near / depth), brighter = closer
static const uint DEBUG_VIEW_OVERDRAW = 5u;      // reserved (later)
static const uint DEBUG_VIEW_HIZ_MIP = 6u;       // one mip of the HiZ pyramid (hiz_mip), same shading as the depth view
static const uint DEBUG_VIEW_SHADING_NORMAL = 7u;  // shading normal (normal map applied, from visbuffer_decode) * 0.5 + 0.5
static const uint DEBUG_VIEW_ALBEDO = 8u;        // linear albedo (base colour x texture), sRGB encoded
static const uint DEBUG_VIEW_ROUGH_METAL = 9u;   // r = roughness, g = metalness
static const uint DEBUG_VIEW_TRACE_PRIMARY = 10u;  // ray-query primary visibility + shading (raster match)
static const uint DEBUG_VIEW_COUNT = 11u;        // views 0 .. 10 exist, anything above shows the reserved pattern
#else
constexpr uint INVALID_TRIANGLE_ID = 0xFFFFFFFFU;
constexpr uint TRIANGLE_ID_BITS = 7U;
constexpr uint TRIANGLE_ID_MASK = 127U;
constexpr uint DEBUG_VIEW_FINAL = 0U;
constexpr uint DEBUG_VIEW_TRIANGLE_ID = 1U;
constexpr uint DEBUG_VIEW_MESHLET = 2U;
constexpr uint DEBUG_VIEW_WORLD_NORMAL = 3U;
constexpr uint DEBUG_VIEW_DEPTH = 4U;
constexpr uint DEBUG_VIEW_OVERDRAW = 5U;
constexpr uint DEBUG_VIEW_HIZ_MIP = 6U;
constexpr uint DEBUG_VIEW_SHADING_NORMAL = 7U;
constexpr uint DEBUG_VIEW_ALBEDO = 8U;
constexpr uint DEBUG_VIEW_ROUGH_METAL = 9U;
constexpr uint DEBUG_VIEW_TRACE_PRIMARY = 10U;  // ray-query primary visibility + shading (raster match)
constexpr uint DEBUG_VIEW_COUNT = 11U;  // views 0 .. DEBUG_VIEW_COUNT - 1 exist; anything above shows the "reserved" pattern

constexpr auto packTriangleId(uint meshletInstanceIndex, uint triangle) -> uint {
    return (meshletInstanceIndex << TRIANGLE_ID_BITS) | (triangle & TRIANGLE_ID_MASK);
}
#endif

struct VisbufferPush {
    BM_REF(GlobalData) globals;
    BM_REF(MeshletInstancesHead) head;
    uint list;
    uint pass;
    uint settings;
    uint pad;
    uint artist_params_slot;
    uint artist_params_offset;
    uint artist_sampler_slot;
    uint artist_params_pad[21];
};

struct DebugViewPush {
    BM_REF(GlobalData) globals;
    BM_REF(MeshletInstancesHead) head;
    uint visbuffer_slot;
    uint depth_slot;
    uint view;  // DEBUG_VIEW_*
    uint hiz_mip;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(VisbufferPush) == 128 && offsetof(VisbufferPush, list) == 16 && offsetof(VisbufferPush, pass) == 20 &&
              offsetof(VisbufferPush, settings) == 24 && offsetof(VisbufferPush, artist_params_slot) == 32 && offsetof(VisbufferPush, artist_params_offset) == 36 && offsetof(VisbufferPush, artist_sampler_slot) == 40);
static_assert(sizeof(DebugViewPush) == 32 && offsetof(DebugViewPush, visbuffer_slot) == 16 && offsetof(DebugViewPush, view) == 24);
static_assert(sizeof(VisbufferPush) <= 128 && sizeof(DebugViewPush) <= 128);
#endif
