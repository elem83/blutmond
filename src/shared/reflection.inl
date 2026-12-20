#pragma once
#include "visbuffer.inl"

// ReflectionPush::mode
#ifdef __SLANG__
static const uint REFLECTION_MODE_TRACE = 0u;
static const uint REFLECTION_MODE_TEMPORAL = 1u;
static const uint REFLECTION_MODE_SPATIAL = 2u;
static const uint REFLECTION_MODE_UPSAMPLE = 3u;
#else
constexpr uint32_t REFLECTION_MODE_TRACE = 0U;
constexpr uint32_t REFLECTION_MODE_TEMPORAL = 1U;
constexpr uint32_t REFLECTION_MODE_SPATIAL = 2U;
constexpr uint32_t REFLECTION_MODE_UPSAMPLE = 3U;
#endif

// ReflectionPush::flags
#ifdef __SLANG__
static const uint REFLECTION_FLAG_TRACE = 1u;          // 1: traceRadiance, 0: screen-space ray march
static const uint REFLECTION_FLAG_HISTORY_VALID = 2u;  // the reflection history read slot holds a committed frame
static const uint REFLECTION_FLAG_DUAL_LOBE = 4u;      // trace: give the clearcoat lobe its own ray
#else
constexpr uint32_t REFLECTION_FLAG_TRACE = 1U;
constexpr uint32_t REFLECTION_FLAG_HISTORY_VALID = 2U;
constexpr uint32_t REFLECTION_FLAG_DUAL_LOBE = 4U;
#endif

// One struct for every reflection entry point: the unused slots of an entry are 0 and never read.
struct ReflectionPush {
    BM_REF(GlobalData) globals;
    BM_REF(MeshletInstancesHead) head;
    uint visbuffer_slot;   // trace: current visibility
    uint depth_slot;       // trace SSR / upsample: full-resolution reverse-Z depth
    uint depth_half_slot;  // spatial: half-resolution linear view distance (R32F)
    uint normal_half_slot; // spatial: half-resolution normal + roughness (RGBA16F)
    uint ao_slot;          // trace: GTAO term (R8), 0 = unoccluded
    uint color_slot;       // trace SSR: previous frame's TAA output (RGBA16F)
    uint sampler_slot;     // trace SSR / temporal / upsample: linear clamp sampler
    uint src_slot;         // temporal / spatial / upsample: input reflection image
    uint history_slot;     // temporal: history read
    uint out_slot;         // every mode: output storage image
    uint velocity_slot;    // temporal: full-resolution motion vectors (RG16F)
    uint size_x;           // dispatch extent of this entry
    uint size_y;
    uint scale;            // render / reflection resolution, 1 or 2
    uint mode;             // REFLECTION_MODE_*
    uint step;             // spatial: a-trous step in reflection pixels
    uint flags;            // REFLECTION_FLAG_*
    uint max_steps;        // trace SSR: ray march iteration bound
    float roughness_cut;   // trace: pixels above this skip the ray and use the probe fallback
    float max_distance;    // trace: ray length / hit-distance normaliser
    float blend;           // temporal: history weight (0 = current, 1 = history)
    float ao_scale;        // trace: GTAO working-resolution divisor
    uint rays;             // trace: base-lobe GGX rays averaged per pixel (1 = single ray)
    uint artist_params_slot;
    uint artist_params_offset;
    uint artist_sampler_slot;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(ReflectionPush) == 120 && offsetof(ReflectionPush, ao_slot) == 32 &&
              offsetof(ReflectionPush, src_slot) == 44 && offsetof(ReflectionPush, size_x) == 60 &&
              offsetof(ReflectionPush, mode) == 72 && offsetof(ReflectionPush, max_steps) == 84 &&
              offsetof(ReflectionPush, max_distance) == 92 && offsetof(ReflectionPush, ao_scale) == 100 &&
              offsetof(ReflectionPush, rays) == 104 && offsetof(ReflectionPush, artist_params_slot) == 108 &&
              offsetof(ReflectionPush, artist_params_offset) == 112 && offsetof(ReflectionPush, artist_sampler_slot) == 116 &&
              sizeof(ReflectionPush) == 120);
static_assert(sizeof(ReflectionPush) <= 128);
#endif
