#pragma once
#include "types.inl"

#ifdef __SLANG__
static const uint MAX_LIGHTS = 64u;
static const uint MASK_CELLS_X = 128u;  // xy cells over the screen (NDC-defined, independent of the render size)
static const uint MASK_CELLS_Y = 128u;
static const uint MASK_SLICES = 64u;          // depth slices, exponential in the view depth
static const float MASK_MAX_VIEW_Z = 200.0;   // the grid reaches this view distance (world units = metres)
static const float DEFAULT_LIGHT_RADIUS =     // culling radius of a range-0 (not bounded) light: where its light
    100.0;                                    // still matters; too large just means more set bits near the light
static const uint LIGHT_TYPE_SPOT = 1u;       // flags bit 0: 0 = point, 1 = spot (direction / inner_cos / outer_cos valid)
static const uint LIGHT_FLAG_NO_SHADOW = 2u;  // KHR_lights_punctual shadowcast == false: shade without a shadow ray
static const uint LIGHT_FLAG_WINDOWED = 4u;   // radius > 0: the attenuation window (smooth fade to 0 at radius) applies
#else
constexpr uint MAX_LIGHTS = 64U;
constexpr uint MASK_CELLS_X = 128U;
constexpr uint MASK_CELLS_Y = 128U;
constexpr uint MASK_SLICES = 64U;
constexpr float MASK_MAX_VIEW_Z = 200.0F;
constexpr float DEFAULT_LIGHT_RADIUS = 100.0F;
constexpr uint LIGHT_TYPE_SPOT = 1U;
constexpr uint LIGHT_FLAG_NO_SHADOW = 2U;
constexpr uint LIGHT_FLAG_WINDOWED = 4U;
#endif

struct GpuLight {
    float3 position;   // world space
    float3 color;      // linear
    float intensity;
    float radius;
    float3 direction;  // world space, normalised, spots only (towards where the light emits)
    float inner_cos;   // cosine of the inner (umbra) cone angle, spots only
    float outer_cos;   // cosine of the outer (penumbra) cone angle, spots only
    uint flags;        // LIGHT_*
};

struct LightsRegion {
    GpuLight lights[MAX_LIGHTS];
    uint mask[4U * MASK_CELLS_X * MASK_CELLS_Y * MASK_SLICES];
};

#ifndef __SLANG__
#include <cstddef>
#include <cstdint>

static_assert(offsetof(GpuLight, color) == 12 && offsetof(GpuLight, intensity) == 24 && offsetof(GpuLight, radius) == 28 &&
              offsetof(GpuLight, direction) == 32 && offsetof(GpuLight, inner_cos) == 44 &&
              offsetof(GpuLight, outer_cos) == 48 && offsetof(GpuLight, flags) == 52);
static_assert(sizeof(GpuLight) == 56 && alignof(GpuLight) == 4);
static_assert(offsetof(LightsRegion, mask) == MAX_LIGHTS * sizeof(GpuLight));
static_assert(offsetof(LightsRegion, mask) == 3584);
static_assert(sizeof(LightsRegion) == MAX_LIGHTS * sizeof(GpuLight) +
                                          4U * MASK_CELLS_X * MASK_CELLS_Y * MASK_SLICES * sizeof(uint32_t));
static_assert(sizeof(LightsRegion) == 16780800);
#endif
