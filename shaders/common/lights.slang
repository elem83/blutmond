#pragma once
#include "bindless.slang"
#include "../../src/shared/globals.inl"
#include "../../src/shared/lights.inl"

// The grid parameters of one frame's camera (matches lights_cull::Params on the CPU side).
struct LightCullParams {
    float c00;     // camera.proj[0][0]: a view-space x at depth d lands at NDC x = x * c00 / d
    float c11;     // camera.proj[1][1]
    float near_z;  // camera.near_plane
    float max_z;   // the grid reaches this view distance (MASK_MAX_VIEW_Z everywhere)
};

float lightsSliceZ(uint boundary, LightCullParams p)
{
    const float b = float(boundary < MASK_SLICES ? boundary : MASK_SLICES);
    return p.near_z * pow(p.max_z / p.near_z, b / float(MASK_SLICES));
}

uint3 lightsCellIndexForPoint(float3 viewPos, LightCullParams p)
{
    const float d = clamp(-viewPos.z, p.near_z, p.max_z);
    const float2 ndc = float2(viewPos.x * p.c00 / d, viewPos.y * p.c11 / d);
    const float2 cell = (ndc * 0.5 + 0.5) * float2(MASK_CELLS_X, MASK_CELLS_Y);
    const float ratio = p.max_z / p.near_z;
    const float slice = float(MASK_SLICES) * log(max(d, 1.0e-9) / p.near_z) / log(ratio);
    const uint cx = min(uint(max(cell.x, 0.0)), MASK_CELLS_X - 1u);
    const uint cy = min(uint(max(cell.y, 0.0)), MASK_CELLS_Y - 1u);
    const uint cz = min(uint(max(slice, 0.0)), MASK_SLICES - 1u);
    return uint3(cx, cy, cz);
}

uint lightsMaskWordIndex(uint3 cell, uint word)
{
    const uint linear = cell.x + cell.y * MASK_CELLS_X + cell.z * MASK_CELLS_X * MASK_CELLS_Y;
    return 4u * linear + word;
}

bool lightsSphereIntersectsCell(float3 center, float radius, uint3 cell, LightCullParams p)
{
    const float d0 = lightsSliceZ(cell.z, p);
    const float d1 = lightsSliceZ(cell.z + 1u, p);
    float2 rangeX = float2(1.0e30, -1.0e30);
    float2 rangeY = float2(1.0e30, -1.0e30);
    const float n0x = 2.0 * float(cell.x) / float(MASK_CELLS_X) - 1.0;
    const float n1x = 2.0 * float(cell.x + 1u) / float(MASK_CELLS_X) - 1.0;
    const float n0y = 2.0 * float(cell.y) / float(MASK_CELLS_Y) - 1.0;
    const float n1y = 2.0 * float(cell.y + 1u) / float(MASK_CELLS_Y) - 1.0;
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        const float dd = (k & 1u) == 0u ? d0 : d1;
        const float nx = (k & 2u) == 0u ? n0x : n1x;
        const float ny = (k & 2u) == 0u ? n0y : n1y;
        const float x = nx * dd / p.c00;
        const float y = ny * dd / p.c11;
        rangeX = float2(min(rangeX.x, x), max(rangeX.y, x));
        rangeY = float2(min(rangeY.x, y), max(rangeY.y, y));
    }
    const float3 boxMin = float3(rangeX.x, rangeY.x, -d1);
    const float3 boxMax = float3(rangeX.y, rangeY.y, -d0);
    const float3 closest = clamp(center, boxMin, boxMax);
    const float3 diff = closest - center;
    return dot(diff, diff) <= radius * radius;
}

// The grid params of GlobalData::camera.
LightCullParams lightCullParams(GlobalData* g)
{
    LightCullParams p;
    p.c00 = g->camera.proj[0][0];
    p.c11 = g->camera.proj[1][1];
    p.near_z = g->camera.near_plane;
    p.max_z = MASK_MAX_VIEW_Z;
    return p;
}

// The culling radius of a light (the KHR range, unbounded lights a fixed large sphere).
float lightCullRadius(GpuLight l)
{
    return l.radius > 0.0 ? l.radius : DEFAULT_LIGHT_RADIUS;
}

float lightFalloff(float dist2, GpuLight l)
{
    const float d2 = max(dist2, 1.0e-8);
    float att = 1.0 / d2;
    if ((l.flags & LIGHT_FLAG_WINDOWED) != 0u && l.radius > 0.0) {
        const float w = sqrt(min(dist2 / (l.radius * l.radius), 1.0));
        att *= pow(saturate(1.0 - w * w), 2.0);
    }
    return att;
}

float lightSpotFactor(GpuLight l, float3 towardsLight)
{
    if ((l.flags & LIGHT_TYPE_SPOT) == 0u) {
        return 1.0;
    }
    const float cosAng = dot(-towardsLight, l.direction);
    if (cosAng <= l.outer_cos) {
        return 0.0;
    }
    if (cosAng >= l.inner_cos) {
        return 1.0;
    }
    const float t = (cosAng - l.outer_cos) / max(l.inner_cos - l.outer_cos, 1.0e-8);
    return t * t;
}
