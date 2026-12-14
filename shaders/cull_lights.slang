#include "common/lights.slang"
#include "common/buffer_heap.slang"
#include "../src/shared/shading.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<CullLightsPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] CullLightsPush pc;
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void cullLights(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    LightCullParams p = lightCullParams(g);
    const uint3 cell = uint3(gid.x * 64u + gtid.x, gid.y, gid.z);
    const uint count = min(g.light_count, MAX_LIGHTS);
    float3 viewCenter[MAX_LIGHTS];
    float radius[MAX_LIGHTS];
    uint any = 0u;
    [unroll]
    for (uint i = 0u; i < MAX_LIGHTS; ++i) {
        if (i >= count) {
            radius[i] = 0.0;
        } else {
            const GpuLight l = g.lights[i];
            const float3 v = mul(g.camera.view, float4(l.position, 1.0)).xyz;
            viewCenter[i] = v;
            radius[i] = lightCullRadius(l);
            any = 1u;
        }
    }
    if (any == 0u) {
        g.lights_mask[lightsMaskWordIndex(cell, 0)] = 0u;
        g.lights_mask[lightsMaskWordIndex(cell, 1)] = 0u;
        g.lights_mask[lightsMaskWordIndex(cell, 2)] = 0u;
        g.lights_mask[lightsMaskWordIndex(cell, 3)] = 0u;
        return;
    }
    uint4 mask = uint4(0u, 0u, 0u, 0u);
    [unroll]
    for (uint i = 0u; i < MAX_LIGHTS; ++i) {
        if (i < count && lightsSphereIntersectsCell(viewCenter[i], radius[i], cell, p)) {
            mask[i / 32u] |= 1u << (i % 32u);
        }
    }
    g.lights_mask[lightsMaskWordIndex(cell, 0)] = mask.x;
    g.lights_mask[lightsMaskWordIndex(cell, 1)] = mask.y;
    g.lights_mask[lightsMaskWordIndex(cell, 2)] = mask.z;
    g.lights_mask[lightsMaskWordIndex(cell, 3)] = mask.w;
}
