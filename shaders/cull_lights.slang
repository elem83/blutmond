#include "common/lights.slang"
#include "common/buffer_heap.slang"
#include "../src/shared/shading.inl"

[[vk::push_constant]] CullLightsPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void cullLights(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    LightCullParams p = lightCullParams(g);
    const uint3 cell = uint3(gid.x * 64u + gtid.x, gid.y, gid.z);
    const uint count = min(g.light_count, MAX_LIGHTS);
    uint4 mask = uint4(0u, 0u, 0u, 0u);
    for (uint i = 0u; i < count; ++i) {
        const GpuLight l = bmLoadLight(g.lights, i);
        const float3 v = mul(g.camera.view, float4(l.position, 1.0)).xyz;
        const float radius = lightCullRadius(l);
        if (lightsSphereIntersectsCell(v, radius, cell, p)) {
            mask[i / 32u] |= 1u << (i % 32u);
        }
    }
    bmStoreUint(g.lights_mask, lightsMaskWordIndex(cell, 0), mask.x);
    bmStoreUint(g.lights_mask, lightsMaskWordIndex(cell, 1), mask.y);
    bmStoreUint(g.lights_mask, lightsMaskWordIndex(cell, 2), mask.z);
    bmStoreUint(g.lights_mask, lightsMaskWordIndex(cell, 3), mask.w);
}
