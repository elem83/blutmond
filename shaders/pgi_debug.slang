// Probe GI debug overlay (--gi-probes <cascade>): draws the probes of one cascade as discs on the final LDR image. One thread per
// probe slot of the cascade; a probe is drawn when it projects inside the screen and is not hidden behind the visible surface.
// Colour: the probe's irradiance for an upward normal (Reinhard + gamma) for usable probes, magenta = inside geometry, dark
// yellow = stale / never updated. A dark ring makes the discs readable.
// Debug view of Timberdoodle's PGI (pgi_debug_draw_probes.hlsl) reduced to a screen space disc overlay.
#include "common/buffer_heap.slang"
#include "common/pgi.slang"
#include "../src/shared/shading.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<PgiDebugPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] PgiDebugPush pc;
#endif

[[vk::binding(0, 0)]] Texture2D<float> depthTex[];
[[vk::binding(2, 0)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> ldrImg[];

[shader("compute")]
[numthreads(64, 1, 1)]
void pgiDebugProbes(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    PgiData* d = g.pgi;
    if (tid.x >= d->probes_per_cascade) {
        return;
    }
    const uint cascadeIndex = min(pc.cascade, d->cascade_count - 1u);
    const uint slot = cascadeIndex * d->probes_per_cascade + tid.x;
    uint c;
    int3 stable;
    pgiSlotToStable(d, slot, c, stable);
    const PgiCascade cas = d->cascades[c];
    const int3 lattice = pgiExpectedLattice(d, cas, stable);
    const PgiProbeState st = d->probes[slot];
    const float3 pos = pgiProbePosition(cas, lattice, st);  // nominal + relocation offset (a slot of another lattice coordinate has offset of that one: only a hint, it is drawn stale)
    const float4 clip = mul(g.camera.view_proj, float4(pos, 1.0));
    if (clip.w <= g.camera.near_plane) {
        return;
    }
    const float2 ndc = clip.xy / clip.w;
    if (any(abs(ndc) > 1.0)) {
        return;
    }
    const float2 pxf = (ndc * 0.5 + 0.5) * float2(g.render_size);
    const int2 center = int2(pxf);
    const float sceneDepth = depthTex[NonUniformResourceIndex(pc.depth_slot)].Load(int3(center, 0));
    const float sceneZ = sceneDepth > 0.0 ? g.camera.near_plane / sceneDepth : 1.0e30;
    if (clip.w > sceneZ + 0.05 * cas.spacing) {
        return;  // behind the visible surface
    }

    float3 color;
    if (any(st.lattice != lattice) || (st.info & PGI_AGE_MASK) == 0u) {
        color = float3(0.35, 0.3, 0.0);
    } else if ((st.info & PGI_INFO_INSIDE) != 0u) {
        color = float3(1.0, 0.0, 1.0);
    } else {
        const float2 uv = pgiAtlasUv(d, slot, PGI_IRR_TILE, PGI_IRR_RES, pgiOctEncode(float3(0.0, 1.0, 0.0)));
        const float3 a = tex[NonUniformResourceIndex(d->irr_slot)].SampleLevel(smp[NonUniformResourceIndex(d->sampler_slot)], uv, 0.0).rgb * PGI_PI;
        const float3 mapped = a / (1.0 + a);
        color = pow(mapped * 1.6, 1.0 / 2.2);
    }
    const float focalPx = g.camera.proj[1][1] * 0.5 * float(g.render_size.y);
    const float radius = clamp(0.12 * cas.spacing / clip.w * focalPx, 2.5, 14.0);
    const int r = int(ceil(radius));
    for (int y = -r; y <= r; ++y) {
        for (int x = -r; x <= r; ++x) {
            const float dist = length(float2(float(x), float(y)));
            if (dist > radius) {
                continue;
            }
            const int2 p = center + int2(x, y);
            if (any(p < 0) || any(p >= int2(g.render_size))) {
                continue;
            }
            ldrImg[NonUniformResourceIndex(pc.ldr_slot)][uint2(p)] = float4(dist > radius - 1.5 ? float3(0.0, 0.0, 0.0) : color, 1.0);
        }
    }
}
