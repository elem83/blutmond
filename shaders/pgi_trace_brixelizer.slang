#include "common/buffer_heap.slang"
#include "common/pgi.slang"
#include "common/brixelizer.slang"

[[vk::push_constant]] BrixPgiTracePush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void pgiTraceBrixelizer(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    PgiData d = bmLoadPgiData(g.pgi);
    const uint slot = gid.x;
    uint cascadeIndex;
    int3 stable;
    pgiSlotToStable(d, slot, cascadeIndex, stable);
    const PgiCascade cas = d.cascades[cascadeIndex];
    const int3 lattice = pgiExpectedLattice(d, cas, stable);
    const PgiProbeState st = bmLoadProbeState(d.probes, slot);
    if (!pgiProbeScheduled(d, slot, st, lattice, g.frame_index)) {
        return;
    }
    const float3 origin = (float3(lattice) + PGI_LATTICE_OFFSET) * cas.spacing + (any(st.lattice != lattice) ? float3(0.0) : st.offset);
    const float2 jitter = pgiJitter(slot, g.frame_index);
    const float traceRes = float(d.trace_res);
    const float3 baseAlbedo = float3(0.15, 0.15, 0.15);

    for (uint r = tid; r < d.rays; r += PGI_GROUP_SIZE) {
        const float2 cell = float2(float(r % d.trace_res), float(r / d.trace_res));
        const float3 dir = pgiOctDecode((cell + jitter) / traceRes);
        float hitT = 0.0;
        uint hitBrick = BRIX_INVALID_ID;
        float3 hitUvw = float3(0.5);
        bool hitAborted = false;
        float3 radiance;
        float signedDist;

        if (!brixTraverse(pc.context_info_slot, pc.brick_aabbs_slot, pc.sdf_atlas_slot, pc.sdf_sampler_slot, pc.cascade_count, pc.cascades, origin, dir, 0.02, 200.0, hitT, hitBrick, hitUvw, hitAborted)) {
            radiance = hitAborted ? float3(0.0, 0.0, 0.0) : analyticSkyNoSun(dir, g);
            signedDist = hitAborted ? hitT : 1.0e4;
        } else {
            const float3 hitPos = origin + dir * hitT;
            float3 n = brixGetHitNormal(pc.sdf_atlas_slot, pc.sdf_sampler_slot, hitBrick, hitUvw);
            if (dot(n, dir) > 0.0) {
                n = -n;
            }
            float3 direct = float3(0.0);
            const float ndl = dot(n, g.sun_direction);
            if (ndl > 0.0) {
                float sT = 0.0;
                uint sBrick = BRIX_INVALID_ID;
                float3 sUvw = float3(0.5);
                bool sAborted = false;
                if (!brixTraverse(pc.context_info_slot, pc.brick_aabbs_slot, pc.sdf_atlas_slot, pc.sdf_sampler_slot, pc.cascade_count, pc.cascades, hitPos + n * 0.15, g.sun_direction, 0.02, 100.0, sT, sBrick, sUvw, sAborted) && !sAborted) {
                    direct = g.sun_color * ndl;
                }
            }
            float3 indirect = float3(0.0);
            if ((d.flags & PGI_FLAG_MULTIBOUNCE) != 0u) {
                float3 spec;
                float conf;
                indirect = pgiSampleRadiance(g, hitPos, n, n, -dir, n, false, false, spec, conf);
            }
            radiance = baseAlbedo * (direct / PGI_PI + indirect);
            signedDist = hitT;
        }
        radiance = select(isnan(radiance) || isinf(radiance), float3(0.0, 0.0, 0.0), radiance);
        radiance = min(radiance, float3(d.max_radiance, d.max_radiance, d.max_radiance));
        bmStoreFloat4(d.trace, slot * d.rays + r, float4(radiance, signedDist));
    }
}
