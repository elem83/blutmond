// Probe GI, pass 2: blend the traced rays into the probes' atlas tiles (one workgroup per probe slot, skipped when the probe is not
// updated this frame). Per probe:
//  * irradiance atlas: every texel gets the cosine weighted average of the ray radiance around its direction, firefly clamped
//    against the texel's previous value, blended into the previous value in perceptual (fourth root) space with a hysteresis that
//    ramps up with the probe's age (age / (age + 1): a fresh probe is a plain running average, then it settles at
//    PgiData::hysteresis);
//  * visibility atlas: distance moments (mean, mean of squares) with a tight cosine lobe, same blending, distances clamped to the
//    cascade's max_dist (Chebyshev weights in common/pgi.slang);
//  * the one texel wide gutter around each tile is filled from the mirrored interior texel (octahedral wrap), so bilinear filtering
//    across the tile edge is seamless; it is done in groupshared memory, no second pass needed;
//  * the probe state: lattice coordinate, age + 1, and the "inside geometry" flag (more than 25% of the rays hit back faces).
// After the probe GI of Timberdoodle (pgi_update.hlsl: perceptual lerp, firefly suppression relative to the previous irradiance,
// octahedral texel border; Copyright 2023 Patrick Ahrens, Matej Sakmary, Apache License 2.0) and DDGI.
#include "common/buffer_heap.slang"
#include "common/pgi.slang"
#include "../src/shared/shading.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<PgiPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] PgiPush pc;
#endif

[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> irrImg[];
[[vk::binding(2, 0)]] [[vk::image_format("rg16f")]] RWTexture2D<float2> visImg[];

static const float VIS_COS_POWER = 20.0;

groupshared float4 sRay[PGI_MAX_RAYS];
groupshared float4 sDir[PGI_MAX_RAYS];
groupshared float4 sIrr[PGI_IRR_TILE * PGI_IRR_TILE];
groupshared float2 sVis[PGI_VIS_TILE * PGI_VIS_TILE];
groupshared uint sBackfaces;
groupshared float sSigned[PGI_MAX_RAYS];  // the trace's signed hit distances (unclamped), for the probe statistics

float lumaOf(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 perceptualLerp(float3 a, float3 b, float t)
{
    const float3 pa = pow(max(a, 0.0) + 1e-7, 0.25);
    const float3 pb = pow(max(b, 0.0) + 1e-7, 0.25);
    const float3 m = lerp(pa, pb, t);
    const float3 m2 = m * m;
    return m2 * m2;
}

// Interior tile texel (1 .. res, 1 .. res) that the gutter texel `t` (0 .. res + 1) mirrors.
int2 gutterSource(int2 t, int res)
{
    const bool bx = t.x == 0 || t.x == res + 1;
    const bool by = t.y == 0 || t.y == res + 1;
    if (bx && by) {
        return int2(t.x == 0 ? res : 1, t.y == 0 ? res : 1);
    }
    if (by) {
        return int2(res + 1 - t.x, t.y == 0 ? 1 : res);
    }
    if (bx) {
        return int2(t.x == 0 ? 1 : res, res + 1 - t.y);
    }
    return t;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void pgiUpdate(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    PgiData* d = g.pgi;
    const uint slot = gid.x;
    uint cascadeIndex;
    int3 stable;
    pgiSlotToStable(d, slot, cascadeIndex, stable);
    const PgiCascade cas = d->cascades[cascadeIndex];
    const int3 lattice = pgiExpectedLattice(d, cas, stable);
    const PgiProbeState st = d->probes[slot];
    if (!pgiProbeScheduled(d, slot, st, lattice, g.frame_index)) {
        return;
    }
    const bool fresh = any(st.lattice != lattice);
    const uint age = fresh ? 0u : (st.info & PGI_AGE_MASK);
    const float ageBlend = float(age) / float(age + 1u);
    const float hyst = age == 0u ? 0.0 : min(d->hysteresis, ageBlend);
    const float visHyst = age == 0u ? 0.0 : min(d->vis_hysteresis, ageBlend);

    if (tid == 0u) {
        sBackfaces = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Rays of this probe: directions as the trace pass generated them.
    const float2 jitter = pgiJitter(slot, g.frame_index);
    const float traceRes = float(d->trace_res);
    for (uint r = tid; r < d->rays; r += PGI_GROUP_SIZE) {
        const float4 tr = d->trace[slot * d->rays + r];
        const float2 cell = float2(float(r % d->trace_res), float(r / d->trace_res));
        sDir[r] = float4(pgiOctDecode((cell + jitter) / traceRes), 0.0);
        sSigned[r] = tr.w;
        sRay[r] = float4(tr.rgb, min(abs(tr.w), cas.max_dist));
        if (tr.w < 0.0) {
            InterlockedAdd(sBackfaces, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const uint2 tileIdx = uint2(slot % d->tiles_x, slot / d->tiles_x);
    const uint2 irrBase = tileIdx * PGI_IRR_TILE;
    const uint2 visBase = tileIdx * PGI_VIS_TILE;
    const uint irrSlot = d->irr_storage;
    const uint visSlot = d->vis_storage;

    // Irradiance interior texels.
    for (uint i = tid; i < PGI_IRR_RES * PGI_IRR_RES; i += PGI_GROUP_SIZE) {
        const uint x = i % PGI_IRR_RES;
        const uint y = i / PGI_IRR_RES;
        const float3 texDir = pgiOctDecode((float2(float(x), float(y)) + 0.5) / float(PGI_IRR_RES));
        float3 prev = float3(0.0, 0.0, 0.0);
        if (age > 0u) {
            prev = irrImg[NonUniformResourceIndex(irrSlot)][irrBase + uint2(x + 1u, y + 1u)].rgb;
        }
        const float maxLum = age > 0u ? 32.0 * lumaOf(prev) + 2.0 : 20.0;  // firefly clamp
        float3 sum = float3(0.0, 0.0, 0.0);
        float wsum = 0.0;
        for (uint r = 0u; r < d->rays; ++r) {
            const float w = max(dot(texDir, sDir[r].xyz), 0.0);
            float3 L = sRay[r].rgb;
            L *= min(1.0, maxLum / (lumaOf(L) + 1e-4));
            sum += L * w;
            wsum += w;
        }
        float3 value = wsum > 1e-4 ? sum / wsum : prev;
        if (age > 0u) {
            value = perceptualLerp(value, prev, hyst);
        }
        sIrr[(y + 1u) * PGI_IRR_TILE + (x + 1u)] = float4(max(value, 0.0), 1.0);
    }

    // Visibility interior texels: distance moments.
    for (uint j = tid; j < PGI_VIS_RES * PGI_VIS_RES; j += PGI_GROUP_SIZE) {
        const uint x = j % PGI_VIS_RES;
        const uint y = j / PGI_VIS_RES;
        const float3 texDir = pgiOctDecode((float2(float(x), float(y)) + 0.5) / float(PGI_VIS_RES));
        float2 prev = float2(cas.max_dist, cas.max_dist * cas.max_dist);
        if (age > 0u) {
            prev = visImg[NonUniformResourceIndex(visSlot)][visBase + uint2(x + 1u, y + 1u)];
        }
        float2 sum = float2(0.0, 0.0);
        float wsum = 0.0;
        for (uint r = 0u; r < d->rays; ++r) {
            const float w = pow(max(dot(texDir, sDir[r].xyz), 0.0), VIS_COS_POWER);
            const float dist = sRay[r].a;
            sum += float2(dist, dist * dist) * w;
            wsum += w;
        }
        float2 value = wsum > 1e-4 ? sum / wsum : prev;
        if (age > 0u) {
            value = lerp(value, prev, visHyst);
        }
        sVis[(y + 1u) * PGI_VIS_TILE + (x + 1u)] = value;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint a = tid; a < PGI_IRR_TILE * PGI_IRR_TILE; a += PGI_GROUP_SIZE) {
        const int2 t = int2(int(a % PGI_IRR_TILE), int(a / PGI_IRR_TILE));
        const int2 src = gutterSource(t, int(PGI_IRR_RES));
        irrImg[NonUniformResourceIndex(irrSlot)][irrBase + uint2(t)] = sIrr[src.y * int(PGI_IRR_TILE) + src.x];
    }
    for (uint b = tid; b < PGI_VIS_TILE * PGI_VIS_TILE; b += PGI_GROUP_SIZE) {
        const int2 t = int2(int(b % PGI_VIS_TILE), int(b / PGI_VIS_TILE));
        const int2 src = gutterSource(t, int(PGI_VIS_RES));
        visImg[NonUniformResourceIndex(visSlot)][visBase + uint2(t)] = sVis[src.y * int(PGI_VIS_TILE) + src.x];
    }

    if (tid == 0u) {
        PgiRayStats stats = pgiRayStatsInit();
        for (uint r = 0u; r < d->rays; ++r) {
            pgiAccumulateRay(stats, sDir[r].xyz, sSigned[r]);
        }
        const float raw = pgiBadFraction(stats, cas.spacing);
        const bool relocateOn = (d->flags & PGI_FLAG_RELOCATE) != 0u;
        PgiProbeState ns;
        ns.lattice = lattice;
        ns.offset = fresh ? float3(0.0, 0.0, 0.0) : st.offset;
        uint newAge = min(age + 1u, PGI_AGE_MASK);
        uint moves = fresh ? 0u : (st.info >> PGI_INFO_MOVES_SHIFT);
        bool off;
        if (relocateOn) {
            ns.bad = age == 0u ? raw : lerp(st.bad, raw, PGI_BAD_SMOOTHING);
            const bool wasOff = age != 0u && (st.info & PGI_INFO_INSIDE) != 0u;
            off = age == 0u ? ns.bad > d->off_above : (wasOff ? !(ns.bad < d->on_below) : ns.bad > d->off_above);
            bool moved;
            ns.offset = pgiRelocate(d, ns.offset, stats, cas.spacing, moves, moved);
            if (moved) {
                newAge = 0u;
                moves += 1u;
            }
        } else {
            ns.bad = raw;
            off = sBackfaces * 4u > d->rays;  // the legacy rule: this update alone decides
        }
        const uint front = uint(clamp(stats.closestFront / cas.spacing * 128.0, 0.0, 255.0));
        ns.info = newAge | (off ? PGI_INFO_INSIDE : 0u) | (front << PGI_INFO_FRONT_SHIFT) | (min(moves, 15u) << PGI_INFO_MOVES_SHIFT);
        d->probes[slot] = ns;
    }
}
