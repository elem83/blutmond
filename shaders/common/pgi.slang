#pragma once
// Probe GI shader library: grid addressing, octahedral mapping, atlas lookup and the screen-space sampling function
// pgiSampleRadiance (used by shade_opaque.slang for every pixel and by pgi_trace.slang for multi-bounce).
//
// Probe grid + sampling after Timberdoodle's PGI (src/shader_lib/pgi.hlsl: pgi_sample_probe_volume_cascade,
// pgi_calc_biased_sample_position, smooth back face weight, Chebyshev visibility; Copyright 2023 Patrick Ahrens, Matej Sakmary,
// Apache License 2.0), which follows DDGI (Majercik et al. 2019, "Dynamic Diffuse Global Illumination with Ray-Traced Irradiance
// Fields"). Differences: dense toroidal grids (the stable index is lattice coordinate mod grid dimension), the cascade is
// chosen by the distance from the camera (pgiSelectCascade, Timberdoodle's smooth spherical selection) without a request system, the atlas is one 2D image with a tile per probe.
//
// The irradiance atlas stores the COSINE WEIGHTED AVERAGE incoming radiance A(n) around direction n (irradiance E(n) = pi * A(n)).
// A diffuse surface of albedo a reflects radiance a * A(n) (= a / pi * E).
#include "bindless.slang"
#include "globals.slang"
#include "sky_analytic.slang"

static const float PGI_PI = 3.14159265358979;
static const uint PGI_IRR_TILE = PGI_IRR_RES + 2u;
static const uint PGI_VIS_TILE = PGI_VIS_RES + 2u;

// PCG hash (same as pgi_math.hpp pcgHash).
uint pgiHash(uint v)
{
    const uint state = v * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float pgiRand01(uint h)
{
    return float(h >> 8u) * (1.0 / 16777216.0);
}

float2 pgiJitter(uint slot, uint frame)
{
    const uint h1 = pgiHash(slot ^ pgiHash(frame + 0x9E3779B9u));
    const uint h2 = pgiHash(h1 + 1u);
    return float2(pgiRand01(h1), pgiRand01(h2));
}

float2 pgiSignNotZero(float2 v)
{
    return float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

float2 pgiOctEncode(float3 n)
{
    const float3 a = n / (abs(n.x) + abs(n.y) + abs(n.z));
    float2 p = a.xy;
    if (a.z < 0.0) {
        p = (float2(1.0, 1.0) - abs(p.yx)) * pgiSignNotZero(p);
    }
    return p * 0.5 + 0.5;
}

float3 pgiOctDecode(float2 uv)
{
    const float2 f = uv * 2.0 - 1.0;
    float3 n = float3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    if (n.z < 0.0) {
        const float2 xy = (float2(1.0, 1.0) - abs(n.yx)) * pgiSignNotZero(n.xy);
        n.x = xy.x;
        n.y = xy.y;
    }
    return normalize(n);
}

int3 pgiPosMod(int3 a, int3 n)
{
    const int3 r = a % n;
    return select(r < 0, r + n, r);
}

bool pgiUpdateThisFrame(uint slot, uint frame, uint period)
{
    return ((pgiHash(slot) % period) + frame) % period == 0u;
}

uint pgiProbeSlot(PgiData d, uint cascade, int3 stable)
{
    return cascade * d.probes_per_cascade + uint(stable.x + d.grid_dim.x * (stable.y + d.grid_dim.y * stable.z));
}

// Inverse of pgiProbeSlot: cascade and storage index of a probe slot.
void pgiSlotToStable(PgiData d, uint slot, out uint cascade, out int3 stable)
{
    cascade = slot / d.probes_per_cascade;
    const uint lin = slot - cascade * d.probes_per_cascade;
    const uint dx = uint(d.grid_dim.x);
    const uint dy = uint(d.grid_dim.y);
    stable = int3(int(lin % dx), int((lin / dx) % dy), int(lin / (dx * dy)));
}

int3 pgiExpectedLattice(PgiData d, PgiCascade cascade, int3 stable)
{
    return cascade.base + pgiPosMod(stable - cascade.base, d.grid_dim);
}

// uv in the atlas of direction `oct` (octahedral [0, 1]^2) inside the tile of `slot`.
float2 pgiAtlasUv(PgiData d, uint slot, uint tile, uint res, float2 oct)
{
    const uint2 tileIdx = uint2(slot % d.tiles_x, slot / d.tiles_x);
    const float2 px = float2(tileIdx * tile) + 1.0 + oct * float(res);
    return px / float2(float(d.tiles_x * tile), float(d.tiles_y * tile));
}

bool pgiProbeScheduled(PgiData d, uint slot, PgiProbeState st, int3 lattice, uint frame)
{
    if ((d.flags & PGI_FLAG_FREEZE) != 0u) {
        return false;
    }
    if (any(st.lattice != lattice)) {
        return true;
    }
    if ((st.info & PGI_AGE_MASK) < d.warm_updates) {
        return true;
    }
    const uint period = ((d.flags & PGI_FLAG_RELOCATE) != 0u && (st.info & PGI_INFO_INSIDE) != 0u) ? d.update_period * 4u : d.update_period;
    return pgiUpdateThisFrame(slot, frame, period);
}

struct PgiRayStats {
    uint rays;
    uint backfaces;
    float closestBack;
    float3 closestBackDir;
    float closestFront;
    float3 closestFrontDir;
    float farthestFront;
};

PgiRayStats pgiRayStatsInit()
{
    PgiRayStats st;
    st.rays = 0u;
    st.backfaces = 0u;
    st.closestBack = 1.0e5;
    st.closestBackDir = float3(0.0, 1.0, 0.0);
    st.closestFront = 1.0e5;
    st.closestFrontDir = float3(0.0, 1.0, 0.0);
    st.farthestFront = 0.0;
    return st;
}

void pgiAccumulateRay(inout PgiRayStats st, float3 dir, float signedDist)
{
    st.rays += 1u;
    const float dd = abs(signedDist);
    if (signedDist < 0.0) {
        st.backfaces += 1u;
        if (dd < st.closestBack) {
            st.closestBack = dd;
            st.closestBackDir = dir;
        }
        return;
    }
    if (dd < st.closestFront) {
        st.closestFront = dd;
        st.closestFrontDir = dir;
    }
    st.farthestFront = max(st.farthestFront, dd);
}

float pgiBackFraction(PgiRayStats st)
{
    return st.rays > 0u ? float(st.backfaces) / float(st.rays) : 0.0;
}

float pgiBadFraction(PgiRayStats st, float spacing)
{
    if (st.rays == 0u) {
        return 0.0;
    }
    if (st.farthestFront < PGI_RELOC_FREE_SPACE * spacing) {
        return 1.0;
    }
    return pgiBackFraction(st);
}

float3 pgiRelocate(PgiData d, float3 offset, PgiRayStats st, float spacing, uint movesSoFar, out bool moved)
{
    moved = false;
    const float maxOff = d.reloc_max * spacing;
    const float minFront = d.reloc_min_front * spacing;
    const float dead = PGI_RELOC_DEADBAND * spacing;
    if (movesSoFar >= PGI_MAX_RELOC_MOVES || st.rays == 0u) {
        return offset;
    }
    float3 target = offset;
    if (pgiBackFraction(st) > d.off_above && st.closestBack < 1.0e4) {
        target = offset + st.closestBackDir * (st.closestBack + minFront);
    } else if (st.closestFront < minFront) {
        target = offset - st.closestFrontDir * (minFront - st.closestFront);
    } else {
        const float len = length(offset);
        const float slack = st.closestFront - minFront;
        if (len > 1e-6 && slack > 2.0 * dead) {
            target = offset - offset / len * min(slack, len);
        }
    }
    target = clamp(target, float3(-maxOff, -maxOff, -maxOff), float3(maxOff, maxOff, maxOff));
    if (length(target - offset) < dead) {
        return offset;
    }
    moved = true;
    return target;
}

// Does `st` hold usable data for lattice coordinate `lattice`?
bool pgiProbeUsable(PgiProbeState st, int3 lattice)
{
    return all(st.lattice == lattice) && (st.info & PGI_AGE_MASK) != 0u && (st.info & PGI_INFO_INSIDE) == 0u;
}

float3 pgiProbePosition(PgiCascade cas, int3 lattice, PgiProbeState st)
{
    return (float3(lattice) + PGI_LATTICE_OFFSET) * cas.spacing + st.offset;
}

float pgiProbeFactor(PgiData d, uint slot, float3 probePos, float3 surfacePos, float3 samplePos, float3 N, out float cheb)
{
    const float3 toProbe = normalize(probePos - surfacePos);
    const float backface = (1.0 + dot(N, toProbe)) * 0.5;
    float weight = backface * backface + 0.01;
    const float3 probeToSample = samplePos - probePos;
    const float dist = max(length(probeToSample), 1e-4);
    const float2 visUv = pgiAtlasUv(d, slot, PGI_VIS_TILE, PGI_VIS_RES, pgiOctEncode(probeToSample / dist));
    const float2 moments = tex[NonUniformResourceIndex(d.vis_slot)].SampleLevel(smp[NonUniformResourceIndex(d.sampler_slot)], visUv, 0.0).xy;
    const float meanDist = moments.x;
    cheb = 1.0;
    if (dist > meanDist) {
        const float variance = abs(moments.y - meanDist * meanDist) + 1e-3;
        const float diff = dist - meanDist;
        const float c = variance / (variance + diff * diff);
        cheb = max(c * c * c, 0.0);
    }
    return weight * cheb;
}

void pgiSampleCascade(GlobalData g, PgiData d, uint c, float3 surfacePos, float3 samplePos, float3 N, float3 specDir, bool wantSpec, out float3 avgN, out float3 avgSpec, out float validWeight)
{
    const PgiCascade cas = d.cascades[c];
    const float3 grid = samplePos * cas.inv_spacing - PGI_LATTICE_OFFSET - float3(cas.base);
    const int3 i0 = int3(floor(grid));
    const float3 a = grid - float3(i0);
    const float2 octN = pgiOctEncode(N);
    const float2 octS = pgiOctEncode(specDir);

    float3 accN = float3(0.0, 0.0, 0.0);
    float3 accS = float3(0.0, 0.0, 0.0);
    float weightSum = 0.0;
    validWeight = 0.0;
    [unroll]
    for (uint k = 0u; k < 8u; ++k) {
        const int3 off = int3(int(k & 1u), int((k >> 1u) & 1u), int((k >> 2u) & 1u));
        const int3 lattice = cas.base + i0 + off;
        const uint slot = pgiProbeSlot(d, c, pgiPosMod(lattice, d.grid_dim));
        const PgiProbeState st = bmLoadProbeState(d.probes, slot);
        if (!pgiProbeUsable(st, lattice)) {
            continue;
        }
        const float3 w3 = lerp(float3(1.0, 1.0, 1.0) - a, a, float3(off));
        const float tri = w3.x * w3.y * w3.z;
        validWeight += tri;
        float cheb;
        float weight = tri * pgiProbeFactor(d, slot, pgiProbePosition(cas, lattice, st), surfacePos, samplePos, N, cheb);
        weight = tri > 0.0 ? max(weight, 1e-6) : 0.0;

        const float3 cn = tex[NonUniformResourceIndex(d.irr_slot)].SampleLevel(smp[NonUniformResourceIndex(d.sampler_slot)], pgiAtlasUv(d, slot, PGI_IRR_TILE, PGI_IRR_RES, octN), 0.0).rgb;
        // Blend in sqrt space (DDGI): less ringing between bright and dark probes.
        accN += weight * sqrt(max(cn, 0.0));
        if (wantSpec) {
            const float3 cs = tex[NonUniformResourceIndex(d.irr_slot)].SampleLevel(smp[NonUniformResourceIndex(d.sampler_slot)], pgiAtlasUv(d, slot, PGI_IRR_TILE, PGI_IRR_RES, octS), 0.0).rgb;
            accS += weight * sqrt(max(cs, 0.0));
        }
        weightSum += weight;
    }
    if (weightSum > 0.0) {
        const float3 mN = accN / weightSum;
        const float3 mS = accS / weightSum;
        avgN = mN * mN;
        avgSpec = wantSpec ? mS * mS : avgN;
    } else {
        avgN = float3(0.0, 0.0, 0.0);
        avgSpec = float3(0.0, 0.0, 0.0);
    }
}

// Continuous cascade index of the surface point at `viewRel` = point - camera (the CPU twin is pgi::selectCascade in pgi_math.hpp).
// Port of Timberdoodle's pgi_select_cascade_smooth_spherical (src/shader_lib/pgi.hlsl; Copyright 2023 Patrick Ahrens, Matej Sakmary,
// Apache License 2.0): the integer part is the finer cascade, the fraction the share of the next coarser one. The distance is measured in
// units of the cascade 0 safe range (spacing * (dim / 2 - 2) per axis) and the shares depend on it ONLY: never on the window position,
// which moves in whole lattice cells (an edge based fade jumped there). A cascade is only used inside its own safe range, which lies
// at least ~0.7 cell inside its window (the blend to the next cascade ends exactly at the safe range).
float pgiSelectCascade(PgiData d, float3 viewRel)
{
    const float3 safe0 = d.cascades[0].spacing * (float3(d.grid_dim / 2) - 2.0);
    const float n = length(viewRel / safe0);
    const float c = max(0.0, log2(max(n, 1e-6)) + 1.0);
    const float fl = floor(c);
    const float sel = fl + smoothstep(1.0 - d.cascade_blend, 1.0, c - fl);
    return (d.flags & PGI_FLAG_WORLD) != 0u ? min(sel, float(d.cascade_count - 1u)) : sel;
}

float pgiCascadeConfidence(float validWeight, bool terminal)
{
    return smoothstep(0.0, terminal ? 0.15 : 0.5, validWeight);
}

float pgiWorldEdgeFade(PgiData d, PgiCascade cas, float3 samplePos)
{
    const float3 grid = samplePos * cas.inv_spacing - PGI_LATTICE_OFFSET - float3(cas.base);
    const float3 m = min(grid, float3(d.grid_dim - 1) - grid);
    return smoothstep(0.0, 1.0, min(m.x, min(m.y, m.z)));
}

float3 pgiSampleRadianceEx(GlobalData g, float3 pos, float3 Ng, float3 N, float3 V, float3 specDir, bool wantSpec, bool ambientFallback, out float3 spec, out float confidence, out float handedDown)
{
    PgiData d = bmLoadPgiData(g.pgi);
    const float sel = pgiSelectCascade(d, pos - d.camera);
    const uint lower = uint(floor(sel));
    const float f = sel - float(lower);
    float3 acc = float3(0.0, 0.0, 0.0);
    float3 accSpec = float3(0.0, 0.0, 0.0);
    float carry = 0.0;  // share that the finer cascade could not provide
    float ambientShare = 0.0;
    handedDown = 0.0;   // diagnostics: the total share some cascade could not provide for lack of usable probes (it moved on to the next one)
    [unroll]
    for (uint k = 0u; k < 2u; ++k) {
        const uint c = lower + k;
        const float want = (k == 0u ? 1.0 - f : f) + carry;
        carry = 0.0;
        if (!(want > 0.0)) {
            continue;
        }
        if (c >= d.cascade_count) {
            ambientShare += want;
            continue;
        }
        const PgiCascade cas = d.cascades[c];
        const float3 biased = pos + (Ng * d.normal_bias + V * d.view_bias) * cas.spacing;
        float3 avgN;
        float3 avgS;
        float validW;
        pgiSampleCascade(g, d, c, pos, biased, N, specDir, wantSpec, avgN, avgS, validW);
        if (validW < 0.25) {
            float3 retryN;
            float3 retryS;
            float retryW;
            pgiSampleCascade(g, d, c, pos, pos, N, specDir, wantSpec, retryN, retryS, retryW);
            if (retryW > validW) {
                avgN = retryN;
                avgS = retryS;
                validW = retryW;
            }
        }
        float conf = pgiCascadeConfidence(validW, c + 1u == d.cascade_count);
        if ((d.flags & PGI_FLAG_WORLD) != 0u && c + 1u == d.cascade_count) {
            conf *= pgiWorldEdgeFade(d, cas, biased);
        }
        acc += want * conf * avgN;
        accSpec += want * conf * avgS;
        carry = want * (1.0 - conf);
        handedDown += carry;
    }
    ambientShare += carry;
    confidence = 1.0 - ambientShare;
    if (ambientFallback) {
        acc += ambientShare * ambientRadiance(N, g.ambient, g) * 0.5;
        accSpec += ambientShare * ambientRadiance(specDir, g.ambient, g) * 0.5;
    }
    spec = accSpec;
    return acc;
}

float3 pgiSampleRadiance(GlobalData g, float3 pos, float3 Ng, float3 N, float3 V, float3 specDir, bool wantSpec, bool ambientFallback, out float3 spec, out float confidence)
{
    float handedDown;
    return pgiSampleRadianceEx(g, pos, Ng, N, V, specDir, wantSpec, ambientFallback, spec, confidence, handedDown);
}

void pgiDebugWeights(PgiData d, uint c, float3 surfacePos, float3 samplePos, float3 N, out float w[8], out float tri[8], out float cheb[8], out uint kind[8], out float nearShare)
{
    const PgiCascade cas = d.cascades[c];
    const float3 grid = samplePos * cas.inv_spacing - PGI_LATTICE_OFFSET - float3(cas.base);
    const int3 i0 = int3(floor(grid));
    const float3 a = grid - float3(i0);
    float sum = 0.0;
    nearShare = 0.0;
    for (uint k = 0u; k < 8u; ++k) {
        const int3 off = int3(int(k & 1u), int((k >> 1u) & 1u), int((k >> 2u) & 1u));
        const int3 lattice = cas.base + i0 + off;
        const uint slot = pgiProbeSlot(d, c, pgiPosMod(lattice, d.grid_dim));
        const PgiProbeState st = bmLoadProbeState(d.probes, slot);
        const float3 w3 = lerp(float3(1.0, 1.0, 1.0) - a, a, float3(off));
        tri[k] = w3.x * w3.y * w3.z;
        w[k] = 0.0;
        cheb[k] = 1.0;
        kind[k] = 0u;
        if (any(st.lattice != lattice) || (st.info & PGI_AGE_MASK) == 0u) {
            kind[k] = 2u;
            continue;
        }
        if ((st.info & PGI_INFO_INSIDE) != 0u) {
            kind[k] = 1u;
            continue;
        }
        const float front = float((st.info >> PGI_INFO_FRONT_SHIFT) & PGI_INFO_FRONT_MASK) / 128.0;
        if (dot(st.offset, st.offset) > 1e-8 || front < 0.1) {
            nearShare += tri[k];
        }
        float cb;
        const float f = pgiProbeFactor(d, slot, pgiProbePosition(cas, lattice, st), surfacePos, samplePos, N, cb);
        cheb[k] = cb;
        w[k] = tri[k] > 0.0 ? max(tri[k] * f, 1e-6) : 0.0;
        sum += w[k];
    }
    if (sum > 0.0) {
        for (uint k = 0u; k < 8u; ++k) {
            w[k] /= sum;
        }
    }
}

float3 pgiHeat(float v)
{
    const float t = saturate(v);
    return float3(saturate(3.0 * t), saturate(3.0 * t - 1.0), saturate(3.0 * t - 2.0));
}

// --gi-debug 8 / 9 / 10 (see pgiDebugColor): probe quality, abrupt weight changes, dominant probe.
float3 pgiDebugProbeView(GlobalData g, float3 pos, float3 Ng, float3 N, float3 V, uint mode)
{
    PgiData d = bmLoadPgiData(g.pgi);
    const float sel = pgiSelectCascade(d, pos - d.camera);
    const uint c = min(uint(floor(sel)), d.cascade_count - 1u);
    const PgiCascade cas = d.cascades[c];
    const float3 biased = pos + (Ng * d.normal_bias + V * d.view_bias) * cas.spacing;
    float w[8];
    float tri[8];
    float cheb[8];
    uint kind[8];
    float nearShare;
    pgiDebugWeights(d, c, pos, biased, N, w, tri, cheb, kind, nearShare);
    if (mode == 8u) {
        float off = 0.0;
        float usable = 0.0;
        float seen = 0.0;
        for (uint k = 0u; k < 8u; ++k) {
            off += kind[k] == 1u ? tri[k] : 0.0;
            if (kind[k] == 0u) {
                usable += tri[k];
                seen += tri[k] * cheb[k];
            }
        }
        return float3(off, usable > 0.0 ? 1.0 - seen / usable : 1.0, nearShare);
    }
    if (mode == 10u) {
        const float3 palette[8] = { float3(1, 0, 0), float3(1, 0.5, 0), float3(1, 1, 0), float3(0, 1, 0), float3(0, 1, 1), float3(0, 0, 1), float3(1, 0, 1), float3(1, 1, 1) };
        uint best = 0u;
        for (uint k = 1u; k < 8u; ++k) {
            best = w[k] > w[best] ? k : best;
        }
        return palette[best] * w[best];
    }
    const float3 up = abs(N.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    const float3 t1 = normalize(cross(up, N));
    const float3 t2 = cross(N, t1);
    float worst = 0.0;
    for (uint i = 0u; i < 2u; ++i) {
        const float3 shift = (i == 0u ? t1 : t2) * 0.01;
        float w2[8];
        float tri2[8];
        float cheb2[8];
        uint kind2[8];
        float near2;
        pgiDebugWeights(d, c, pos + shift, biased + shift, N, w2, tri2, cheb2, kind2, near2);
        float l1 = 0.0;
        for (uint k = 0u; k < 8u; ++k) {
            l1 += abs(w2[k] - w[k]);
        }
        worst = max(worst, l1);
    }
    return pgiHeat(worst * 5.0);
}

float3 pgiDebugColor(GlobalData g, float3 pos, float3 Ng, float3 N, float3 V, uint mode)
{
    PgiData d = bmLoadPgiData(g.pgi);
    if (mode >= 11u) {
        float3 sp;
        float cf;
        float hd;
        pgiSampleRadianceEx(g, pos, Ng, N, V, N, false, false, sp, cf, hd);
        const float v = mode == 11u ? 1.0 - cf : hd;
        return float3(v, v, v);
    }
    if (mode >= 8u) {
        return pgiDebugProbeView(g, pos, Ng, N, V, mode);
    }
    float3 spec;
    float conf;
    pgiSampleRadiance(g, pos, Ng, N, V, N, false, false, spec, conf);
    const float sel = pgiSelectCascade(d, pos - d.camera);
    const uint c = min(uint(floor(sel)), d.cascade_count - 1u);
    const float3 palette[4] = { float3(1.0, 0.2, 0.2), float3(0.2, 1.0, 0.2), float3(0.3, 0.3, 1.0), float3(1.0, 1.0, 1.0) };
    const float3 firstColor = lerp(palette[min(c, 3u)], palette[min(c + 1u, 3u)], sel - floor(sel));
    float3 counts = float3(0.0, 0.0, 0.0);
    {
        const PgiCascade cas = d.cascades[c];
        const float3 biased = pos + (Ng * d.normal_bias + V * d.view_bias) * cas.spacing;
        const float3 grid = biased * cas.inv_spacing - PGI_LATTICE_OFFSET - float3(cas.base);
        const int3 i0 = int3(floor(grid));
        for (uint k = 0u; k < 8u; ++k) {
            const int3 off = int3(int(k & 1u), int((k >> 1u) & 1u), int((k >> 2u) & 1u));
            const int3 lattice = cas.base + i0 + off;
            const PgiProbeState st = bmLoadProbeState(d.probes, pgiProbeSlot(d, c, pgiPosMod(lattice, d.grid_dim)));
            if (any(st.lattice != lattice) || (st.info & PGI_AGE_MASK) == 0u) {
                counts.g += 0.125;
            } else if ((st.info & PGI_INFO_INSIDE) != 0u) {
                counts.r += 0.125;
            } else {
                counts.b += 0.125;
            }
        }
    }
    if (mode >= 4u && mode <= 7u) {
        const uint cc = mode - 4u;
        const PgiCascade cas = d.cascades[cc];
        const float3 biased = pos + (Ng * d.normal_bias + V * d.view_bias) * cas.spacing;
        float3 aN;
        float3 aS;
        float vw;
        pgiSampleCascade(g, d, cc, pos, biased, N, N, false, aN, aS, vw);
        return aN * 2.0;
    }
    if (mode == 1u) {
        return firstColor * conf;
    }
    if (mode == 2u) {
        return counts;
    }
    return float3(conf, conf, conf);
}

float3 pgiUpsampleHalf(GlobalData g, uint2 px, float viewZ, float3 N, uint gbufDepthSlot, uint gbufNormalSlot)
{
    PgiData d = bmLoadPgiData(g.pgi);
    const float2 t = float2(px) * 0.5;
    const int2 i0 = int2(floor(t));
    const float2 f = t - float2(i0);
    const int2 hmax = int2((g.render_size + 1u) / 2u) - 1;
    float3 acc = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;
    float3 nearest = float3(0.0, 0.0, 0.0);
    float nearestZ = 1.0e30;
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        const int2 o = int2(int(k & 1u), int(k >> 1u));
        const int2 ip = min(i0 + o, hmax);
        const float z = tex[NonUniformResourceIndex(gbufDepthSlot)].Load(int3(ip, 0)).x;
        if (!(z > 0.0)) {
            continue;  // sky texel: no GI
        }
        const float3 n = tex[NonUniformResourceIndex(gbufNormalSlot)].Load(int3(ip, 0)).xyz;
        const float3 gi = tex[NonUniformResourceIndex(d.gi_half_slot)].Load(int3(ip, 0)).rgb;
        const float2 b2 = lerp(float2(1.0, 1.0) - f, f, float2(o));
        const float dz = abs(z - viewZ) / (0.04 * viewZ + 0.03);
        const float w = b2.x * b2.y * exp(-dz * dz) * pow(saturate(dot(n, N)), 8.0);
        acc += gi * w;
        wsum += w;
        if (abs(z - viewZ) < nearestZ) {
            nearestZ = abs(z - viewZ);
            nearest = gi;
        }
    }
    return wsum > 1e-4 ? acc / wsum : nearest;
}
