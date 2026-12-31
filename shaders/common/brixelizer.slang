#pragma once
#include "buffer_heap.slang"
#include "../src/shared/brixelizer.inl"

[[vk::binding(0, 0)]] Texture3D<float> brixSdfAtlasTex[16384];
[[vk::binding(1, 0)]] SamplerState brixSamplers[64];

uint brixLoadUint(uint slot, uint elemIndex)
{
    return bmLoadUint(BMRef(slot, 0u), elemIndex);
}

float3 brixLoadFloat3(uint slot, uint floatIndex)
{
    return float3(
        asfloat(bmLoadUint(BMRef(slot, 0u), floatIndex + 0u)),
        asfloat(bmLoadUint(BMRef(slot, 0u), floatIndex + 1u)),
        asfloat(bmLoadUint(BMRef(slot, 0u), floatIndex + 2u)));
}

BrixCascadeInfo brixLoadCascadeInfo(uint contextInfoSlot, uint cascadeId)
{
    const uint base = 4u + cascadeId * 32u;
    BrixCascadeInfo c;
    c.grid_min = brixLoadFloat3(contextInfoSlot, base + 0u);
    c.voxel_size = asfloat(brixLoadUint(contextInfoSlot, base + 3u));
    c.grid_max = brixLoadFloat3(contextInfoSlot, base + 4u);
    c.flags = brixLoadUint(contextInfoSlot, base + 7u);
    c.clipmap_offset = uint3(brixLoadUint(contextInfoSlot, base + 8u), brixLoadUint(contextInfoSlot, base + 9u), brixLoadUint(contextInfoSlot, base + 10u));
    c.pad0 = brixLoadUint(contextInfoSlot, base + 11u);
    c.clipmap_invalidation_offset = asint(uint3(brixLoadUint(contextInfoSlot, base + 12u), brixLoadUint(contextInfoSlot, base + 13u), brixLoadUint(contextInfoSlot, base + 14u)));
    c.pad1 = brixLoadUint(contextInfoSlot, base + 15u);
    c.ioffset = asint(uint3(brixLoadUint(contextInfoSlot, base + 16u), brixLoadUint(contextInfoSlot, base + 17u), brixLoadUint(contextInfoSlot, base + 18u)));
    c.index = brixLoadUint(contextInfoSlot, base + 19u);
    c.grid_mid = brixLoadFloat3(contextInfoSlot, base + 20u);
    c.is_enabled = brixLoadUint(contextInfoSlot, base + 23u);
    c.rel_grid_min_fp16 = uint2(brixLoadUint(contextInfoSlot, base + 24u), brixLoadUint(contextInfoSlot, base + 25u));
    c.rel_grid_max_fp16 = uint2(brixLoadUint(contextInfoSlot, base + 26u), brixLoadUint(contextInfoSlot, base + 27u));
    c.pad2 = brixLoadUint(contextInfoSlot, base + 28u);
    c.pad3 = brixLoadUint(contextInfoSlot, base + 29u);
    c.ivoxel_size = asfloat(brixLoadUint(contextInfoSlot, base + 30u));
    c.is_initialized = brixLoadUint(contextInfoSlot, base + 31u);
    return c;
}

uint brixFlattenPot(uint3 coord, uint p)
{
    return coord.x | (coord.y << p) | (coord.z << (2u * p));
}

uint3 brixUnflattenPot(uint idx, uint p)
{
    const uint m = (1u << p) - 1u;
    return uint3(idx & m, (idx >> p) & m, (idx >> (2u * p)) & m);
}

bool brixIntersectAabb(float3 origin, float3 invDir, float3 bmin, float3 bmax, out float tmin, out float tmax)
{
    const float3 t0 = (bmin - origin) * invDir;
    const float3 t1 = (bmax - origin) * invDir;
    const float3 tlo = min(t0, t1);
    const float3 thi = max(t0, t1);
    tmin = max(max(tlo.x, tlo.y), tlo.z);
    tmax = min(min(thi.x, thi.y), thi.z);
    return tmax >= max(tmin, 0.0);
}

float brixIntersectCorner(BrixCascadeInfo cinfo, float3 cornerSign, float3 cursor, float3 invDir, float eps, out uint3 coord, float voxelK)
{
    const float3 relOrigin = cinfo.grid_min - cursor;
    const float step = cinfo.voxel_size * voxelK;
    coord = uint3(max(float3(0.0), -relOrigin / step));
    const float3 nodeMax = relOrigin + (float3(coord) + cornerSign) * step;
    const float3 tbot = invDir * nodeMax;
    return min(tbot.x, min(tbot.y, tbot.z)) + eps;
}

uint3 brixGetAtlasOffset(uint brickId)
{
    const uint dim = 8u;
    const uint offset = brickId & BRIX_BRICK_ID_MASK;
    const uint bperdim = 64u;
    const uint x = offset % bperdim;
    const uint y = (offset / bperdim) % bperdim;
    const uint z = offset / (bperdim * bperdim);
    return uint3(x, y, z) * dim;
}

float brixSampleDistance(uint atlasSlot, uint samplerSlot, float3 uvwMin, float3 uvwMax, float3 uvw)
{
    const float3 atlasUvw = lerp(uvwMin, uvwMax, uvw);
    return brixSdfAtlasTex[NonUniformResourceIndex(atlasSlot)].SampleLevel(brixSamplers[NonUniformResourceIndex(samplerSlot)], atlasUvw, 0.0);
}

float3 brixGetHitNormal(uint atlasSlot, uint samplerSlot, uint brickId, float3 uvw)
{
    const uint3 brickOffset = brixGetAtlasOffset(brickId);
    const float3 uvwMin = (float3(brickOffset) + 0.5) / BRIX_ATLAS_SIZE;
    const float3 uvwMax = (float3(brickOffset) + 7.5) / BRIX_ATLAS_SIZE;
    const float eps = 0.25 / 7.0;
    float4 k = float4(1.0, 1.0, 1.0, 0.0);
    if (uvw.x > 0.5) k.x = -k.x;
    if (uvw.y > 0.5) k.y = -k.y;
    if (uvw.z > 0.5) k.z = -k.z;
    const float fc = brixSampleDistance(atlasSlot, samplerSlot, uvwMin, uvwMax, uvw);
    const float3 g = float3(
        k.x * (brixSampleDistance(atlasSlot, samplerSlot, uvwMin, uvwMax, uvw + k.xww * eps) - fc),
        k.y * (brixSampleDistance(atlasSlot, samplerSlot, uvwMin, uvwMax, uvw + k.wyw * eps) - fc),
        k.z * (brixSampleDistance(atlasSlot, samplerSlot, uvwMin, uvwMax, uvw + k.wwz * eps) - fc));
    const float len2 = dot(g, g);
    if (len2 < 1e-10 || any(isnan(g))) {
        const float3 fallback = uvw - 0.5;
        const float fl = dot(fallback, fallback);
        return fl > 1e-10 ? fallback * rsqrt(fl) : float3(0.0, 1.0, 0.0);
    }
    return g * rsqrt(len2);
}

bool brixTraverseImpl(uint contextInfoSlot, uint brickAabbsSlot, uint atlasSlot, uint samplerSlot, uint cascadeCount, BrixCascadeSlots cascades[4], float3 origin, float3 dir, float tMin, float tMax, uint iterLimit, uint sdfSteps, float travEps, out float outT, out uint outBrickId, out float3 outUvw, out bool outAborted)
{
    outT = tMax;
    outBrickId = BRIX_INVALID_ID;
    outUvw = float3(0.5);
    outAborted = false;
    const float3 safeDir = float3(
        abs(dir.x) < 1e-6 ? (dir.x < 0.0 ? -1e-6 : 1e-6) : dir.x,
        abs(dir.y) < 1e-6 ? (dir.y < 0.0 ? -1e-6 : 1e-6) : dir.y,
        abs(dir.z) < 1e-6 ? (dir.z < 0.0 ? -1e-6 : 1e-6) : dir.z);
    const float3 invDir = 1.0 / safeDir;
    const float3 cornerSign = float3(
        dir.x > 0.0 ? 1.0 : 0.0,
        dir.y > 0.0 ? 1.0 : 0.0,
        dir.z > 0.0 ? 1.0 : 0.0);

    float rayT = tMin;

    for (uint ci = 0u; ci < cascadeCount && ci < BRIX_MAX_CASCADES; ++ci) {
        const BrixCascadeInfo cinfo = brixLoadCascadeInfo(contextInfoSlot, ci);
        if (cinfo.is_enabled == 0u || cinfo.is_initialized == 0u) {
            continue;
        }
        const uint aabbSlot = cascades[ci].aabb_tree_slot;
        const uint brickMapSlot = cascades[ci].brick_map_slot;
        const float origT = rayT;
        const float eps = cinfo.voxel_size / 1024.0;
        float3 cursor = origin + dir * rayT;
        if (!all(cursor > cinfo.grid_min) || !all(cursor < cinfo.grid_max)) {
            continue;
        }

        const uint rootBase = (16u * 16u * 16u) + (2u * 4u * 4u * 4u) * 3u;
        const float3 casMin = brixLoadFloat3(aabbSlot, rootBase);
        const float3 casMax = brixLoadFloat3(aabbSlot, rootBase + 3u);
        float casHitMin = 0.0;
        float casHitMax = 0.0;
        uint localIter = 0u;

        if (brixIntersectAabb(origin, invDir, casMin, casMax, casHitMin, casHitMax)) {
            float stampSize = 16.0;
            uint level = 0u;
            float topMax = 0.0;
            casHitMax = min(casHitMax, tMax);

            while (rayT < casHitMax) {
                ++localIter;
                if (localIter > iterLimit) {
                    break;
                }
                cursor = origin + dir * rayT;
                uint3 stampCoord;
                const float stampHitMax = rayT + brixIntersectCorner(cinfo, cornerSign, cursor, invDir, eps, stampCoord, stampSize);
                const uint stampIdx = brixFlattenPot(stampCoord, 2u << level);
                float3 sMin;
                float3 sMax;
                if (level == 0u) {
                    topMax = stampHitMax;
                    const uint base = (16u * 16u * 16u) + (2u * stampIdx) * 3u;
                    sMin = brixLoadFloat3(aabbSlot, base);
                    sMax = brixLoadFloat3(aabbSlot, base + 3u);
                } else {
                    const uint pack = brixLoadUint(aabbSlot, stampIdx);
                    if (pack == BRIX_INVALID_BOTTOM_NODE) {
                        sMin = float3(0.0);
                        sMax = float3(0.0);
                    } else {
                        const uint3 imin = brixUnflattenPot(pack & 0x7fffu, 5u);
                        const uint3 imax = brixUnflattenPot((pack >> 16u) & 0x7fffu, 5u);
                        const float3 sw = float3(stampCoord) * cinfo.voxel_size * 4.0 + cinfo.grid_min;
                        sMin = sw + float3(imin) * cinfo.voxel_size / 8.0;
                        sMax = sw + float3(imax + 1u) * cinfo.voxel_size / 8.0;
                    }
                }

                float sHitMin = 0.0;
                float sHitMax = 0.0;
                if (asuint(sMin.x) == asuint(sMax.x) || !brixIntersectAabb(origin, invDir, sMin, sMax, sHitMin, sHitMax)) {
                    rayT = stampHitMax;
                    if (level != 0u && rayT > topMax) {
                        level = 0u;
                        stampSize = 16.0;
                    }
                    continue;
                }
                if (level == 0u) {
                    level = 1u;
                    stampSize = 4.0;
                    continue;
                }

                sHitMax = min(sHitMax, tMax);
                while (rayT < sHitMax) {
                    ++localIter;
                    if (localIter > iterLimit) {
                        break;
                    }
                    cursor = origin + dir * rayT;
                    uint3 voxel;
                    float voxelHitMax = brixIntersectCorner(cinfo, cornerSign, cursor, invDir, eps, voxel, 1.0);
                    if (voxelHitMax < eps) {
                        rayT += voxelHitMax;
                        break;
                    }
                    voxelHitMax += rayT;
                    const uint3 wrapped = (voxel + cinfo.clipmap_offset) & uint3(BRIX_WRAP_MASK);
                    const uint brickId = brixLoadUint(brickMapSlot, brixFlattenPot(wrapped, 6u));
                    if (brickId == BRIX_UNINITIALIZED_ID) {
                        localIter = iterLimit + 1u;
                        break;
                    }
                    if ((brickId & BRIX_BRICK_ID_MASK) != BRIX_INVALID_ID) {
                        const float3 voxelMin = float3(voxel) * cinfo.voxel_size + cinfo.grid_min;
                        const uint bpack = brixLoadUint(brickAabbsSlot, brickId & BRIX_BRICK_ID_MASK);
                        const uint3 bumin = brixUnflattenPot(bpack & 0x1ffu, 3u);
                        const uint3 bumax = brixUnflattenPot((bpack >> 9u) & 0x1ffu, 3u) + 1u;
                        const float pad = cinfo.voxel_size / 14.0;
                        const float step = cinfo.voxel_size / 7.0;
                        const float3 bMin = voxelMin - pad + float3(bumin) * step;
                        const float3 bMax = voxelMin - pad + float3(bumax) * step;
                        float bHitMin = 0.0;
                        float bHitMax = 0.0;
                        if (brixIntersectAabb(cursor, invDir, bMin, bMax, bHitMin, bHitMax)) {
                            bHitMin = max(bHitMin, 0.0);
                            float3 uvw = (cursor + bHitMin * dir - voxelMin) * cinfo.ivoxel_size;
                            float totalDist = 0.0;
                            const uint3 boff = brixGetAtlasOffset(brickId);
                            const float3 uvwMin = (float3(boff) + 0.5) / BRIX_ATLAS_SIZE;
                            const float3 uvwMax = uvwMin + 7.0 / BRIX_ATLAS_SIZE;
                            for (uint i = 0u; i < sdfSteps; ++i) {
                                const float dist = brixSampleDistance(atlasSlot, samplerSlot, uvwMin, uvwMax, uvw) - travEps;
                                if (dist < travEps) {
                                    outT = rayT + bHitMin + totalDist * cinfo.voxel_size;
                                    if (outT > tMax) {
                                        return false;
                                    }
                                    outBrickId = brickId;
                                    outUvw = saturate(uvw);
                                    return true;
                                }
                                uvw += dir * dist;
                                totalDist += dist;
                                if (any(abs(uvw - 0.5) > 0.501)) {
                                    break;
                                }
                            }
                        }
                    }
                    rayT = voxelHitMax;
                }

                if (rayT > topMax) {
                    level = 0u;
                    stampSize = 16.0;
                }
                if (localIter > iterLimit) {
                    break;
                }
                rayT = stampHitMax;
            }
        }

        if (localIter > iterLimit) {
            outAborted = true;
            outT = rayT;
            rayT = max(origT, rayT - cinfo.voxel_size);
            continue;
        }
        float fullMin = 0.0;
        float fullMax = 0.0;
        brixIntersectAabb(origin, invDir, cinfo.grid_min, cinfo.grid_max, fullMin, fullMax);
        rayT = max(origT, fullMax - cinfo.voxel_size);
    }
    return false;
}

bool brixTraverse(uint contextInfoSlot, uint brickAabbsSlot, uint atlasSlot, uint samplerSlot, uint cascadeCount, BrixCascadeSlots cascades[4], float3 origin, float3 dir, float tMin, float tMax, out float outT, out uint outBrickId, out float3 outUvw, out bool outAborted)
{
    return brixTraverseImpl(contextInfoSlot, brickAabbsSlot, atlasSlot, samplerSlot, cascadeCount, cascades, origin, dir, tMin, tMax, 96u, 12u, 0.015, outT, outBrickId, outUvw, outAborted);
}

bool brixTraverseShadow(uint contextInfoSlot, uint brickAabbsSlot, uint atlasSlot, uint samplerSlot, uint cascadeCount, BrixCascadeSlots cascades[4], float3 origin, float3 dir, float tMin, float tMax)
{
    float t = 0.0;
    uint brick = 0u;
    float3 uvw = float3(0.5);
    bool aborted = false;
    return brixTraverseImpl(contextInfoSlot, brickAabbsSlot, atlasSlot, samplerSlot, cascadeCount, cascades, origin, dir, tMin, tMax, 12u, 4u, 0.025, t, brick, uvw, aborted);
}
