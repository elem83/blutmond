#include "common/buffer_heap.slang"
#include "common/bindless.slang"
#include "common/raytracing.slang"
#include "common/gbuffer_math.slang"
#include "common/shadow_math.slang"
#include "common/shadow_geometry.slang"
#include "common/taa_math.slang"
#include "../src/shared/shadow.inl"

[[vk::push_constant]] ShadowPush pc;

[[vk::binding(0, 0)]] Texture2D<float> depthTex[16384];
[[vk::binding(0, 0)]] Texture2D<uint> normalTex[16384];  // R32_UINT geometric normals; also the R8_UINT group flags of the spatial mode
[[vk::binding(2, 0)]] [[vk::image_format("rg16f")]] RWTexture2D<float2> rawImg[4096];
[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outImg[4096];
[[vk::binding(2, 0)]] [[vk::image_format("r8ui")]] RWTexture2D<uint> flagsImg[4096];

uint2 shadowImageSize(GlobalData g)
{
    return (g.render_size + (pc.scale - 1u)) / pc.scale;
}

uint2 fullPixelOf(GlobalData g, uint2 shadowTexel)
{
    return min(shadowTexel * pc.scale, g.render_size - 1u);
}

groupshared uint sVoteBlocked;
groupshared uint sVoteLit;

bool traceDiskRay(GlobalData g, float3 worldPos, float3 Ng, uint k, uint rays, float rotation, out float hitT)
{
    const float3 dir = sunDiskDirection(g.sun_direction, g.sun_tan_radius, vogelDiskSample(k, rays, rotation));
    hitT = 0.0;
    if (dot(dir, Ng) <= 0.0) {
        return false;
    }
    return rayShadowHit(g, worldPos, dir, shadowRayMaxT(g), Ng, hitT);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadowTraceSpatial(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 size = shadowImageSize(g);
    const uint2 px = tid.xy;  // shadow texel
    const bool inside = all(px < size);
    const uint2 fp = fullPixelOf(g, min(px, size - 1u));
    float2 result = float2(1.0, 0.0);  // sky: lit
    bool needRays = false;
    float3 worldPos = float3(0.0, 0.0, 0.0);
    float3 Ng = float3(0.0, 1.0, 0.0);
    if (inside) {
        const float depth = depthTex[pc.depth_slot].Load(int3(int2(fp), 0));
        if (depth > 0.0) {
            Ng = unpackOct(normalTex[pc.normal_slot].Load(int3(int2(fp), 0)));
            if (dot(Ng, g.sun_direction) <= 0.0) {
                result = float2(0.0, 0.0);  // facing away from the sun: the shading term is 0 anyway
            } else {
                const float viewZ = g.camera.near_plane / depth;
                const float4 tanT = viewRayTanTransform(g);
                const float3 viewPos = viewPositionFromDepth(tanT, pixelCenterToNdc(g, float2(fp) + 0.5), viewZ);
                worldPos = g.camera.position + mul(viewPos, (float3x3)g.camera.view);  // v * R = R^T v
                needRays = true;
            }
        }
    }
    const uint rays = clamp(g.shadow_rays, 1u, SHADOW_MAX_RAYS);
    const float rotation = shadowSpatialRotationStbn(g.stbn_slot, px, 0u);
    if (groupIndex == 0u) {
        sVoteBlocked = 0u;
        sVoteLit = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    float blocked = 0.0;
    float distSum = 0.0;
    if (needRays) {
        float hitT;
        if (traceDiskRay(g, worldPos, Ng, 0u, rays, rotation, hitT)) {
            blocked += 1.0;
            distSum += hitT;
            InterlockedAdd(sVoteBlocked, 1u);
        } else {
            InterlockedAdd(sVoteLit, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    const bool uniformTile = (sVoteBlocked == 0u || sVoteLit == 0u);
    if (needRays && !uniformTile && rays > 1u) {
        for (uint k = 1u; k < rays; ++k) {
            float hitT;
            if (traceDiskRay(g, worldPos, Ng, k, rays, rotation, hitT)) {
                blocked += 1.0;
                distSum += hitT;
            }
        }
        result = float2(1.0 - blocked / float(rays), blocked > 0.0 ? distSum / blocked : 0.0);
    } else if (needRays) {
        result = float2(1.0 - blocked, blocked > 0.0 ? distSum : 0.0);
    }
    if (groupIndex == 0u) {
        sVoteBlocked = 0u;
        sVoteLit = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (inside) {
        rawImg[pc.out_slot][px] = result;
        if (result.x < 0.999) {
            InterlockedAdd(sVoteBlocked, 1u);
        }
        if (result.x > 0.001) {
            InterlockedAdd(sVoteLit, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (groupIndex == 0u) {
        uint groupFlag = 0u;
        if (sVoteBlocked > 0u && sVoteLit > 0u) {
            groupFlag = 2u;
        } else if (sVoteBlocked > 0u) {
            groupFlag = 1u;
        }
        flagsImg[pc.flags_storage_slot][gid.xy] = groupFlag;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadowTrace(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 px = tid.xy;  // shadow texel
    if (any(px >= shadowImageSize(g))) {
        return;
    }
    const uint2 fp = fullPixelOf(g, px);
    float2 result = float2(1.0, 0.0);  // sky: lit
    const float depth = depthTex[pc.depth_slot].Load(int3(int2(fp), 0));
    if (depth > 0.0) {
        const float3 Ng = unpackOct(normalTex[pc.normal_slot].Load(int3(int2(fp), 0)));
        const float3 L = g.sun_direction;
        if (dot(Ng, L) <= 0.0) {
            result = float2(0.0, 0.0);  // facing away from the sun: the shading term is 0 anyway
        } else {
            const float viewZ = g.camera.near_plane / depth;
            const float4 tanT = viewRayTanTransform(g);
            const float3 viewPos = viewPositionFromDepth(tanT, pixelCenterToNdc(g, float2(fp) + 0.5), viewZ);
            const float3 worldPos = g.camera.position + mul(viewPos, (float3x3)g.camera.view);  // v * R = R^T v
            if ((pc.flags & SHADOW_PUSH_HISTORY_VALID) != 0u && (g.shadow_flags & (SHADOW_FLAG_NO_TEMPORAL | SHADOW_FLAG_NO_SKIP)) == 0u) {
                const float2 velocity = tex[pc.velocity_slot].Load(int3(int2(fp), 0)).xy;
                if (all(abs(velocity) < TAA_INVALID_VELOCITY * 0.5)) {
                    const int2 q = int2(floor((float2(fp) - velocity) / float(pc.scale) + 0.5));  // nearest history texel
                    const int2 hiPx = int2(shadowImageSize(g)) - 1;
                    if (all(q >= int2(0, 0)) && all(q <= hiPx)) {
                        const float4 h = tex[pc.history_slot].Load(int3(q, 0));
                        const float expectedPrevZ = -mul(g.camera_prev.view, float4(worldPos, 1.0)).z;
                        const uint pixelHash = uint(stbnSample(g.stbn_slot, px, 0u) * 256.0);
                        if (shadowHistoryDepthMatches(h.z, expectedPrevZ) && shadowStableHistory(h.x, h.y, h.w) &&
                            shadowSkipTrace(g.frame_index, pixelHash)) {
                            rawImg[pc.out_slot][px] = float2(-1.0, 0.0);
                            return;
                        }
                    }
                }
            }
            const uint rays = clamp(g.shadow_rays, 1u, SHADOW_MAX_RAYS);
            float blocked = 0.0;
            float distSum = 0.0;
            for (uint k = 0u; k < rays; ++k) {
                const float2 u = shadowRayRandomsStbn(g.stbn_slot, px, g.frame_index, k, rays);
                const float3 dir = sunConeDirection(L, g.sun_tan_radius, u.x, u.y);
                if (dot(dir, Ng) <= 0.0) {
                    continue;
                }
                float hitT;
                if (rayShadowHit(g, worldPos, dir, shadowRayMaxT(g), Ng, hitT)) {
                    blocked += 1.0;
                    distSum += hitT;
                }
            }
            result = float2(1.0 - blocked / float(rays), blocked > 0.0 ? distSum / blocked : 0.0);
        }
    }
    rawImg[pc.out_slot][px] = result;
}

float shadowBlurTap(GlobalData g, bool vertical, int2 q, uint2 fq, out float2 value)
{
    float z;
    if (vertical) {
        const float4 t = tex[pc.in_slot].Load(int3(q, 0));
        value = t.xy;
        z = t.z;
    } else {
        value = tex[pc.in_slot].Load(int3(q, 0)).xy;
        const float d = depthTex[pc.depth_slot].Load(int3(int2(fq), 0));
        z = d > 0.0 ? g.camera.near_plane / d : 0.0;
    }
    return z;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadowBlur(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 px = tid.xy;  // shadow texel
    const uint2 size = shadowImageSize(g);
    if (any(px >= size)) {
        return;
    }
    const bool vertical = pc.iteration == 1u;
    const int2 axis = vertical ? int2(0, 1) : int2(1, 0);
    const int2 ip = int2(px);
    const int2 hiPx = int2(size) - 1;
    const uint2 fp = fullPixelOf(g, px);
    float2 c;
    const float viewZ = shadowBlurTap(g, vertical, ip, fp, c);
    if (!(viewZ > 0.0)) {
        outImg[pc.out_slot][px] = float4(1.0, 0.0, 0.0, 0.0);  // sky
        return;
    }

    const int2 group = ip / 8;
    const int2 hiGroup = (hiPx / 8);
    uint flagMask = 0u;
    [unroll]
    for (int gy = -1; gy <= 1; ++gy) {
        [unroll]
        for (int gx = -1; gx <= 1; ++gx) {
            const uint f = normalTex[pc.flags_sampled_slot].Load(int3(clamp(group + int2(gx, gy), int2(0, 0), hiGroup), 0));
            flagMask |= 1u << min(f, 2u);
        }
    }
    const bool needed = ((flagMask & 4u) != 0u) || ((flagMask & 3u) == 3u);
    if (!needed) {
        outImg[pc.out_slot][px] = float4(c.x, c.y, viewZ, 0.0);
        return;
    }
    float blockerDist = c.y;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            blockerDist = max(blockerDist, tex[pc.in_slot].Load(int3(clamp(ip + int2(dx, dy), int2(0, 0), hiPx), 0)).y);
        }
    }

    const float pixelsPerUnitAtOne = 0.5 * float(g.render_size.y) * abs(g.camera.proj[1][1]) / float(pc.scale);
    const float sigma = shadowBlurSigma(penumbraRadiusPixels(blockerDist, g.sun_tan_radius, viewZ, pixelsPerUnitAtOne));
    const int radius = shadowBlurRadius(sigma);
    const float3 Ng = unpackOct(normalTex[pc.normal_slot].Load(int3(int2(fp), 0)));
    const float3 Nv = mul((float3x3)g.camera.view, Ng);
    const float4 tanT = viewRayTanTransform(g);
    const float3 centreView = viewPositionFromDepth(tanT, pixelCenterToNdc(g, float2(fp) + 0.5), viewZ);
    const float planeTol = SHADOW_PLANE_TOLERANCE * viewZ;

    float visSum = c.x;
    float weightSum = 1.0;
    float distSum = c.y > 0.0 ? c.y : 0.0;
    float distWeight = c.y > 0.0 ? 1.0 : 0.0;
    for (int o = 1; o <= radius; ++o) {
        [unroll]
        for (int side = 0; side < 2; ++side) {
            const int offset = side == 0 ? -o : o;
            const int2 q = ip + axis * offset;
            if (any(q < int2(0, 0)) || any(q > hiPx)) {
                continue;
            }
            const uint2 fq = fullPixelOf(g, uint2(q));
            float2 t;
            const float tapZ = shadowBlurTap(g, vertical, q, fq, t);
            if (!(tapZ > 0.0)) {
                continue;
            }
            const float3 tapView = viewPositionFromDepth(tanT, pixelCenterToNdc(g, float2(fq) + 0.5), tapZ);
            const float3 tapNg = unpackOct(normalTex[pc.normal_slot].Load(int3(int2(fq), 0)));
            const float w = shadowBlurTapWeight(offset, sigma, dot(Nv, tapView - centreView), planeTol, dot(Ng, tapNg));
            visSum += t.x * w;
            weightSum += w;
            if (t.y > 0.0) {
                distSum += t.y * w;
                distWeight += w;
            }
        }
    }
    outImg[pc.out_slot][px] = float4(visSum / weightSum, distWeight > 0.0 ? distSum / distWeight : 0.0, viewZ, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadowTemporal(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 px = tid.xy;  // shadow texel
    const uint2 size = shadowImageSize(g);
    if (any(px >= size)) {
        return;
    }
    const int2 ip = int2(px);
    const int2 hiPx = int2(size) - 1;
    const uint2 fp = fullPixelOf(g, px);
    const float depth = depthTex[pc.depth_slot].Load(int3(int2(fp), 0));
    if (!(depth > 0.0)) {
        outImg[pc.out_slot][px] = float4(1.0, 0.0, 0.0, 0.0);
        return;
    }
    const float viewZ = g.camera.near_plane / depth;
    const float2 cur = tex[pc.in_slot].Load(int3(ip, 0)).xy;

    // Visibility range of the 3x3 neighbourhood of this frame's samples (the ghosting guard).
    float lo = 1.0;
    float hi = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            const float v = tex[pc.in_slot].Load(int3(clamp(ip + int2(dx, dy), int2(0, 0), hiPx), 0)).x;
            if (v >= 0.0) {  // -1: not traced this frame
                lo = min(lo, v);
                hi = max(hi, v);
            }
        }
    }

    const float4 tanT = viewRayTanTransform(g);
    const float3 viewPos = viewPositionFromDepth(tanT, pixelCenterToNdc(g, float2(fp) + 0.5), viewZ);
    const float3 worldPos = g.camera.position + mul(viewPos, (float3x3)g.camera.view);
    const float expectedPrevZ = -mul(g.camera_prev.view, float4(worldPos, 1.0)).z;

    const float2 velocity = tex[pc.velocity_slot].Load(int3(int2(fp), 0)).xy;
    const bool useHistory = (pc.flags & SHADOW_PUSH_HISTORY_VALID) != 0u && (g.shadow_flags & SHADOW_FLAG_NO_TEMPORAL) == 0u &&
                            all(abs(velocity) < TAA_INVALID_VELOCITY * 0.5);
    float4 history = float4(0.0, 0.0, 0.0, 0.0);
    float4 nearest = float4(1.0, 0.0, 0.0, 0.0);  // the texel the trace pass looked at when it skipped this pixel
    float historyWeight = 0.0;
    if (useHistory) {
        const int2 qn = clamp(int2(floor((float2(fp) - velocity) / float(pc.scale) + 0.5)), int2(0, 0), hiPx);
        nearest = tex[pc.history_slot].Load(int3(qn, 0));
        const float2 pos = (float2(fp) - velocity) / float(pc.scale);
        const float2 base = floor(pos);
        const float2 f = pos - base;
        [unroll]
        for (int oy = 0; oy <= 1; ++oy) {
            [unroll]
            for (int ox = 0; ox <= 1; ++ox) {
                const int2 q = int2(base) + int2(ox, oy);
                if (any(q < int2(0, 0)) || any(q > hiPx)) {
                    continue;
                }
                const float w = (ox == 1 ? f.x : 1.0 - f.x) * (oy == 1 ? f.y : 1.0 - f.y);
                const float4 h = tex[pc.history_slot].Load(int3(q, 0));
                if (w > 0.0 && shadowHistoryDepthMatches(h.z, expectedPrevZ)) {
                    history += h * w;
                    historyWeight += w;
                }
            }
        }
    }

    float vis = cur.x;
    float dist = cur.y;
    float count = 1.0;
    if (cur.x < 0.0) {
        if (historyWeight >= 0.5) {
            history /= historyWeight;
        } else {
            history = nearest;
        }
        outImg[pc.out_slot][px] = float4(history.x, history.y, viewZ, shadowNextCount(history.w));
        return;
    }
    if (historyWeight >= 0.5) {
        history /= historyWeight;
        const float visHistory = clamp(history.x, lo, hi);
        const float alpha = shadowBlendAlpha(history.w);
        vis = lerp(visHistory, cur.x, alpha);
        if (cur.y > 0.0) {
            dist = history.y > 0.0 ? lerp(history.y, cur.y, alpha) : cur.y;
        } else {
            dist = history.y;  // nothing blocked this frame: the penumbra estimate of the history stays
        }
        count = shadowNextCount(history.w);
    }
    outImg[pc.out_slot][px] = float4(vis, dist, viewZ, count);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shadowAtrous(uint3 tid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 px = tid.xy;  // shadow texel
    const uint2 size = shadowImageSize(g);
    if (any(px >= size)) {
        return;
    }
    const int2 ip = int2(px);
    const int2 hiPx = int2(size) - 1;
    const uint2 fp = fullPixelOf(g, px);
    const float4 c = tex[pc.in_slot].Load(int3(ip, 0));
    const float pixelsPerUnitAtOne = 0.5 * float(g.render_size.y) * abs(g.camera.proj[1][1]) / float(pc.scale);
    const float radius = penumbraRadiusPixels(c.y, g.sun_tan_radius, c.z, pixelsPerUnitAtOne);
    if (!(c.z > 0.0) || !(radius > float(pc.step)) || shadowStableHistory(c.x, c.y, c.w)) {  // stable (lit / umbra for many frames): already clean
        outImg[pc.out_slot][px] = c;
        return;
    }
    const float3 Ng = unpackOct(normalTex[pc.normal_slot].Load(int3(int2(fp), 0)));
    const float3 Nv = mul((float3x3)g.camera.view, Ng);
    const float4 tanT = viewRayTanTransform(g);
    const float3 centreView = viewPositionFromDepth(tanT, pixelCenterToNdc(g, float2(fp) + 0.5), c.z);
    const float planeTol = SHADOW_PLANE_TOLERANCE * c.z;
    const int step = int(pc.step);

    float visSum = 0.0;
    float weightSum = 0.0;
    float distSum = 0.0;
    float distWeight = 0.0;
    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            const int2 q = ip + int2(dx, dy) * step;
            if (any(q < int2(0, 0)) || any(q > hiPx)) {
                continue;
            }
            float4 t = c;
            float planeDistance = 0.0;
            if (dx != 0 || dy != 0) {
                t = tex[pc.in_slot].Load(int3(q, 0));
                if (!(t.z > 0.0)) {
                    continue;
                }
                const float3 tapView = viewPositionFromDepth(tanT, pixelCenterToNdc(g, float2(fullPixelOf(g, uint2(q))) + 0.5), t.z);
                planeDistance = dot(Nv, tapView - centreView);
            }
            const float w = atrousTapWeight(dx, dy, pc.step, planeDistance, planeTol, radius);
            visSum += t.x * w;
            weightSum += w;
            if (t.y > 0.0) {
                distSum += t.y * w;
                distWeight += w;
            }
        }
    }
    const float vis = weightSum > 0.0 ? visSum / weightSum : c.x;
    const float dist = distWeight > 0.0 ? distSum / distWeight : c.y;
    outImg[pc.out_slot][px] = float4(vis, dist, c.z, c.w);
}
