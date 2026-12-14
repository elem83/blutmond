// GTAO ambient occlusion: three compute entry points (8 x 8 threads) between the gbuffer and the shading. Port of XeGTAO by Intel, MIT license (full
// text and attribution in common/gtao.slang); maths in common/gtao.slang, specification and tests in src/render/gtao_math.hpp, layout in
// src/shared/gtao.inl, frame graph wiring in src/render/gtao.cpp.
//
//  gtaoPrefilter  view depth of the working resolution (D32 reverse-Z -> near / depth, sky = 65504) as mip 0 of a 5 level R32F chain, mips 1..4 with
//                 XeGTAO's weighted average that keeps the far surface. One thread per 2 x 2 block of mip 0, 16 x 16 per group.
//  gtaoMain       per pixel: `slices` slices, `steps` steps per side, the horizon search of Algorithm 1 of the GTAO paper with the Hilbert / R2
//                 spatial noise (no frame index), the cosine weighted visible arc integral. Writes visibility / 1.5 (R8) and the packed depth edges (R8).
//                 The geometric normal (the shading normal would make the occlusion of normal mapped surfaces noisy) comes from the gbuffer.
//  gtaoDenoise    XeGTAO's 3 x 3 edge aware blur of the visibility, driven by the packed edges (one pass per dispatch; the last one applies the 1.5 scale).
//
// Coordinates. A working texel (x, y) stands for the full resolution pixel (x * scale, y * scale); its view space position comes from that pixel's
// centre ((x * scale + 0.5) / render_size) and the view depth of the mip 0 texel, through the (jittered, like the depth) inverse projection of this
// frame: reverse-Z infinite, Vulkan Y down. XeGTAO's view space has z FORWARD (the renderer's looks down -z): only z is flipped, the algorithm
// is otherwise unchanged (every dot / cross product is consistent under that reflection).
#include "common/bindless.slang"
#include "common/buffer_heap.slang"
#include "common/gbuffer_math.slang"
#include "common/shadow_geometry.slang"
#include "common/gtao.slang"
#include "common/taa_math.slang"
#include "../src/shared/gtao.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<GtaoPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] GtaoPush pc;
#endif

[[vk::binding(0, 0)]] Texture2D<float> depthTex[];  // D32 depth, the R32F depth mip chain, the R8 visibility and edges images
[[vk::binding(0, 0)]] Texture2D<uint> normalTex[];
[[vk::binding(2, 0)]] [[vk::image_format("r32f")]] RWTexture2D<float> mipImg[];
[[vk::binding(2, 0)]] [[vk::image_format("r8")]] RWTexture2D<float> unormImg[];
[[vk::binding(2, 0)]] [[vk::image_format("rg16f")]] RWTexture2D<float2> rg16fImg[];

uint2 gtaoMipSize(uint mip)
{
    return max(uint2(1u, 1u), (pc.size + ((1u << mip) - 1u)) >> mip);
}

groupshared float sScratch[8][8];

float gtaoViewDepthAt(GlobalData g, int2 p)
{
    p = min(p, int2(pc.size) - 1);
    const uint2 fp = min(uint2(p) * pc.scale, g.render_size - 1u);
    const float d = depthTex[pc.depth_slot].Load(int3(int2(fp), 0));
    return d > 0.0 ? min(g.camera.near_plane / d, GTAO_SKY_DEPTH) : GTAO_SKY_DEPTH;
}

void gtaoStoreMip(uint mip, uint2 texel, float value)
{
    if (mip < pc.mip_count && all(texel < gtaoMipSize(mip))) {
        mipImg[pc.mip_slot[mip]][texel] = value;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gtaoPrefilter(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 baseCoord = dtid.xy;
    const int2 p0 = int2(baseCoord * 2u);
    const float d0 = gtaoViewDepthAt(g, p0);
    const float d1 = gtaoViewDepthAt(g, p0 + int2(1, 0));
    const float d2 = gtaoViewDepthAt(g, p0 + int2(0, 1));
    const float d3 = gtaoViewDepthAt(g, p0 + int2(1, 1));
    gtaoStoreMip(0u, uint2(p0), d0);
    gtaoStoreMip(0u, uint2(p0) + uint2(1u, 0u), d1);
    gtaoStoreMip(0u, uint2(p0) + uint2(0u, 1u), d2);
    gtaoStoreMip(0u, uint2(p0) + uint2(1u, 1u), d3);

    const float dm1 = gtaoDepthMipFilter(d0, d1, d2, d3, pc.radius, pc.falloff);
    gtaoStoreMip(1u, baseCoord, dm1);
    sScratch[gtid.x][gtid.y] = dm1;
    GroupMemoryBarrierWithGroupSync();

    if (all((gtid.xy % 2u) == 0u)) {
        const float dm2 = gtaoDepthMipFilter(sScratch[gtid.x + 0u][gtid.y + 0u], sScratch[gtid.x + 1u][gtid.y + 0u], sScratch[gtid.x + 0u][gtid.y + 1u],
                                             sScratch[gtid.x + 1u][gtid.y + 1u], pc.radius, pc.falloff);
        gtaoStoreMip(2u, baseCoord / 2u, dm2);
        sScratch[gtid.x][gtid.y] = dm2;
    }
    GroupMemoryBarrierWithGroupSync();

    if (all((gtid.xy % 4u) == 0u)) {
        const float dm3 = gtaoDepthMipFilter(sScratch[gtid.x + 0u][gtid.y + 0u], sScratch[gtid.x + 2u][gtid.y + 0u], sScratch[gtid.x + 0u][gtid.y + 2u],
                                             sScratch[gtid.x + 2u][gtid.y + 2u], pc.radius, pc.falloff);
        gtaoStoreMip(3u, baseCoord / 4u, dm3);
        sScratch[gtid.x][gtid.y] = dm3;
    }
    GroupMemoryBarrierWithGroupSync();

    if (all((gtid.xy % 8u) == 0u)) {
        const float dm4 = gtaoDepthMipFilter(sScratch[gtid.x + 0u][gtid.y + 0u], sScratch[gtid.x + 4u][gtid.y + 0u], sScratch[gtid.x + 0u][gtid.y + 4u],
                                             sScratch[gtid.x + 4u][gtid.y + 4u], pc.radius, pc.falloff);
        gtaoStoreMip(4u, baseCoord / 8u, dm4);
    }
}

float gtaoDepthMip(int2 q, int mip)
{
    const int2 hi = int2(gtaoMipSize(uint(mip))) - 1;
    return depthTex[pc.src_slot].Load(int3(clamp(q >> mip, int2(0, 0), hi), mip));
}

// Position in XeGTAO's view space (z forward) of the point seen at normalised screen position `screenPos` with view depth `z`.
float3 gtaoXeViewPosition(float2 screenPos, float z, float2 ndcMul, float2 ndcAdd)
{
    return float3((ndcAdd + screenPos * ndcMul) * z, z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gtaoMain(uint3 dtid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 pixCoord = dtid.xy;
    if (any(pixCoord >= pc.size)) {
        return;
    }
    const int2 ip = int2(pixCoord);
    const int mipMax = int(pc.mip_count) - 1;
    const float2 renderSize = float2(g.render_size);
    const float2 pixelSize = float(pc.scale) / renderSize;  // one working texel in normalised screen units
    const float4 tanT = viewRayTanTransform(g);
    const float2 ndcMul = 2.0 * tanT.zw;
    const float2 ndcAdd = tanT.xy - tanT.zw;
    const float2 normalizedScreenPos = (float2(pixCoord) * float(pc.scale) + 0.5) / renderSize;

    float viewspaceZ = gtaoDepthMip(ip, 0);
    const float4 edgesLRTB = gtaoCalculateEdges(viewspaceZ, gtaoDepthMip(ip + int2(-1, 0), 0), gtaoDepthMip(ip + int2(1, 0), 0),
                                                gtaoDepthMip(ip + int2(0, -1), 0), gtaoDepthMip(ip + int2(0, 1), 0));
    unormImg[pc.out_edges_slot][pixCoord] = gtaoPackEdges(edgesLRTB);
    if (viewspaceZ >= GTAO_SKY_DEPTH) {
        unormImg[pc.out_slot][pixCoord] = saturate(1.0 / GTAO_OCCLUSION_TERM_SCALE);  // no geometry: nothing to occlude
        return;
    }

    // The geometric normal, in XeGTAO's view space (z forward).
    const uint2 fp = min(pixCoord * pc.scale, g.render_size - 1u);
    const float3 Nview = mul((float3x3)g.camera.view, unpackOct(normalTex[pc.normal_slot].Load(int3(int2(fp), 0))));
    const float3 viewspaceNormal = normalize(float3(Nview.x, Nview.y, -Nview.z));

    // Move the centre slightly towards the camera to avoid imprecision artifacts of the depth buffer (XeGTAO: 0.99999 for FP32 depths).
    viewspaceZ *= 0.99999;
    const float3 pixCenterPos = gtaoXeViewPosition(normalizedScreenPos, viewspaceZ, ndcMul, ndcAdd);
    const float3 viewVec = normalize(-pixCenterPos);

    const float effectRadius = pc.radius * GTAO_RADIUS_MULTIPLIER;
    const float falloffRange = pc.falloff * effectRadius;
    const float falloffFrom = effectRadius * (1.0 - pc.falloff);
    const float falloffMul = -1.0 / falloffRange;
    const float falloffAdd = falloffFrom / falloffRange + 1.0;

    float visibility = 0.0;
    const float2 localNoise = gtaoR2Noise(pixCoord, g.frame_index);
    const float noiseSlice = localNoise.x;
    const float noiseSample = localNoise.y;
    const float pixelTooCloseThreshold = 1.3;  // an offset under about a pixel is pushed out to the minimum distance
    // Approximate view space size of a working texel at the centre's depth.
    const float2 pixelDirRBViewspaceSizeAtCenterZ = viewspaceZ * (ndcMul * pixelSize);
    const float screenspaceRadius = effectRadius / pixelDirRBViewspaceSizeAtCenterZ.x;
    // Fade out for small screen radii.
    visibility += saturate((10.0 - screenspaceRadius) / 100.0) * 0.5;
    // The minimum distance to start sampling from, so that the centre pixel is never sampled.
    const float minS = pixelTooCloseThreshold / screenspaceRadius;
    const float stepsF = float(pc.steps);
    const float slicesF = float(pc.slices);

    for (uint slice = 0u; slice < pc.slices; ++slice) {
        const float sliceK = (float(slice) + noiseSlice) / slicesF;
        const float phi = sliceK * GTAO_PI;
        const float cosPhi = cos(phi);
        const float sinPhi = sin(phi);
        const float2 omega = float2(cosPhi, -sinPhi) * screenspaceRadius;  // screen space direction, in working texels (screen y points down)

        const float3 directionVec = float3(cosPhi, sinPhi, 0.0);
        const float3 orthoDirectionVec = directionVec - dot(directionVec, viewVec) * viewVec;
        const float3 axisVec = normalize(cross(orthoDirectionVec, viewVec));  // orthogonal to the direction and the view vector
        const float3 projectedNormalVec = viewspaceNormal - axisVec * dot(viewspaceNormal, axisVec);
        const float dirDotNormal = dot(orthoDirectionVec, projectedNormalVec);
        const float signNorm = dirDotNormal > 0.0 ? 1.0 : (dirDotNormal < 0.0 ? -1.0 : 0.0);
        float projectedNormalVecLength = length(projectedNormalVec);
        const float cosNorm = saturate(dot(projectedNormalVec, viewVec) / max(projectedNormalVecLength, 1.0e-5));
        const float n = signNorm * gtaoFastAcos(cosNorm);

        const float lowHorizonCos0 = cos(n + GTAO_PI_HALF);
        const float lowHorizonCos1 = cos(n - GTAO_PI_HALF);
        float horizonCos0 = lowHorizonCos0;
        float horizonCos1 = lowHorizonCos1;

        for (uint step = 0u; step < pc.steps; ++step) {
            const float stepBaseNoise = float(slice + step * pc.steps) * 0.6180339887498948482;
            const float stepNoise = frac(noiseSample + stepBaseNoise);
            float s = (float(step) + stepNoise) / stepsF;
            s = pow(s, GTAO_SAMPLE_DISTRIBUTION_POWER);
            s += minS;  // avoid sampling the centre pixel

            const float2 sampleOffset = s * omega;
            const float sampleOffsetLength = length(sampleOffset);
            const float mipLevel = clamp(log2(sampleOffsetLength) - GTAO_DEPTH_MIP_SAMPLING_OFFSET, 0.0, float(mipMax));
            const int mip = min(int(round(mipLevel)), mipMax);
            // Snap to the texel centre (more correct direction math).
            const int2 snapped = int2(round(sampleOffset));
            const float2 snappedScreen = float2(snapped) * pixelSize;

            const float2 sampleScreenPos0 = normalizedScreenPos + snappedScreen;
            const float SZ0 = gtaoDepthMip(ip + snapped, mip);
            const float3 samplePos0 = gtaoXeViewPosition(sampleScreenPos0, SZ0, ndcMul, ndcAdd);

            const float2 sampleScreenPos1 = normalizedScreenPos - snappedScreen;
            const float SZ1 = gtaoDepthMip(ip - snapped, mip);
            const float3 samplePos1 = gtaoXeViewPosition(sampleScreenPos1, SZ1, ndcMul, ndcAdd);

            const float3 sampleDelta0 = samplePos0 - pixCenterPos;
            const float3 sampleDelta1 = samplePos1 - pixCenterPos;
            const float sampleDist0 = max(length(sampleDelta0), 1.0e-6);
            const float sampleDist1 = max(length(sampleDelta1), 1.0e-6);
            const float3 sampleHorizonVec0 = sampleDelta0 / sampleDist0;
            const float3 sampleHorizonVec1 = sampleDelta1 / sampleDist1;

            const float falloffBase0 = length(float3(sampleDelta0.x, sampleDelta0.y, sampleDelta0.z * (1.0 + pc.thin_occluder)));
            const float falloffBase1 = length(float3(sampleDelta1.x, sampleDelta1.y, sampleDelta1.z * (1.0 + pc.thin_occluder)));
            const float weight0 = saturate(falloffBase0 * falloffMul + falloffAdd);
            const float weight1 = saturate(falloffBase1 * falloffMul + falloffAdd);

            // Sample horizon cos, discarded samples pull towards the low horizon.
            float shc0 = dot(sampleHorizonVec0, viewVec);
            float shc1 = dot(sampleHorizonVec1, viewVec);
            shc0 = lerp(lowHorizonCos0, shc0, weight0);
            shc1 = lerp(lowHorizonCos1, shc1, weight1);

            horizonCos0 = max(horizonCos0, shc0);
            horizonCos1 = max(horizonCos1, shc1);
        }

        // XeGTAO: the slight over-darkening on high slopes is fudged (0.05 is close to disabled in their training set).
        projectedNormalVecLength = lerp(projectedNormalVecLength, 1.0, GTAO_THIN_SLOPE_FUDGE);

        // Line ~27 of the paper, unrolled.
        const float h0 = -gtaoFastAcos(horizonCos1);
        const float h1 = gtaoFastAcos(horizonCos0);
        const float iarc0 = (cosNorm + 2.0 * h0 * sin(n) - cos(2.0 * h0 - n)) / 4.0;
        const float iarc1 = (cosNorm + 2.0 * h1 * sin(n) - cos(2.0 * h1 - n)) / 4.0;
        visibility += projectedNormalVecLength * (iarc0 + iarc1);
    }
    visibility /= slicesF;
    visibility = pow(max(visibility, 0.0), pc.final_power);
    visibility = max(GTAO_MIN_VISIBILITY, visibility);  // no pixel is totally occluded (it is visible, after all)

    unormImg[pc.out_slot][pixCoord] = saturate(visibility / GTAO_OCCLUSION_TERM_SCALE);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gtaoDenoise(uint3 dtid : SV_DispatchThreadID)
{
    const uint2 pixCoord = dtid.xy;
    if (any(pixCoord >= pc.size)) {
        return;
    }
    const int2 ip = int2(pixCoord);
    const int2 hi = int2(pc.size) - 1;
    const float diagWeight = 0.85 * 0.5;

    // The edges of the centre and of its four neighbours (XeGTAO_Denoise).
    const float4 edgesL = gtaoUnpackEdges(depthTex[pc.edges_slot].Load(int3(clamp(ip + int2(-1, 0), int2(0, 0), hi), 0)));
    const float4 edgesR = gtaoUnpackEdges(depthTex[pc.edges_slot].Load(int3(clamp(ip + int2(1, 0), int2(0, 0), hi), 0)));
    const float4 edgesT = gtaoUnpackEdges(depthTex[pc.edges_slot].Load(int3(clamp(ip + int2(0, -1), int2(0, 0), hi), 0)));
    const float4 edgesB = gtaoUnpackEdges(depthTex[pc.edges_slot].Load(int3(clamp(ip + int2(0, 1), int2(0, 0), hi), 0)));
    float4 edgesC = gtaoUnpackEdges(depthTex[pc.edges_slot].Load(int3(ip, 0)));

    edgesC *= float4(edgesL.y, edgesR.x, edgesT.w, edgesB.z);

    // A little AO leaks in from the neighbours when 3 or 4 edges are cut (less spatial aliasing).
    const float leakThreshold = 2.5;
    const float leakStrength = 0.5;
    const float edginess = (saturate(4.0 - leakThreshold - dot(edgesC, float4(1.0, 1.0, 1.0, 1.0))) / (4.0 - leakThreshold)) * leakStrength;
    edgesC = saturate(edgesC + edginess);

    const float weightTL = diagWeight * (edgesC.x * edgesL.z + edgesC.z * edgesT.x);
    const float weightTR = diagWeight * (edgesC.z * edgesT.y + edgesC.y * edgesR.z);
    const float weightBL = diagWeight * (edgesC.w * edgesB.x + edgesC.x * edgesL.w);
    const float weightBR = diagWeight * (edgesC.y * edgesR.w + edgesC.w * edgesB.y);

    float sumWeight = pc.denoise_beta;
    float sum = depthTex[pc.src_slot].Load(int3(ip, 0)) * sumWeight;
    const float aoL = depthTex[pc.src_slot].Load(int3(clamp(ip + int2(-1, 0), int2(0, 0), hi), 0));
    const float aoR = depthTex[pc.src_slot].Load(int3(clamp(ip + int2(1, 0), int2(0, 0), hi), 0));
    const float aoT = depthTex[pc.src_slot].Load(int3(clamp(ip + int2(0, -1), int2(0, 0), hi), 0));
    const float aoB = depthTex[pc.src_slot].Load(int3(clamp(ip + int2(0, 1), int2(0, 0), hi), 0));
    const float aoTL = depthTex[pc.src_slot].Load(int3(clamp(ip + int2(-1, -1), int2(0, 0), hi), 0));
    const float aoTR = depthTex[pc.src_slot].Load(int3(clamp(ip + int2(1, -1), int2(0, 0), hi), 0));
    const float aoBL = depthTex[pc.src_slot].Load(int3(clamp(ip + int2(-1, 1), int2(0, 0), hi), 0));
    const float aoBR = depthTex[pc.src_slot].Load(int3(clamp(ip + int2(1, 1), int2(0, 0), hi), 0));
    sum += aoL * edgesC.x;
    sumWeight += edgesC.x;
    sum += aoR * edgesC.y;
    sumWeight += edgesC.y;
    sum += aoT * edgesC.z;
    sumWeight += edgesC.z;
    sum += aoB * edgesC.w;
    sumWeight += edgesC.w;
    sum += aoTL * weightTL;
    sumWeight += weightTL;
    sum += aoTR * weightTR;
    sumWeight += weightTR;
    sum += aoBL * weightBL;
    sumWeight += weightBL;
    sum += aoBR * weightBR;
    sumWeight += weightBR;

    const float result = sum / sumWeight * (pc.final_apply != 0u ? GTAO_OCCLUSION_TERM_SCALE : 1.0);
    unormImg[pc.out_slot][pixCoord] = saturate(result);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gtaoTemporal(uint3 dtid : SV_DispatchThreadID)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 px = dtid.xy;
    if (any(px >= pc.size)) {
        return;
    }
    const int2 ip = int2(px);
    const int2 hiPx = int2(pc.size) - 1;
    const uint2 fp = min(px * pc.scale, g.render_size - 1u);
    const float d = depthTex[pc.depth_slot].Load(int3(int2(fp), 0));
    if (!(d > 0.0)) {
        rg16fImg[pc.out_slot][px] = float2(1.0, 0.0);
        return;
    }

    const float cur = depthTex[pc.src_slot].Load(int3(ip, 0));
    float lo = cur;
    float hi = cur;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            const float v = depthTex[pc.src_slot].Load(int3(clamp(ip + int2(dx, dy), int2(0, 0), hiPx), 0));
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }

    const float viewZ = g.camera.near_plane / d;
    const float4 tanT = viewRayTanTransform(g);
    const float3 viewPos = viewPositionFromDepth(tanT, pixelCenterToNdc(g, float2(fp) + 0.5), viewZ);
    const float3 worldPos = g.camera.position + mul(viewPos, (float3x3)g.camera.view);

    float ao = cur;
    if ((pc.flags & GTAO_PUSH_HISTORY_VALID) != 0u) {
        const float2 velocity = tex[pc.velocity_slot].Load(int3(int2(fp), 0)).xy;
        if (all(abs(velocity) < TAA_INVALID_VELOCITY * 0.5)) {
            const float2 prevPos = float2(px) + 0.5 - velocity / float(pc.scale);
            if (all(prevPos >= 0.0) && all(prevPos < float2(pc.size))) {
                const float expectedPrevZ = -mul(g.camera_prev.view, float4(worldPos, 1.0)).z;
                const float2 pos = prevPos - 0.5;
                const int2 base = int2(floor(pos));
                const float2 f = pos - float2(base);
                float acc = 0.0;
                float wsum = 0.0;
                [unroll]
                for (int oy = 0; oy <= 1; ++oy) {
                    [unroll]
                    for (int ox = 0; ox <= 1; ++ox) {
                        const int2 q = clamp(base + int2(ox, oy), int2(0, 0), hiPx);
                        const float2 h = tex[pc.history_slot].Load(int3(q, 0)).xy;
                        if (h.y > 0.0 && expectedPrevZ > 0.0 && abs(h.y - expectedPrevZ) <= 0.03 * expectedPrevZ) {
                            const float w = (ox == 1 ? f.x : 1.0 - f.x) * (oy == 1 ? f.y : 1.0 - f.y);
                            acc += h.x * w;
                            wsum += w;
                        }
                    }
                }
                if (wsum > 1.0e-4) {
                    const float histAo = clamp(acc / wsum, lo, hi);
                    const float motion = saturate(length(velocity) / 4.0);
                    const float alpha = lerp(0.15, 0.30, motion);
                    ao = lerp(histAo, cur, alpha);
                }
            }
        }
    }

    rg16fImg[pc.out_slot][px] = float2(saturate(ao), viewZ);
}
