#include "common/buffer_heap.slang"
#include "../src/shared/hiz.inl"

[[vk::push_constant]] GenHizPush pc;

[[vk::binding(0, 0)]] Texture2D<float> depthTex[16384];
[[vk::binding(2, 0)]] [[vk::image_format("r32f")]] RWTexture2D<float> hizImg[4096];

groupshared float sTile[16][16];

static const float kInf = 3.4e38;

uint2 mipDim(uint mip)
{
    return max(uint2(1, 1), pc.hiz_size >> mip);
}

void storeTexel(uint mip, uint2 texel, float value)
{
    if (mip < pc.mip_count && all(texel < mipDim(mip))) {
        hizImg[pc.mip_slot[mip]][texel] = value;
    }
}

float loadMip0(uint2 texel)
{
    if (any(texel >= pc.hiz_size)) {
        return kInf;
    }
    const uint2 lo = (texel * pc.src_size) / pc.hiz_size;
    const uint2 hi = min(((texel + 1u) * pc.src_size + pc.hiz_size - 1u) / pc.hiz_size, pc.src_size);
    float d = kInf;
    for (uint y = lo.y; y < hi.y; ++y) {
        for (uint x = lo.x; x < hi.x; ++x) {
            d = min(d, depthTex[pc.depth_slot].Load(int3(int(x), int(y), 0)));
        }
    }
    return d;
}

void reduceShared(uint2 lid, uint2 groupOrigin, uint baseMip)
{
    [ForceUnroll]
    for (uint k = 1; k <= 4; ++k) {
        const uint extent = 16u >> k;
        const bool active = lid.x < extent && lid.y < extent;
        float r = kInf;
        if (active) {
            r = min(min(sTile[2 * lid.y][2 * lid.x], sTile[2 * lid.y][2 * lid.x + 1]),
                    min(sTile[2 * lid.y + 1][2 * lid.x], sTile[2 * lid.y + 1][2 * lid.x + 1]));
        }
        GroupMemoryBarrierWithGroupSync();
        if (active) {
            sTile[lid.y][lid.x] = r;
            storeTexel(baseMip + k, (groupOrigin >> k) + lid, r);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void genHiz(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    const uint2 lid = localId.xy;
    const uint2 groupOrigin = groupId.xy * 16u;
    const uint2 texel = groupOrigin + lid;
    const float v = loadMip0(texel);
    storeTexel(0, texel, v);
    sTile[lid.y][lid.x] = v;
    GroupMemoryBarrierWithGroupSync();
    reduceShared(lid, groupOrigin, 0);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void genHizTail(uint3 localId : SV_GroupThreadID)
{
    const uint2 lid = localId.xy;
    const uint2 dim4 = mipDim(4u);
    const uint2 dim5 = mipDim(5u);

    for (uint y5 = lid.y; y5 < dim5.y; y5 += 16u) {
        for (uint x5 = lid.x; x5 < dim5.x; x5 += 16u) {
            float d = kInf;
            [ForceUnroll]
            for (uint dy = 0; dy < 2u; ++dy) {
                [ForceUnroll]
                for (uint dx = 0; dx < 2u; ++dx) {
                    const uint2 s = uint2(x5 * 2u + dx, y5 * 2u + dy);
                    if (all(s < dim4)) {
                        d = min(d, hizImg[pc.mip_slot[4u]][s]);
                    }
                }
            }
            storeTexel(5u, uint2(x5, y5), d);
        }
    }
    DeviceMemoryBarrierWithGroupSync();

    uint prevMip = 5u;
    uint2 prevDim = dim5;
    for (uint mip = 6u; mip < pc.mip_count; ++mip) {
        const uint2 curDim = mipDim(mip);
        for (uint y = lid.y; y < curDim.y; y += 16u) {
            for (uint x = lid.x; x < curDim.x; x += 16u) {
                float d = kInf;
                [ForceUnroll]
                for (uint dy = 0; dy < 2u; ++dy) {
                    [ForceUnroll]
                    for (uint dx = 0; dx < 2u; ++dx) {
                        const uint2 s = uint2(x * 2u + dx, y * 2u + dy);
                        if (all(s < prevDim)) {
                            d = min(d, hizImg[pc.mip_slot[prevMip]][s]);
                        }
                    }
                }
                storeTexel(mip, uint2(x, y), d);
            }
        }
        DeviceMemoryBarrierWithGroupSync();
        prevMip = mip;
        prevDim = curDim;
    }
}
