#include "../src/shared/hiz.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<GenHizPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] GenHizPush pc;
#endif

[[vk::binding(0, 0)]] Texture2D<float> depthTex[];
[[vk::binding(2, 0)]] [[vk::image_format("r32f")]] RWTexture2D<float> hizImg[];

groupshared float sTile[16][16];
groupshared uint sIsLast;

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

// Mip 0 texel -> min depth over the pixels its footprint overlaps; +inf outside the pyramid.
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

void reduceTile(uint2 lid, uint2 tileOrigin, uint baseMip, float v[16], bool writeBase, bool publish)
{
    if (writeBase) {
        [ForceUnroll]
        for (uint j = 0; j < 4; ++j) {
            [ForceUnroll]
            for (uint i = 0; i < 4; ++i) {
                storeTexel(baseMip, tileOrigin + lid * 4u + uint2(i, j), v[j * 4 + i]);
            }
        }
    }
    // level + 1: 2 x 2 blocks of the 4 x 4 block
    float m1[4];
    [ForceUnroll]
    for (uint j2 = 0; j2 < 2; ++j2) {
        [ForceUnroll]
        for (uint i2 = 0; i2 < 2; ++i2) {
            const uint b = (2 * j2) * 4 + 2 * i2;
            m1[j2 * 2 + i2] = min(min(v[b], v[b + 1]), min(v[b + 4], v[b + 5]));
            storeTexel(baseMip + 1, (tileOrigin >> 1u) + lid * 2u + uint2(i2, j2), m1[j2 * 2 + i2]);
        }
    }
    // level + 2: the whole 4 x 4 block
    const float m2 = min(min(m1[0], m1[1]), min(m1[2], m1[3]));
    storeTexel(baseMip + 2, (tileOrigin >> 2u) + lid, m2);
    sTile[lid.y][lid.x] = m2;
    GroupMemoryBarrierWithGroupSync();

    for (uint k = 3; k <= 6; ++k) {
        const uint extent = 16u >> (k - 2);
        const bool active = lid.x < extent && lid.y < extent;
        float r = kInf;
        if (active) {
            r = min(min(sTile[2 * lid.y][2 * lid.x], sTile[2 * lid.y][2 * lid.x + 1]),
                    min(sTile[2 * lid.y + 1][2 * lid.x], sTile[2 * lid.y + 1][2 * lid.x + 1]));
        }
        GroupMemoryBarrierWithGroupSync();
        if (active) {
            sTile[lid.y][lid.x] = r;
            storeTexel(baseMip + k, (tileOrigin >> k) + lid, r);
            if (publish && k == 6) {
                const uint2 t = (tileOrigin >> k) + lid;
                uint ignored;
                InterlockedExchange(pc.counter[1u + t.y * HIZ_TILE + t.x], asuint(r), ignored);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void genHiz(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID, uint localIndex : SV_GroupIndex)
{
    const uint2 lid = localId.xy;

    const uint2 tileOrigin = groupId.xy * HIZ_TILE;
    float v[16];
    [ForceUnroll]
    for (uint j = 0; j < 4; ++j) {
        [ForceUnroll]
        for (uint i = 0; i < 4; ++i) {
            v[j * 4 + i] = loadMip0(tileOrigin + lid * 4u + uint2(i, j));
        }
    }
    reduceTile(lid, tileOrigin, 0, v, true, true);

    if (pc.mip_count <= HIZ_TILE_MIPS) {
        return;
    }

    DeviceMemoryBarrier();  // release: this workgroup's published mip 6 texel is visible before the ticket
    GroupMemoryBarrierWithGroupSync();
    if (localIndex == 0) {
        uint ticket;
        InterlockedAdd(pc.counter[0], 1u, ticket);
        sIsLast = ticket + 1u == pc.group_count ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (sIsLast == 0u) {
        return;
    }
    DeviceMemoryBarrier();  // acquire: every other workgroup's published mip 6 is visible to the atomic loads below

    const uint2 dim6 = mipDim(HIZ_TILE_MIPS - 1u);
    [ForceUnroll]
    for (uint j = 0; j < 4; ++j) {
        [ForceUnroll]
        for (uint i = 0; i < 4; ++i) {
            const uint2 texel = lid * 4u + uint2(i, j);
            float value = kInf;
            if (all(texel < dim6)) {
                uint bits;
                InterlockedOr(pc.counter[1u + texel.y * HIZ_TILE + texel.x], 0u, bits);  // atomic load
                value = asfloat(bits);
            }
            v[j * 4 + i] = value;
        }
    }
    reduceTile(lid, uint2(0, 0), HIZ_TILE_MIPS - 1u, v, false, false);
}
