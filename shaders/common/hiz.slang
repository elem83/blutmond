#include "globals.slang"
#include "../../src/shared/cull.inl"

[[vk::binding(0, 0)]] Texture2D<float> floatTex[16384];

struct NdcBox {
    float3 mn;   // xy NDC, z reverse-Z depth
    float3 mx;
    bool valid;  // false when a corner has w <= 0
};

NdcBox ndcBoxBegin()
{
    NdcBox b;
    b.mn = float3(3.4e38);
    b.mx = float3(-3.4e38);
    b.valid = true;
    return b;
}

void ndcBoxAdd(inout NdcBox b, float4 clip)
{
    if (clip.w <= 0.0) {
        b.valid = false;
        return;
    }
    const float3 ndc = clip.xyz / clip.w;
    b.mn = min(b.mn, ndc);
    b.mx = max(b.mx, ndc);
}

// Object-space box under `xf`, projected with `viewProj`.
NdcBox ndcBoxOfAabb(Transform3x4 xf, Aabb box, float4x4 viewProj)
{
    NdcBox b = ndcBoxBegin();
    [ForceUnroll]
    for (uint i = 0; i < 8; ++i) {
        const float3 corner = float3((i & 1u) != 0u ? box.max.x : box.min.x,
                                     (i & 2u) != 0u ? box.max.y : box.min.y,
                                     (i & 4u) != 0u ? box.max.z : box.min.z);
        ndcBoxAdd(b, mul(viewProj, float4(transformPoint(xf, corner), 1.0)));
    }
    return b;
}

NdcBox ndcBoxUnion(NdcBox a, NdcBox b)
{
    NdcBox u;
    u.mn = min(a.mn, b.mn);
    u.mx = max(a.mx, b.mx);
    u.valid = a.valid && b.valid;
    return u;
}

// Bounding sphere (view space centre) -> the view-space cube around it, projected with `proj`.
NdcBox ndcBoxOfViewSphere(float3 viewCenter, float radius, float4x4 proj)
{
    NdcBox b = ndcBoxBegin();
    [ForceUnroll]
    for (uint i = 0; i < 8; ++i) {
        const float3 corner = viewCenter + radius * float3((i & 1u) != 0u ? 1.0 : -1.0,
                                                           (i & 2u) != 0u ? 1.0 : -1.0,
                                                           (i & 4u) != 0u ? 1.0 : -1.0);
        ndcBoxAdd(b, mul(proj, float4(corner, 1.0)));
    }
    return b;
}

uint hizMipForExtent(float2 sizeInTexels)
{
    const float e = max(sizeInTexels.x, sizeInTexels.y);
    if (!(e > 4.0)) {
        return 0u;
    }
    uint mip = uint(ceil(log2(e * 0.25)));
    if (e * exp2(-float(mip)) > 4.0) {
        mip += 1u;
    }
    return mip;
}

bool hizOccluded(NdcBox b, HizInfo hiz)
{
    if (!b.valid || hiz.mip_count == 0u) {
        return false;
    }
    float2 uvMin = b.mn.xy * 0.5 + 0.5;
    float2 uvMax = b.mx.xy * 0.5 + 0.5;
    if (uvMax.x < 0.0 || uvMax.y < 0.0 || uvMin.x > 1.0 || uvMin.y > 1.0) {
        return false;
    }
    uvMin = saturate(uvMin);
    uvMax = saturate(uvMax);
    const float2 size = float2(hiz.size);
    const float2 texLo = uvMin * size;
    const float2 texHi = uvMax * size;
    const uint mip = min(hizMipForExtent(texHi - texLo), hiz.mip_count - 1u);
    const float scale = 1.0 / float(1u << mip);
    const int2 dim = max(int2(1, 1), int2(hiz.size >> mip));
    const int2 lo = clamp(int2(floor(texLo * scale)), int2(0, 0), dim - 1);
    const int2 hi = clamp(int2(floor(texHi * scale)), int2(0, 0), dim - 1);
    float d = 3.4e38;
    for (int y = lo.y; y <= hi.y; ++y) {
        for (int x = lo.x; x <= hi.x; ++x) {
            d = min(d, floatTex[hiz.slot].Load(int3(x, y, int(mip))));
        }
    }
    return b.mx.z < d * (1.0 - HIZ_DEPTH_BIAS);
}
