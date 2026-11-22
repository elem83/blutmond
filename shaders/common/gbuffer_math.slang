#pragma once
float octSignNotZero(float v)
{
    return v >= 0.0 ? 1.0 : -1.0;
}

float2 octEncode(float3 n)
{
    const float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (!(l1 > 0.0)) {
        return float2(0.0, 0.0);
    }
    n /= l1;
    float2 e = n.xy;
    if (n.z < 0.0) {
        e = float2((1.0 - abs(e.y)) * octSignNotZero(e.x), (1.0 - abs(e.x)) * octSignNotZero(e.y));
    }
    return e;
}

float3 octDecode(float2 e)
{
    float3 n = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        n = float3((1.0 - abs(n.y)) * octSignNotZero(n.x), (1.0 - abs(n.x)) * octSignNotZero(n.y), n.z);
    }
    return normalize(n);
}

uint packOct(float3 n)
{
    const float2 e = saturate(octEncode(n) * 0.5 + 0.5);
    const uint x = uint(floor(e.x * 65535.0 + 0.5));
    const uint y = uint(floor(e.y * 65535.0 + 0.5));
    return x | (y << 16u);
}

float3 unpackOct(uint packed)
{
    const float2 u = float2(float(packed & 0xFFFFu), float(packed >> 16u));
    return octDecode(u / 65535.0 * 2.0 - 1.0);
}
