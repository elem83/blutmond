#include "common/brdf.slang"
#include "../src/shared/shading.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<BrdfTestPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] BrdfTestPush pc;
#endif

static const uint kPhi = 256;
static const uint kTheta = 128;

[shader("compute")]
[numthreads(8, 8, 1)]
void brdfSanity(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.grid || tid.y >= pc.grid) {
        return;
    }
    const float roughness = float(tid.x) / float(pc.grid - 1u);
    const float noV = float(tid.y) / float(pc.grid - 1u);
    const float3 N = float3(0.0, 0.0, 1.0);
    const float3 V = float3(sqrt(max(0.0, 1.0 - noV * noV)), 0.0, noV);

    float minValue = 3.4e38;
    float finite = 1.0;
    float3 whiteMetal = float3(0.0, 0.0, 0.0);
    float3 whiteDielectric = float3(0.0, 0.0, 0.0);
    const float dTheta = 0.5 * PI / float(kTheta);
    const float dPhi = 2.0 * PI / float(kPhi);
    for (uint i = 0; i < kTheta; ++i) {
        const float theta = (float(i) + 0.5) * dTheta;
        const float cosT = cos(theta);
        const float sinT = sin(theta);
        for (uint j = 0; j < kPhi; ++j) {
            const float phi = (float(j) + 0.5) * dPhi;
            const float3 L = float3(sinT * cos(phi), sinT * sin(phi), cosT);
            const float3 m = brdfTimesCosine(N, V, L, float3(1.0, 1.0, 1.0), roughness, 1.0);
            const float3 d = brdfTimesCosine(N, V, L, float3(1.0, 1.0, 1.0), roughness, 0.0);
            minValue = min(minValue, min(m.x, min(m.y, min(m.z, min(d.x, min(d.y, d.z))))));
            if (any(isnan(m)) || any(isinf(m)) || any(isnan(d)) || any(isinf(d))) {
                finite = 0.0;
            }
            const float dOmega = sinT * dTheta * dPhi;
            whiteMetal += m * dOmega;
            whiteDielectric += d * dOmega;
        }
    }
    const float3 horizon = brdfTimesCosine(N, V, float3(1.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), roughness, 0.5);
    const float3 normalLight = brdfTimesCosine(N, V, N, float3(0.8, 0.6, 0.4), roughness, 0.0);

    const uint cell = tid.y * pc.grid + tid.x;
    float* o = pc.out + cell * 8u;
    o[0] = minValue;
    o[1] = finite * (isnan(normalLight.x) || isinf(normalLight.x) ? 0.0 : 1.0);
    o[2] = whiteMetal.x;
    o[3] = whiteDielectric.x;
    o[4] = max(horizon.x, max(horizon.y, horizon.z));
    o[5] = max(normalLight.x, max(normalLight.y, normalLight.z));
    o[6] = 0.0;
    o[7] = 0.0;
}
