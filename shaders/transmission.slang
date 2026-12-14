#include "common/globals.slang"
#include "common/bindless.slang"
#include "../src/shared/transmission.inl"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<TransmissionPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] TransmissionPush pc;
#endif

[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outTex[];

[shader("compute")]
[numthreads(8, 8, 1)]
void transmissionCopy(uint3 tid : SV_DispatchThreadID)
{
    const uint2 px = tid.xy;
    if (any(px >= uint2(pc.dst_x, pc.dst_y))) {
        return;
    }
    const int2 src = min(int2(px), int2(pc.src_x, pc.src_y) - 1);
    outTex[pc.dst_slot][px] = tex[pc.src_slot].Load(int3(src, 0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void transmissionDownsample(uint3 tid : SV_DispatchThreadID)
{
    const uint2 px = tid.xy;
    if (any(px >= uint2(pc.dst_x, pc.dst_y))) {
        return;
    }
    const int2 s0 = min(int2(px * 2u), int2(pc.src_x, pc.src_y) - 1);
    const int2 s1 = min(int2(px * 2u + 1u), int2(pc.src_x, pc.src_y) - 1);
    const uint mip = pc.src_mip;
    const float4 a = tex[pc.src_slot].Load(int3(s0.x, s0.y, mip));
    const float4 b = tex[pc.src_slot].Load(int3(s1.x, s0.y, mip));
    const float4 c = tex[pc.src_slot].Load(int3(s0.x, s1.y, mip));
    const float4 d = tex[pc.src_slot].Load(int3(s1.x, s1.y, mip));
    outTex[pc.dst_slot][px] = (a + b + c + d) * 0.25;
}
