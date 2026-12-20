#include "common/buffer_heap.slang"
#include "common/bindless.slang"

struct BmLdrCopyPush {
    BM_REF(GlobalData) globals;
    uint src_slot;
    uint dst_slot;
};
[[vk::push_constant]] BmLdrCopyPush pc;
[[vk::binding(2, 0)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> copyDst[4096];

[shader("compute")]
[numthreads(8, 8, 1)]
void copyLdr(uint3 tid : SV_DispatchThreadID)
{
    const GlobalData g = bmLoadGlobals(pc.globals);
    const uint2 px = tid.xy;
    if (any(px >= g.render_size)) { return; }
    const float4 color = tex[NonUniformResourceIndex(pc.src_slot)].Load(int3(int2(px), 0));
    copyDst[pc.dst_slot][px] = color;
}
