#include "common/bindless.slang"

struct FsrCopyDepthPush {
    uint src_slot;
    uint dst_slot;
    uint width;
    uint height;
};

[[vk::push_constant]] FsrCopyDepthPush pc;

[[vk::binding(0, 0)]] Texture2D<float> depthSrc[16384];
[[vk::binding(2, 0)]] [[vk::image_format("r32f")]] RWTexture2D<float> depthDst[4096];

[shader("compute")]
[numthreads(8, 8, 1)]
void fsrCopyDepth(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    depthDst[NonUniformResourceIndex(pc.dst_slot)][tid.xy] =
        depthSrc[NonUniformResourceIndex(pc.src_slot)].Load(int3(int2(tid.xy), 0));
}
