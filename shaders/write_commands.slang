#include "common/cull_util.slang"
#include "common/buffer_heap.slang"

[[vk::push_constant]] WriteCommandsPush pc;

[shader("compute")]
[numthreads(2, 1, 1)]
void writeCommands(uint3 tid : SV_DispatchThreadID)
{
    const uint list = tid.x;
    if (list >= 2) {
        return;
    }
    BMRef head = pc.head;
    const MeshletInstancesHead headValue = bmLoadMeshletHead(head);
    const uint count = min(headValue.list_count[list], pc.capacity);
    bmMeshletHeadSetListCount(head, list, count);
    if (list == 0) {
        bmMeshletHeadSetCount(head, min(headValue.count, pc.capacity));
    }
    const uint begin = pc.pass == 1 ? 0u : min(headValue.pass_begin[list], count);
    if (pc.pass == 1) {
        bmMeshletHeadSetPassBegin(head, list, count);
    }
    VisbufferDrawCommand c;
    c.x = DRAW_LIST_WIDTH;
    c.y = (count - begin + DRAW_LIST_WIDTH - 1) / DRAW_LIST_WIDTH;
    c.z = 1;
    bmStoreDrawCommand(pc.commands, (pc.pass - 1) * 2 + list, c);

    const uint rasterBase = ((pc.pass - 1) * 2 + list) * 4u;
    bmStoreUint(pc.raster_commands, rasterBase + 0u, 3u * MAX_MESHLET_TRIANGLES);
    bmStoreUint(pc.raster_commands, rasterBase + 1u, count - begin);
    bmStoreUint(pc.raster_commands, rasterBase + 2u, 0u);
    bmStoreUint(pc.raster_commands, rasterBase + 3u, 0u);
}
