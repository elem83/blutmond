#include "common/cull_util.slang"

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<WriteCommandsPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] WriteCommandsPush pc;
#endif

[shader("compute")]
[numthreads(2, 1, 1)]
void writeCommands(uint3 tid : SV_DispatchThreadID)
{
    const uint list = tid.x;
    if (list >= 2) {
        return;
    }
    MeshletInstancesHead* head = pc.head;
    const uint count = min(head->list_count[list], pc.capacity);
    head->list_count[list] = count;
    if (list == 0) {
        head->count = min(head->count, pc.capacity);
    }
    const uint begin = pc.pass == 1 ? 0u : min(head->pass_begin[list], count);
    if (pc.pass == 1) {
        head->pass_begin[list] = count;
    }
    VisbufferDrawCommand c;
    c.x = DRAW_LIST_WIDTH;
    c.y = (count - begin + DRAW_LIST_WIDTH - 1) / DRAW_LIST_WIDTH;
    c.z = 1;
    pc.commands[(pc.pass - 1) * 2 + list] = c;

    uint* raster = pc.raster_commands + ((pc.pass - 1) * 2 + list) * 4u;
    raster[0] = 3u * MAX_MESHLET_TRIANGLES;
    raster[1] = count - begin;
    raster[2] = 0u;
    raster[3] = 0u;
}
