#include "common/buffer_heap.slang"
#include "common/bindless.slang"
#include "../src/shared/imgui_vertex.inl"

[[vk::push_constant]] ImGuiPush pc;

struct ImguiOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : TEXCOORD1;
};

[shader("vertex")]
ImguiOut vsMain(uint vertexId : SV_VertexID)
{
    const ImGuiVertex v = bmLoadImguiVertex(pc.verts, vertexId);
    ImguiOut outv;
    outv.position = float4(v.pos * pc.scale + pc.translate, 0.0, 1.0);
    outv.uv = v.uv;
    const uint c = v.color;
    outv.color = float4(float(c & 0xFFu), float((c >> 8) & 0xFFu), float((c >> 16) & 0xFFu),
                        float((c >> 24) & 0xFFu)) / 255.0;
    return outv;
}

[shader("fragment")]
float4 fsMain(ImguiOut input) : SV_Target
{
    const float4 sampled = tex[NonUniformResourceIndex(pc.tex_slot)].Sample(
        smp[NonUniformResourceIndex(pc.sampler_slot)], input.uv);
    return sampled * input.color;
}
