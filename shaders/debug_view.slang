#include "common/buffer_heap.slang"
#include "common/visbuffer_decode.slang"
#include "common/color.slang"
#include "common/hiz.slang"

[[vk::binding(0, 0)]] Texture2D<uint> utex[];

#ifdef BLUTMOND_METAL
[[vk::binding(0, 1)]] StructuredBuffer<DebugViewPush> pc_buf;
#define pc pc_buf[0]
#else
[[vk::push_constant]] DebugViewPush pc;
#endif

struct VsOut {
    float4 position : SV_Position;
};

[shader("vertex")]
VsOut vsMain(uint vertexId : SV_VertexID)
{
    // One triangle covering the screen: (0,0) (2,0) (0,2) in uv space.
    const float2 uv = float2(float((vertexId << 1) & 2u), float(vertexId & 2u));
    VsOut o;
    o.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

float3 hashColor(uint value)
{
    uint h = value * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    const float3 c = float3(float(h & 255u), float((h >> 8u) & 255u), float((h >> 16u) & 255u)) / 255.0;
    return 0.25 + 0.75 * c;
}

[shader("fragment")]
float4 fsMain(float4 fragCoord : SV_Position) : SV_Target0
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const int2 px = int2(fragCoord.xy);
    const uint id = utex[pc.visbuffer_slot].Load(int3(px, 0));

    if (pc.view == DEBUG_VIEW_HIZ_MIP) {
        if (g.hiz.mip_count == 0u) {
            return float4(0.35, 0.0, 0.0, 1.0);
        }
        const uint mip = min(pc.hiz_mip, g.hiz.mip_count - 1u);
        const uint2 dim = max(uint2(1, 1), g.hiz.size >> mip);
        const float2 uv = fragCoord.xy / float2(g.render_size);
        const uint2 texel = min(uint2(uv * float2(dim)), dim - 1u);
        const float d = floatTex[g.hiz.slot].Load(int3(int(texel.x), int(texel.y), int(mip)));
        if (d <= 0.0) {
            return float4(0.0, 0.0, 0.0, 1.0);
        }
        const float viewDistance = g.camera.near_plane / d;
        const float shade = 1.0 / (1.0 + viewDistance * 0.1);
        const float2 cellPx = float2(g.render_size) / float2(dim);
        const float2 inCell = frac(uv * float2(dim)) * cellPx;
        const float edge = (inCell.x < 1.0 || inCell.y < 1.0) && cellPx.x >= 4.0 ? 0.75 : 1.0;
        return float4(float3(shade * edge), 1.0);
    }
    if (pc.view == DEBUG_VIEW_FINAL) {
        return float4(1.0, 0.0, 1.0, 1.0);  // not a debug view (see the header comment)
    }
    if (pc.view == DEBUG_VIEW_OVERDRAW || pc.view >= DEBUG_VIEW_COUNT) {
        // Reserved views: diagonal stripes
        const bool on = (((px.x + px.y) / 16) & 1) == 0;
        return on ? float4(0.35, 0.0, 0.35, 1.0) : float4(0.08, 0.0, 0.08, 1.0);
    }
    if (pc.view == DEBUG_VIEW_DEPTH) {
        const float d = floatTex[pc.depth_slot].Load(int3(px, 0));
        if (d <= 0.0) {
            return float4(0.0, 0.0, 0.0, 1.0);
        }
        const float viewDistance = g.camera.near_plane / d;  // reverse-Z infinite: depth = near / -z
        return float4(float3(1.0 / (1.0 + viewDistance * 0.1)), 1.0);
    }
    if (id == INVALID_TRIANGLE_ID) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    if (pc.view == DEBUG_VIEW_TRIANGLE_ID) {
        return float4(hashColor(id), 1.0);
    }
    if (pc.view == DEBUG_VIEW_MESHLET) {
        return float4(hashColor(id >> TRIANGLE_ID_BITS), 1.0);
    }

    if (pc.view >= DEBUG_VIEW_SHADING_NORMAL) {
        const TriangleGeometry geo = visgeo_triangle_data(id, g, pc.head, fragCoord.xy);
        const SurfaceSample s = evalSurface(g, geo);
        if (pc.view == DEBUG_VIEW_SHADING_NORMAL) {
            return float4(s.normal * 0.5 + 0.5, 1.0);
        }
        if (pc.view == DEBUG_VIEW_ALBEDO) {
            return float4(srgbEncode(s.albedo), 1.0);
        }
        return float4(s.roughness, s.metalness, 0.0, 1.0);
    }

    const VisTriangle tri = loadVisTriangle(g, pc.head, id);
    const float2 ndc = (fragCoord.xy / float2(g.render_size)) * 2.0 - 1.0;
    const float3 b = clipBarycentrics(tri.clip[0], tri.clip[1], tri.clip[2], ndc);
    const float3 n = normalize(tri.normal[0] * b.x + tri.normal[1] * b.y + tri.normal[2] * b.z);
    return float4(n * 0.5 + 0.5, 1.0);  // DEBUG_VIEW_WORLD_NORMAL (the only view left)
}
