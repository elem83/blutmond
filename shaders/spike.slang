#include "common/ptr.slang"

struct Mesh
{
    float4 bounds;
    uint   vertex_count;
    uint   triangle_count;
};

struct SpikePush
{
    BM_REF(Mesh) mesh;
    uint64_t*    counters; // device pointer to 64-bit atomics
    uint         texture_index;
    uint         sampler_index;
};
[[vk::push_constant]] ConstantBuffer<SpikePush> push;

[[vk::binding(0, 0)]] Texture2D<float4>               tex[16384];
[[vk::binding(1, 0)]] SamplerState                    smp[64];
[[vk::binding(3, 0)]] RaytracingAccelerationStructure tlas;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint64_t>    packed_counter;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4>      results;
[[vk::binding(41, 0)]] StructuredBuffer<Mesh>          spikeMeshes[64];

struct MeshVertex
{
    float4 position : SV_Position;
};

[shader("mesh")]
[numthreads(32, 1, 1)]
[outputtopology("triangle")]
void spike_mesh(
    uint tid : SV_GroupIndex,
    OutputVertices<MeshVertex, 64> verts,
    OutputIndices<uint3, 64> tris)
{
    Mesh m = spikeMeshes[push.mesh.slot][push.mesh.elem];
    SetMeshOutputCounts(min(m.vertex_count, 64u), min(m.triangle_count, 64u));
    for (uint i = tid; i < 64; i += 32)
    {
        float f = float(i);
        verts[i] = MeshVertex(float4(f, f, 0.0, 1.0));
        tris[i] = uint3(i, (i + 1) % 64, (i + 2) % 64);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void spike_atomic(uint3 gid : SV_DispatchThreadID)
{
    uint64_t old;
    InterlockedAdd(packed_counter[0], (uint64_t(1) << 32) | 4, old);
    InterlockedAdd(push.counters[0], uint64_t(1));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void spike_query(uint3 gid : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin    = float3(gid.xy, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin      = 0.001;
    ray.TMax      = 1000.0;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(tlas, 0, 0xFF, ray);
    while (q.Proceed()) {}
    float visible = (q.CommittedStatus() == COMMITTED_NOTHING) ? 1.0 : 0.0;

    float4 c = tex[NonUniformResourceIndex(push.texture_index)].SampleLevel(
        smp[NonUniformResourceIndex(push.sampler_index)], float2(0.5, 0.5), 0.0);
    results[gid.x + gid.y * 8] = c * visible;
}
