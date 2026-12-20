#include "common/volumetrics.slang"
#include "../src/shared/volumetrics.inl"

[[vk::push_constant]] VolumetricIntegratePush pc;

[[vk::binding(0, 0)]] Texture3D<float4> volTex3d[16384];
[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture3D<float4> volImg3d[4096];

[shader("compute")]
[numthreads(8, 8, 1)]
void volumetricIntegrate(uint3 tid : SV_DispatchThreadID)
{
    const VolumetricData vd = bmLoadVolumetricData(pc.data);
    if (tid.x >= vd.grid_size.x || tid.y >= vd.grid_size.y) {
        return;
    }

    const float invZ = 1.0 / float(vd.grid_size.z);
    float3 accumScatter = float3(0.0);
    float accumTransmittance = 1.0;

    for (uint z = 0u; z < vd.grid_size.z; ++z) {
        const float z0 = volSliceToDepth(float(z) * invZ, vd.near_z, vd.far_z);
        const float z1 = volSliceToDepth(float(z + 1u) * invZ, vd.near_z, vd.far_z);
        const float stepLen = max(z1 - z0, 1.0e-5);

        const float4 sampleVal = volTex3d[NonUniformResourceIndex(pc.scatter_read_slot)].Load(int4(int(tid.x), int(tid.y), int(z), 0));
        const float3 inScatter = max(sampleVal.rgb, float3(0.0));
        const float sigmaT = max(sampleVal.a, 0.0);

        const float transmittance = exp(-sigmaT * stepLen);
        float3 sliceScatter;
        if (sigmaT > 1.0e-5) {
            sliceScatter = (inScatter - inScatter * transmittance) / sigmaT;
        } else {
            sliceScatter = inScatter * stepLen;
        }

        accumScatter += accumTransmittance * sliceScatter;
        accumTransmittance *= transmittance;

        volImg3d[NonUniformResourceIndex(pc.integrated_write_slot)][uint3(tid.x, tid.y, z)] =
            float4(accumScatter, accumTransmittance);
    }
}
