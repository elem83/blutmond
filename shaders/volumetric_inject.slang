#include "common/bindless.slang"
#include "common/volumetrics.slang"
#include "common/raytracing.slang"
#include "common/csm_shade.slang"
#include "common/lights.slang"
#include "common/sky_analytic.slang"
#include "../src/shared/volumetrics.inl"

[[vk::push_constant]] VolumetricInjectPush pc;

[[vk::binding(0, 0)]] Texture3D<float4> volTex3d[16384];
[[vk::binding(2, 0)]] [[vk::image_format("rgba16f")]] RWTexture3D<float4> volImg3d[4096];

float volCsmVisibility(BMRef c, GlobalData g, float3 P)
{
    if (bmIsNull(c)) {
        return 1.0;
    }
    const CsmData cd = bmLoadCsmData(c);
    const float viewZ = -mul(g.camera.view, float4(P, 1.0)).z;
    uint cascade = cd.cascade_count;
    [loop]
    for (uint i = 0u; i < cd.cascade_count; ++i) {
        if (viewZ <= cd.splits[i]) {
            cascade = i;
            break;
        }
    }
    if (cascade >= cd.cascade_count) {
        return 1.0;
    }
    const float4 lp = mul(cd.cascades[cascade].view_proj, float4(P, 1.0));
    if (!(lp.w > 0.0)) {
        return 1.0;
    }
    const float3 ndc = lp.xyz / lp.w;
    const float2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    return csmCompare(c, cascade, uv, ndc.z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void volumetricInject(uint3 tid : SV_DispatchThreadID)
{
    const VolumetricData vd = bmLoadVolumetricData(pc.data);
    if (any(tid >= vd.grid_size)) {
        return;
    }
    const GlobalData g = bmLoadGlobals(pc.globals);
    const float3 invGrid = 1.0 / float3(vd.grid_size);

    const float2 uvUnjittered = (float2(tid.xy) + 0.5) * invGrid.xy;
    const float wUnjittered = (float(tid.z) + 0.5) * invGrid.z;
    const float zUnjittered = volSliceToDepth(wUnjittered, vd.near_z, vd.far_z);
    const float3 worldUnjittered = volReconstructWorld(g, uvUnjittered, zUnjittered);

    const float2 uvJittered = saturate((float2(tid.xy) + 0.5 + vd.jitter) * invGrid.xy);
    const float wJittered = saturate((float(tid.z) + vd.z_jitter) * invGrid.z);
    const float zJittered = volSliceToDepth(wJittered, vd.near_z, vd.far_z);
    const float3 worldPos = volReconstructWorld(g, uvJittered, zJittered);

    const VolMediumSample medium = volSampleMedium(g, vd, worldPos);
    const float sigmaT = medium.density;

    float3 inScatter = medium.emission;
    if (sigmaT > VOL_MIN_EPS) {
        const float3 viewDir = normalize(worldPos - g.camera.position);
        float3 lighting = float3(0.0);

        const float3 sunDir = normalize(g.sun_direction);
        float sunVis = 1.0;
        if (g.enable_shadows != 0u) {
            if (vd.use_rt_shadows != 0u) {
                sunVis = rayShadow(g, worldPos, sunDir, SHADOW_RAY_MAX_T, float3(0.0, 0.0, 0.0)) ? 0.0 : 1.0;
            } else if (!bmIsNull(vd.csm)) {
                sunVis = volCsmVisibility(vd.csm, g, worldPos);
            }
        }
        if (sunVis > 0.0 && vd.sun_scale > 0.0) {
            const float phaseSun = volPhaseHG(dot(viewDir, sunDir), medium.anisotropy);
            lighting += g.sun_color * (sunVis * phaseSun * vd.sun_scale);
        }

        if (vd.ambient_scale > 0.0) {
            const float3 amb = ambientRadiance(float3(0.0, 1.0, 0.0), g.ambient * vd.ambient_scale, g);
            lighting += amb * (1.0 / (4.0 * VOL_PI));
        }

        if (!bmIsNull(g.lights) && g.light_count > 0u) {
            const uint count = min(g.light_count, MAX_LIGHTS);
            const float3 viewPos = mul(g.camera.view, float4(worldPos, 1.0)).xyz;
            const uint3 cell = lightsCellIndexForPoint(viewPos, lightCullParams(g));
            uint4 mask;
            [unroll]
            for (uint w = 0u; w < 4u; ++w) {
                mask[w] = bmLoadUint(g.lights_mask, lightsMaskWordIndex(cell, w));
            }
            [unroll]
            for (uint w = 0u; w < 4u; ++w) {
                uint word = mask[w];
                while (word != 0u) {
                    const uint i = w * 32u + firstbitlow(word);
                    word &= word - 1u;
                    if (i >= count) {
                        continue;
                    }
                    const GpuLight l = bmLoadLight(g.lights, i);
                    const float3 delta = l.position - worldPos;
                    const float dist2 = dot(delta, delta);
                    if ((l.flags & LIGHT_FLAG_WINDOWED) != 0u && dist2 > l.radius * l.radius) {
                        continue;
                    }
                    const float dist = sqrt(max(dist2, 1.0e-8));
                    const float3 L = delta / dist;
                    const float cone = lightSpotFactor(l, L);
                    if (cone <= 0.0) {
                        continue;
                    }
                    float vis = 1.0;
                    if (vd.punctual_shadow_rays != 0u && vd.use_rt_shadows != 0u && (l.flags & LIGHT_FLAG_NO_SHADOW) == 0u) {
                        vis = rayShadow(g, worldPos, L, dist, float3(0.0, 0.0, 0.0)) ? 0.0 : 1.0;
                    }
                    if (vis > 0.0) {
                        const float phaseL = volPhaseHG(dot(viewDir, L), medium.anisotropy);
                        lighting += l.color * (l.intensity * lightFalloff(dist2, l) * cone * vis * phaseL);
                    }
                }
            }
        }

        inScatter += lighting * medium.albedo * sigmaT;
    }

    float4 result = float4(inScatter, sigmaT);
    result = select(isnan(result) || isinf(result), float4(0.0), result);
    result = max(result, float4(0.0));

    if (vd.history_valid != 0u && vd.temporal_blend < 1.0) {
        const float3 prevUvw = volWorldToPrevUvw(g, worldUnjittered, vd.near_z, vd.far_z);
        if (all(prevUvw >= float3(0.0)) && all(prevUvw <= float3(1.0))) {
            const float4 hist = volTex3d[NonUniformResourceIndex(pc.scatter_hist_slot)].SampleLevel(
                smp[NonUniformResourceIndex(pc.sampler_slot)], prevUvw, 0.0);
            result = lerp(hist, result, clamp(vd.temporal_blend, 0.01, 1.0));
        }
    }

    volImg3d[NonUniformResourceIndex(pc.scatter_write_slot)][tid] = result;
}
