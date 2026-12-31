#include "common/bindless.slang"
#include "common/volumetrics.slang"
#include "common/raytracing.slang"
#include "common/csm_shade.slang"
#include "common/lights.slang"
#include "common/sky_analytic.slang"
#include "common/brixelizer.slang"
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

groupshared float sMaxSlice[VOLUMETRIC_GROUP_Y][VOLUMETRIC_GROUP_X];

float volTileMaxViewZ(GlobalData g, VolumetricData vd, uint2 tileXY, bool useHiz)
{
    if (useHiz && g.hiz.mip_count > 0u && all(g.hiz.size > 0u)) {
        const float2 tileSizePx = float2(g.render_size) / float2(vd.grid_size.xy);
        const float maxTilePx = max(tileSizePx.x, tileSizePx.y);
        const uint mip = min(uint(ceil(log2(max(maxTilePx, 1.0)))), g.hiz.mip_count - 1u);
        const uint2 mipSize = max(uint2(1u, 1u), g.hiz.size >> mip);
        const float2 uv0 = float2(tileXY) / float2(vd.grid_size.xy);
        const float2 uv1 = float2(tileXY + 1u) / float2(vd.grid_size.xy);
        const uint2 h0 = min(uint2(floor(uv0 * float2(mipSize))), mipSize - 1u);
        const uint2 h1 = min(uint2(floor(uv1 * float2(mipSize))), mipSize - 1u);
        float minDepth = 1.0;
        for (uint y = h0.y; y <= h1.y; ++y) {
            for (uint x = h0.x; x <= h1.x; ++x) {
                const float d = tex[NonUniformResourceIndex(g.hiz.slot)].Load(int3(int(x), int(y), int(mip))).x;
                if (d <= 0.0) {
                    return vd.far_z;
                }
                minDepth = min(minDepth, d);
            }
        }
        return min(volLinearizeDepth(minDepth, g.camera.near_plane), vd.far_z);
    }
    const float2 scale = float2(g.render_size) / float2(vd.grid_size.xy);
    const uint2 p0 = min(uint2(floor(float2(tileXY) * scale)), g.render_size - 1u);
    const uint2 p1 = min(uint2(ceil(float2(tileXY + 1u) * scale)), g.render_size);
    const uint2 maxPx = max(p1, p0 + 1u);
    float minDepth = 1.0;
    for (uint y = p0.y; y < maxPx.y; ++y) {
        for (uint x = p0.x; x < maxPx.x; ++x) {
            const float d = tex[NonUniformResourceIndex(pc.depth_slot)].Load(int3(int(x), int(y), 0)).x;
            if (d <= 0.0) {
                return vd.far_z;
            }
            minDepth = min(minDepth, d);
        }
    }
    return min(volLinearizeDepth(minDepth, g.camera.near_plane), vd.far_z);
}

[shader("compute")]
[numthreads(8, 8, 4)]
void volumetricInject(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
    const VolumetricData vd = bmLoadVolumetricData(pc.data);
    const GlobalData g = bmLoadGlobals(pc.globals);
    const bool useHiz = (vd.use_rt_shadows & 2u) != 0u;
    const bool useRtShadows = (vd.use_rt_shadows & 1u) != 0u;

    if (gtid.z == 0u) {
        if (tid.x < vd.grid_size.x && tid.y < vd.grid_size.y) {
            const float maxViewZ = volTileMaxViewZ(g, vd, tid.xy, useHiz);
            sMaxSlice[gtid.y][gtid.x] = volDepthToSlice(maxViewZ, vd.near_z, vd.far_z) * float(vd.grid_size.z) + 1.5;
        } else {
            sMaxSlice[gtid.y][gtid.x] = -1.0;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= vd.grid_size.x || tid.y >= vd.grid_size.y || tid.z >= vd.grid_size.z) {
        return;
    }

    const uint3 voxel = tid;
    if (float(tid.z) > sMaxSlice[gtid.y][gtid.x]) {
        volImg3d[NonUniformResourceIndex(pc.scatter_write_slot)][voxel] = float4(0.0);
        return;
    }

    const float3 invGrid = 1.0 / float3(vd.grid_size);
    const float2 uvUnjittered = (float2(tid.xy) + 0.5) * invGrid.xy;
    const float2 uvJittered = saturate((float2(tid.xy) + 0.5 + vd.jitter) * invGrid.xy);
    const float3 sunDir = normalize(g.sun_direction);
    const float3 ambTerm = vd.ambient_scale > 0.0
                               ? ambientRadiance(float3(0.0, 1.0, 0.0), g.ambient * vd.ambient_scale, g) * (1.0 / (4.0 * VOL_PI))
                               : float3(0.0);
    const bool useHistory = vd.history_valid != 0u && vd.temporal_blend < 1.0;
    const float blendFactor = clamp(vd.temporal_blend, 0.01, 1.0);
    const bool hasLights = !bmIsNull(g.lights) && g.light_count > 0u;
    const uint lightCount = hasLights ? min(g.light_count, MAX_LIGHTS) : 0u;
    const LightCullParams cullParams = lightCullParams(g);

    const float wUnjittered = (float(tid.z) + 0.5) * invGrid.z;
    const float zUnjittered = volSliceToDepth(wUnjittered, vd.near_z, vd.far_z);
    const float3 worldUnjittered = volReconstructWorld(g, uvUnjittered, zUnjittered);

    bool hasHist = false;
    float4 hist = float4(0.0);
    if (useHistory) {
        const float3 prevUvw = volWorldToPrevUvw(g, worldUnjittered, vd.near_z, vd.far_z);
        if (all(prevUvw >= float3(0.0)) && all(prevUvw <= float3(1.0))) {
            hist = volTex3d[NonUniformResourceIndex(pc.scatter_hist_slot)].SampleLevel(
                smp[NonUniformResourceIndex(pc.sampler_slot)], prevUvw, 0.0);
            hasHist = true;
        }
    }

    if (hasHist && ((tid.z & 3u) != (g.frame_index & 3u))) {
        volImg3d[NonUniformResourceIndex(pc.scatter_write_slot)][voxel] = hist;
        return;
    }

    const float wJittered = saturate((float(tid.z) + vd.z_jitter) * invGrid.z);
    const float zJittered = volSliceToDepth(wJittered, vd.near_z, vd.far_z);
    const float3 worldPos = volReconstructWorld(g, uvJittered, zJittered);

    const VolMediumSample medium = volSampleMedium(g, vd, worldPos);
    const float sigmaT = medium.density;

    float3 inScatter = medium.emission;
    if (sigmaT > VOL_MIN_EPS) {
        const float3 viewDir = normalize(worldPos - g.camera.position);
        float3 lighting = ambTerm;

        if (vd.sun_scale > 0.0) {
            float sunVis = 1.0;
            if (g.enable_shadows != 0u) {
                if (useRtShadows) {
                    sunVis = rayShadow(g, worldPos, sunDir, shadowRayMaxT(g), float3(0.0, 0.0, 0.0)) ? 0.0 : 1.0;
                } else if (!bmIsNull(vd.csm)) {
                    sunVis = volCsmVisibility(vd.csm, g, worldPos);
                } else if (pc.brix_cascade_count > 0u) {
                    sunVis = brixTraverseShadow(pc.brix_context_info_slot, pc.brix_brick_aabbs_slot,
                                                pc.brix_sdf_atlas_slot, pc.brix_sdf_sampler_slot,
                                                pc.brix_cascade_count, pc.brix_cascades, worldPos, sunDir, 0.08, 48.0)
                                 ? 0.0
                                 : 1.0;
                }
            }
            if (sunVis > 0.0) {
                const float phaseSun = volPhaseHG(dot(viewDir, sunDir), medium.anisotropy);
                lighting += g.sun_color * (sunVis * phaseSun * vd.sun_scale);
            }
        }

        if (hasLights) {
            const float3 viewPos = mul(g.camera.view, float4(worldPos, 1.0)).xyz;
            const uint3 cell = lightsCellIndexForPoint(viewPos, cullParams);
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
                    if (i >= lightCount) {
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
                    if (vd.punctual_shadow_rays != 0u && (l.flags & LIGHT_FLAG_NO_SHADOW) == 0u) {
                        if (useRtShadows) {
                            vis = rayShadow(g, worldPos, L, dist, float3(0.0, 0.0, 0.0)) ? 0.0 : 1.0;
                        } else if (pc.brix_cascade_count > 0u) {
                            vis = brixTraverseShadow(pc.brix_context_info_slot, pc.brix_brick_aabbs_slot,
                                                     pc.brix_sdf_atlas_slot, pc.brix_sdf_sampler_slot,
                                                     pc.brix_cascade_count, pc.brix_cascades, worldPos, L, 0.08, dist)
                                      ? 0.0
                                      : 1.0;
                        }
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

    if (hasHist) {
        result = lerp(hist, result, blendFactor);
    }

    volImg3d[NonUniformResourceIndex(pc.scatter_write_slot)][voxel] = result;
}
