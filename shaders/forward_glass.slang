#include "common/buffer_heap.slang"
#include "../src/shared/transparent.inl"
#include "../src/shared/taa_transparent.inl"
#include "common/taa_math.slang"
#include "common/bindless.slang"
#include "common/csm_shade.slang"
#include "common/brdf.slang"
#include "common/visbuffer_decode.slang"
#include "common/pgi.slang"
#include "common/trace.slang"
#include "common/sky_analytic.slang"

[[vk::push_constant]] TransparentPush pc;


struct GlassVertex {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float2 uv : TEXCOORD2;
};

struct GlassPrim {
    bool cull : SV_CullPrimitive;
};

struct GlassIn {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float2 uv : TEXCOORD2;
};

groupshared float4 sClip[MAX_MESHLET_VERTICES];

uint glassHash(uint x, uint y, uint z)
{
    uint h = x * 1973u + y * 9277u + z * 26699u;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

float2 glassUintToFloat2(uint h)
{
    return float2(float(h & 0xFFFFu), float(h >> 16u)) / 65535.0;
}

float3 glassSampleGgx(float3 n, float3 v, float roughness, float2 u)
{
    const float a = max(roughness * roughness, 1.0e-4);
    const float phi = 2.0 * PI * u.x;
    const float cosTheta = sqrt((1.0 - u.y) / max(1.0 + (a * a - 1.0) * u.y, 1.0e-6));
    const float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    const float3 up = abs(n.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    const float3 t = normalize(cross(up, n));
    const float3 b = cross(n, t);
    const float3 h = normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + n * cosTheta);
    return reflect(-v, h);
}

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void glassMesh(uint lane : SV_GroupIndex, uint3 groupId : SV_GroupID, out vertices GlassVertex verts[MAX_MESHLET_VERTICES],
               out indices uint3 tris[MAX_MESHLET_TRIANGLES], out primitives GlassPrim prims[MAX_MESHLET_TRIANGLES])
{
    const TransparentDraw draw = bmLoadTransparentDraw(pc.draws, pc.draw_index);
    if (groupId.x >= draw.meshlet_count) {
        SetMeshOutputCounts(0, 0);
        return;
    }
    GlobalData g = bmLoadGlobals(pc.globals);
    const GPUMesh mesh = bmLoadMesh(g.scene.meshes, draw.mesh_index);
    const Meshlet ml = bmLoadMeshlet(mesh.meshlets, groupId.x);
    const GPUMaterial material = bmLoadMaterial(g.scene.materials, bmMaterialRow(g.scene, draw.material_index));
    const bool hasUvs = !bmIsNull(mesh.uvs);
    const bool hasNormals = !bmIsNull(mesh.normals);
    const uint skinBase = skinPaletteBase(g, mesh, draw.entity_index);

    SetMeshOutputCounts(ml.vertex_count, ml.triangle_count);

    for (uint v = lane; v < ml.vertex_count; v += 32) {
        const uint vi = bmLoadUint(mesh.indirect_vertices, ml.indirect_vertex_offset + v);
        const float3 localPos = morphedPosition(g, mesh, draw.entity_index, vi);
        const float3 world = skinBase != INVALID_SKIN ? skinPoint(g, mesh, draw.entity_index, skinBase, vi, localPos)
                                                      : mul(draw.world, float4(localPos, 1.0)).xyz;
        const float4 clip = mul(g.camera.view_proj, float4(world, 1.0));
        sClip[v] = clip;
        const float3 worldNormal = skinBase != INVALID_SKIN
                                       ? (hasNormals ? skinNormal(g, mesh, skinBase, vi, morphedNormal(g, mesh, draw.entity_index, vi))
                                                     : float3(0.0, 1.0, 0.0))
                                       : (hasNormals ? normalize(mul((float3x3)draw.world, morphedNormal(g, mesh, draw.entity_index, vi)))
                                                     : float3(0.0, 1.0, 0.0));
        verts[v] = GlassVertex(clip, world, worldNormal, hasUvs ? bmLoadFloat2(mesh.uvs, vi) : float2(0.0, 0.0));
    }
    GroupMemoryBarrierWithGroupSync();

    const bool twoSided = (material.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;
    const float handedness =
        determinant((float3x3)draw.world) < 0.0 ? -1.0 : 1.0;
    for (uint t = lane; t < ml.triangle_count; t += 32) {
        const uint3 idx = loadTriangleIndices(mesh, ml, t);
        tris[t] = idx;
        const float4 c0 = sClip[idx.x];
        const float4 c1 = sClip[idx.y];
        const float4 c2 = sClip[idx.z];
        bool culled = false;
        if (!twoSided && c0.w > 0.0 && c1.w > 0.0 && c2.w > 0.0) {
            culled = determinant(float3x3(c0.xyw, c1.xyw, c2.xyw)) * handedness >= 0.0;
        }
        prims[t] = GlassPrim(culled);
    }
}

void glassTangentFrame(float3 n, float3 dpdx, float3 dpdy, float2 uvdx, float2 uvdy, out float3 tangent,
                       out float3 bitangent)
{
    const float det = uvdx.x * uvdy.y - uvdy.x * uvdx.y;
    float3 dPdu = float3(0.0, 0.0, 0.0);
    float3 dPdv = float3(0.0, 0.0, 0.0);
    if (abs(det) > 1e-8) {
        dPdu = (dpdx * uvdy.y - dpdy * uvdx.y) / det;
        dPdv = (dpdy * uvdx.x - dpdx * uvdy.x) / det;
    }
    float3 tu = dPdu - n * dot(n, dPdu);
    const float tuMax = max(abs(tu.x), max(abs(tu.y), abs(tu.z)));
    if (!(tuMax > 1e-30)) {
        const float3 helper = abs(n.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        tu = cross(helper, n);
        dPdv = -cross(n, tu);
    } else {
        tu /= tuMax;
    }
    tangent = normalize(tu);
    const float3 bFromTangent = cross(n, tangent);
    bitangent = dot(bFromTangent, -dPdv) < 0.0 ? -bFromTangent : bFromTangent;
}

// Reference applyIorToRoughness(): rough glass blurs the transmitted background.
float glassIorToRoughness(float roughness, float ior)
{
    return saturate(roughness * saturate(ior * 2.0 - 2.0));
}

float glassShadow(GlobalData g, uint2 px, float3 P, float3 Ng)
{
    if (!bmIsNull(pc.csm)) {
        return csmVisibility(pc.csm, g, px, P, Ng);
    }
    if (pc.shadow_slot == 0u) {
        return 1.0;
    }
    const uint s = max(pc.shadow_scale, 1u);
    const uint2 q = min(px / s, (uint2(g.render_size) + s - 1u) / s - 1u);
    return saturate(tex[pc.shadow_slot].Load(int3(int2(q), 0)).x);
}

struct GlassShadeResult
{
    float4 color;
    float refractionPixels;
    float coverage;
    float roughness;
};

GlassShadeResult glassShade(GlassIn input)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const TransparentDraw draw = bmLoadTransparentDraw(pc.draws, pc.draw_index);
    const GPUMaterial material = bmLoadMaterial(g.scene.materials, bmMaterialRow(g.scene, draw.material_index));
    const uint2 px = uint2(input.position.xy);
    const float3 P = input.worldPos;
    const float3 V = normalize(g.camera.position - P);
    const float3 dpdx = ddx(P);
    const float3 dpdy = ddy(P);
    const float3 faceNormal = normalize(cross(dpdx, dpdy));
    const float3 geoNormal = dot(faceNormal, V) < 0.0 ? -faceNormal : faceNormal;
    float3 shNormal = dot(input.worldNormal, input.worldNormal) > 1e-12 ? normalize(input.worldNormal) : faceNormal;
    if (dot(shNormal, geoNormal) < 0.0) {
        shNormal = -shNormal;
    }

    TriangleGeometry geo;
    geo.worldPos = P;
    geo.worldNormal = shNormal;
    geo.geometricNormal = geoNormal;
    geo.uv = input.uv;
    geo.uvDdx = visgeo_sanitize_gradient(ddx(input.uv));
    geo.uvDdy = visgeo_sanitize_gradient(ddy(input.uv));
    geo.worldPosDdx = dpdx;
    geo.worldPosDdy = dpdy;
    glassTangentFrame(shNormal, dpdx, dpdy, geo.uvDdx, geo.uvDdy, geo.tangent, geo.bitangent);
    geo.materialIndex = draw.material_index;
    geo.entityIndex = 0u;
    geo.backFacing = dot(faceNormal, V) < 0.0;

    const SurfaceSample s = evalSurface(g, geo);
    const float layerAo = saturate(s.ambient_occlusion);
    const float3 N = s.normal;
    const float NoV = saturate(dot(N, V));
    const float roughness = clamp(s.roughness, MIN_ROUGHNESS, 1.0);
    const float3 f0 = specularF0Material(s.albedo, s.metalness, s.ior, s.specular_factor, s.specular_color);
    const float3 fresnel = F_Schlick(f0, NoV);
    const float fresnelAvg = dot(fresnel, float3(1.0 / 3.0));
    const float3 L = g.sun_direction;
    const float guard = smoothstep(0.0, 0.1, dot(geoNormal, L));

    const float3 Nc = s.clearcoat_normal;
    const float coatF0 = iorF0(s.ior);
    const float coatW = clearcoatWeight(s.clearcoat, coatF0, dot(Nc, V));
    const float3 R = reflect(-V, N);
    const float3 Rc = reflect(-V, Nc);

    // Reflection: sun specular + ambient/probe specular (clearcoat replaces the base lobe by w).
    float3 baseSpec = g.sun_color * specularBrdfTimesCosine(N, V, L, f0, roughness) * guard *
                      glassShadow(g, px, geo.worldPos, geo.geometricNormal);
    float3 coatSpec = g.sun_color * specularBrdfTimesCosine(Nc, V, L, float3(coatF0), s.clearcoat_roughness) * guard *
                      glassShadow(g, px, geo.worldPos, geo.geometricNormal);
    float3 ambientSpec;
    bool traced = false;
    if (pc.rt_reflection != 0u && roughness <= pc.reflection_cut && g.rt_instance_count > 0u) {
        const uint seed = glassHash(px.x, px.y, g.frame_index);
        float3 rd = glassSampleGgx(N, V, roughness, glassUintToFloat2(seed));
        if (dot(N, rd) <= 0.0) {
            rd = N;
        }
        TraceParams tp;
        tp.max_bounces = 1u;
        tp.max_transmissive = 1u;
        tp.shadow_rays = g.enable_shadows != 0u ? 1u : 0u;
        tp.flags = TRACE_SKY | TRACE_PGI | TRACE_ALPHA;
        tp.min_roughness = MIN_ROUGHNESS;
        tp.max_distance = pc.max_distance;
        const TraceResult hit = traceRadiance(g, P + geoNormal * (g.shadow_bias + 1.0e-4), rd, tp, seed);
        ambientSpec = hit.radiance * envBrdfApprox(f0, roughness, NoV) * layerAo;
        traced = true;
    } else if (!bmIsNull(g.pgi) && pc.gbuf_depth_slot != 0u) {
        float3 spec;
        float confidence;
        const float viewZ = -mul(g.camera.view, float4(P, 1.0)).z;
        const float3 gi = pgiUpsampleHalf(g, px, viewZ, N, pc.gbuf_depth_slot, pc.gbuf_normal_slot);
        ambientSpec = gi * envBrdfApprox(f0, roughness, NoV) * layerAo;
        (void)spec;
        (void)confidence;
    } else {
        ambientSpec = ambientRadiance(R, g.ambient, g) * envBrdfApprox(f0, roughness, NoV) * layerAo;
    }
    float3 reflection = baseSpec + ambientSpec;
    if (coatW > 0.0) {
        const float3 coatAmbient = ambientRadiance(Rc, g.ambient, g) *
                                   envBrdfApprox(float3(coatF0), s.clearcoat_roughness, saturate(dot(Nc, V))) * layerAo;
        const float3 coatTotal = coatSpec + coatAmbient;
        reflection = lerp(reflection * clearcoatBaseScale(coatW), coatTotal, coatW);
    }

    const float2 screenSize = float2(g.render_size);
    const float2 screenUv = (float2(px) + 0.5) / screenSize;
    const float2 depthSize = max(float2(g.render_size) * 0.5, float2(1.0));
    const float surfaceZ = tex[pc.gbuf_depth_slot].Load(int3(min(int2(float2(px) * 0.5), int2(depthSize) - 1), 0)).x;
    const float thickness = max(s.thickness * pc.thickness_scale, 0.0);
    const float3 refracted = refract(-V, N, 1.0 / max(s.ior, 1.0));
    const bool tir = dot(refracted, refracted) < 1.0e-8;
    float2 sampleUv = screenUv;
    float exitZ = surfaceZ;
    float pathLength = 0.0;
    if (!tir && thickness > 0.0) {
        const float3 exitP = P + normalize(refracted) * thickness;
        const float4 clip = mul(g.camera.view_proj, float4(exitP, 1.0));
        if (clip.w > 1.0e-6) {
            const float2 exitUv = clip.xy / clip.w * 0.5 + 0.5;
            sampleUv = clamp(screenUv + (exitUv - screenUv) * pc.refraction, float2(0.0), float2(1.0));
            exitZ = -mul(g.camera.view, float4(exitP, 1.0)).z;
            pathLength = thickness;
        }
    }

    const float rough = glassIorToRoughness(roughness, s.ior);
    const float chainBase = log2(max(max(g.render_size.x, g.render_size.y), 1.0));
    const float transmissionLod = clamp(chainBase * rough, 0.0,
                                        max(float(pc.scene_color_mips) - 1.0, 0.0));
    const SamplerState samp = smp[NonUniformResourceIndex(pc.scene_color_sampler_slot)];
    const bool traceRefraction = pc.rt_refraction != 0u && transmissionLod < 1.0;
    const int2 bgPx = min(int2(sampleUv * depthSize), int2(depthSize) - 1);
    const float bgZ = tex[pc.gbuf_depth_slot].Load(int3(bgPx, 0)).x;
    const float bias = 1.0e-4 * surfaceZ + 1.0e-4;
    const bool foregroundLeak = bgZ <= 0.0 || bgZ <= surfaceZ + bias;
    const bool wrongSurface = abs(bgZ - exitZ) > pc.leak_tolerance * max(exitZ, 1.0) + bias;
    float3 transmitted = float3(0.0, 0.0, 0.0);
    if (!tir) {
        if (traceRefraction) {
            TraceParams tp;
            tp.max_bounces = 1u;
            tp.max_transmissive = pc.max_transmissive;
            tp.shadow_rays = g.enable_shadows != 0u ? 1u : 0u;
            tp.flags = TRACE_SKY | TRACE_PGI | TRACE_ALPHA;
            tp.min_roughness = MIN_ROUGHNESS;
            tp.max_distance = pc.max_distance;
            const uint seed = (px.x * 1973u) ^ (px.y * 9277u) ^ (g.frame_index * 26699u);
            const float3 dir = thickness > 0.0 ? normalize(refracted) : -V;
            transmitted = traceRadiance(g, P - geoNormal * 1.0e-4, dir, tp, seed).radiance * s.albedo;
        } else {
            float2 uv = sampleUv;
            if (foregroundLeak || wrongSurface) {
                uv = screenUv;
            }
            transmitted = tex[pc.scene_color_slot].SampleLevel(samp, uv, transmissionLod).rgb;
            if (s.attenuation_distance > 0.0 && pathLength > 0.0) {
                transmitted *= pow(max(s.attenuation_color, float3(1.0e-4)), pathLength / max(s.attenuation_distance, 1.0e-4));
            }
            transmitted *= s.albedo;
        }
    }

    const float transmissionWeight = tir ? 0.0 : (1.0 - fresnelAvg) * clearcoatBaseScale(coatW);
    float3 color = reflection + transmitted * transmissionWeight;
    float alpha = s.alpha;
    const uint mode = draw.blend_mode;
    if (mode == BLEND_MODE_PREMULTIPLIED) {
        color *= alpha;
    } else if (mode == BLEND_MODE_ADDITIVE) {
        color = transmitted * transmissionWeight + reflection;
        alpha = 1.0;
    } else if (mode == BLEND_MODE_MULTIPLY) {
        color = max(transmitted, float3(0.0));
        alpha = 1.0;
    } else if (mode == BLEND_MODE_OPAQUE || mode == BLEND_MODE_MASKED) {
        alpha = 1.0;
    }
    GlassShadeResult out;
    out.color = float4(max(color, float3(0.0)), alpha);
    out.refractionPixels = length((sampleUv - screenUv) * float2(g.render_size));
    out.coverage = transmissionWeight;
    out.roughness = roughness;
    return out;
}

[shader("fragment")]
float4 glassFragment(GlassIn input) : SV_Target
{
    return glassShade(input).color;
}

struct GlassTargets
{
    float4 color : SV_Target0;
    float2 velocity : SV_Target1;
    float reactive : SV_Target2;
};

[shader("fragment")]
GlassTargets glassFragmentTaa(GlassIn input)
{
    GlobalData g = bmLoadGlobals(pc.globals);
    const GlassShadeResult r = glassShade(input);
    GlassTargets out;
    out.color = r.color;
    out.velocity = reprojectionVelocityH(float4(input.worldPos, 1.0), g.view_proj_unjittered,
                                         g.prev_view_proj_unjittered, float2(g.render_size));
    out.reactive = GLASS_REACTIVE_FLOOR + (1.0 - GLASS_REACTIVE_FLOOR) *
                                              glassReactive(r.refractionPixels, r.roughness, r.coverage);
    return out;
}
