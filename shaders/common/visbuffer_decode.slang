#pragma once
#include "visbuffer.slang"
#include "bindless.slang"

struct TriangleGeometry {
    float3 worldPos;
    float3 prevWorldPos;
    float3 worldNormal;      // interpolated vertex normal, normalised, facing the viewer (flipped for back faces)
    float3 geometricNormal;  // face normal (from the winding), normalised, facing the viewer
    float2 uv;
    float2 uvDdx;            // d uv / d pixel x
    float2 uvDdy;            // d uv / d pixel y
    float3 tangent;          // unit, perpendicular to worldNormal
    float3 bitangent;        // unit, perpendicular to both (worldNormal = tangent x bitangent unless the uvs are mirrored)
    uint materialIndex;
    uint entityIndex;
    bool backFacing;         // the camera sees the back of the triangle
    bool moved;
    bool teleport;
};

float2 visgeo_pixel_to_ndc(GlobalData* g, float2 pixelCenter)
{
    return pixelCenter / float2(g->render_size) * 2.0 - 1.0;
}

float3 pixelRayDirection(GlobalData* g, float2 pixelCenter)
{
    const float4 v = mul(g->camera.inv_proj, float4(visgeo_pixel_to_ndc(g, pixelCenter), 1.0, 1.0));
    const float3 viewDir = normalize(v.xyz / v.w);
    return normalize(mul(viewDir, (float3x3)g->camera.view));  // v * R = R^T v: the view matrix is rigid
}

static const float VISGEO_MAX_UV_GRADIENT = 1000.0;
static const float VISGEO_MAX_BARYCENTRIC = 1.0e6;

bool visgeo_barycentrics_ok(float3 b)
{
    return !(any(isnan(b)) || any(isinf(b))) && max(abs(b.x), max(abs(b.y), abs(b.z))) <= VISGEO_MAX_BARYCENTRIC;
}

float3 visgeo_barycentrics(float4 c0, float4 c1, float4 c2, float2 ndc, float3 fallback)
{
    const float3 b = clipBarycentrics(c0, c1, c2, ndc);
    return visgeo_barycentrics_ok(b) ? b : fallback;
}

float2 visgeo_sanitize_gradient(float2 d)
{
    d = select(isnan(d) || isinf(d), float2(0.0, 0.0), d);
    return clamp(d, float2(-VISGEO_MAX_UV_GRADIENT, -VISGEO_MAX_UV_GRADIENT), float2(VISGEO_MAX_UV_GRADIENT, VISGEO_MAX_UV_GRADIENT));
}

float3 visgeo_blend3(float3 a, float3 b, float3 c, float3 w)
{
    return a * w.x + b * w.y + c * w.z;
}

float2 visgeo_blend2(float2 a, float2 b, float2 c, float3 w)
{
    return a * w.x + b * w.y + c * w.z;
}

TriangleGeometry visgeo_triangle_data(uint triangleId, GlobalData* g, MeshletInstancesHead* head, float2 pixelCenter, bool needSurface = true)
{
    const VisTriangle t = loadVisTriangle(g, head, triangleId, needSurface);
    const float3 b = visgeo_barycentrics(t.clip[0], t.clip[1], t.clip[2], visgeo_pixel_to_ndc(g, pixelCenter), float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0));
    const float3 bx = needSurface ? visgeo_barycentrics(t.clip[0], t.clip[1], t.clip[2], visgeo_pixel_to_ndc(g, pixelCenter + float2(1.0, 0.0)), b)
                                  : float3(0.0, 0.0, 0.0);
    const float3 by = needSurface ? visgeo_barycentrics(t.clip[0], t.clip[1], t.clip[2], visgeo_pixel_to_ndc(g, pixelCenter + float2(0.0, 1.0)), b)
                                  : float3(0.0, 0.0, 0.0);

    TriangleGeometry r;
    r.worldPos = visgeo_blend3(t.worldPos[0], t.worldPos[1], t.worldPos[2], b);
    r.prevWorldPos = visgeo_blend3(t.prevWorldPos[0], t.prevWorldPos[1], t.prevWorldPos[2], b);
    r.moved = t.moved;
    r.teleport = t.teleport;
    r.uv = visgeo_blend2(t.uv[0], t.uv[1], t.uv[2], b);
    r.uvDdx = visgeo_sanitize_gradient(visgeo_blend2(t.uv[0], t.uv[1], t.uv[2], bx) - r.uv);
    r.uvDdy = visgeo_sanitize_gradient(visgeo_blend2(t.uv[0], t.uv[1], t.uv[2], by) - r.uv);
    r.materialIndex = t.material;
    r.entityIndex = t.entity;

    float3 n = visgeo_blend3(t.normal[0], t.normal[1], t.normal[2], b);
    n = dot(n, n) > 1e-12 ? normalize(n) : t.geoNormal;
    float3 ng = t.geoNormal;
    const float3 toCamera = g->camera.position - r.worldPos;
    r.backFacing = dot(ng, toCamera) < 0.0;

    // Tangent frame from the triangle's edges (see the header comment).
    float3 tangent = float3(0.0, 0.0, 0.0);
    float3 bitangent = float3(0.0, 0.0, 0.0);
    if (needSurface) {
        const float3 dp1 = t.worldPos[1] - t.worldPos[0];
        const float3 dp2 = t.worldPos[2] - t.worldPos[0];
        const float2 duv1 = t.uv[1] - t.uv[0];
        const float2 duv2 = t.uv[2] - t.uv[0];
        const float det = duv1.x * duv2.y - duv2.x * duv1.y;
        float3 dPdu = float3(0.0, 0.0, 0.0);
        float3 dPdv = float3(0.0, 0.0, 0.0);
        if (abs(det) > 1e-5 * length(duv1) * length(duv2)) {
            dPdu = (dp1 * duv2.y - dp2 * duv1.y) / det;
            dPdv = (dp2 * duv1.x - dp1 * duv2.x) / det;
        }
        float3 tu = dPdu - n * dot(n, dPdu);
        const float tuMax = max(abs(tu.x), max(abs(tu.y), abs(tu.z)));
        if (!(tuMax > 1e-30)) {
            // No usable uv mapping (degenerate uvs): any frame around n.
            const float3 helper = abs(n.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
            tu = cross(helper, n);
            dPdv = -cross(n, tu);
        } else {
            tu /= tuMax;
        }
        tangent = normalize(tu);
        const float3 bFromTangent = cross(n, tangent);
        // glTF: the bitangent points against increasing v.
        bitangent = dot(bFromTangent, -dPdv) < 0.0 ? -bFromTangent : bFromTangent;
    } else {
        r.uv = float2(0.0, 0.0);
        r.uvDdx = float2(0.0, 0.0);
        r.uvDdy = float2(0.0, 0.0);
    }
    if (r.backFacing) {
        n = -n;
        ng = -ng;
        tangent = -tangent;
        bitangent = -bitangent;
    }
    r.worldNormal = n;
    r.geometricNormal = ng;
    r.tangent = tangent;
    r.bitangent = bitangent;
    return r;
}

struct SurfaceSample {
    float3 albedo;     // linear base colour (factor x texture)
    float alpha;
    float3 normal;     // shading normal (normal map applied), unit
    float roughness;   // perceptual, [0, 1]
    float metalness;
    float3 emissive;
    float ior;
    float transmission;          // factor x transmission_tex.r
    float clearcoat;             // factor x clearcoat_tex.r
    float clearcoat_roughness;   // factor x clearcoat_roughness_tex.g
    float3 clearcoat_normal;     // geometric normal when no clearcoat normal map
    float thickness;             // factor x thickness_tex.g
    float attenuation_distance;  // 0 = infinite (no absorption)
    float3 attenuation_color;
    float specular_factor;  // factor x specular_tex.a (KHR_materials_specular)
    float3 specular_color;  // factor x specular_color_tex.rgb
    uint blend_mode;
    uint material_class;
};

SurfaceSample evalSurface(GlobalData* g, TriangleGeometry geo)
{
    const GPUMaterial m = g->scene.materials[bmMaterialRow(g->scene, geo.materialIndex)];
    const SamplerState s = smp[NonUniformResourceIndex(m.sampler_index)];

    SurfaceSample r;
    const float4 base = m.base_color * tex[NonUniformResourceIndex(m.diffuse_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy);
    r.albedo = base.rgb;
    r.alpha = base.a;

    r.normal = geo.worldNormal;
    if (m.normal_tex != 0u) {
        const float3 raw = tex[NonUniformResourceIndex(m.normal_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy).xyz * 2.0 - 1.0;
        const float2 xy = raw.xy;
        const float z = raw.z >= 0.0 ? raw.z : sqrt(max(0.0, 1.0 - dot(xy, xy)));
        const float3 nts = normalize(float3(xy * m.normal_scale, max(z, 1.0e-4)));
        r.normal = normalize(geo.tangent * nts.x + geo.bitangent * nts.y + geo.worldNormal * nts.z);
    }

    r.roughness = m.roughness;
    r.metalness = m.metalness;
    if (m.roughness_metalness_tex != 0u) {
        // glTF packing: G = roughness, B = metalness; multiplied with the factors.
        const float4 rm = tex[NonUniformResourceIndex(m.roughness_metalness_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy);
        r.roughness *= rm.g;
        r.metalness *= rm.b;
    }
    r.roughness = saturate(r.roughness);
    r.metalness = saturate(r.metalness);

    r.emissive = m.emissive;
    if (m.emissive_tex != 0u && any(m.emissive > 0.0)) {
        r.emissive *= tex[NonUniformResourceIndex(m.emissive_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy).rgb;
    }

    r.ior = m.ior;
    r.transmission = m.transmission;
    if (m.transmission_tex != 0u) {
        r.transmission *= tex[NonUniformResourceIndex(m.transmission_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy).r;
    }
    r.thickness = m.volume_thickness;
    if (m.thickness_tex != 0u) {
        r.thickness *= tex[NonUniformResourceIndex(m.thickness_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy).g;
    }
    r.attenuation_distance = m.attenuation_distance;
    r.attenuation_color = m.attenuation_color;
    r.specular_factor = m.specular_factor;
    if (m.specular_tex != 0u) {
        r.specular_factor *= tex[NonUniformResourceIndex(m.specular_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy).a;
    }
    r.specular_color = m.specular_color;
    if (m.specular_color_tex != 0u) {
        r.specular_color *=
            tex[NonUniformResourceIndex(m.specular_color_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy).rgb;
    }
    r.clearcoat = m.clearcoat;
    if (m.clearcoat_tex != 0u) {
        r.clearcoat *= tex[NonUniformResourceIndex(m.clearcoat_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy).r;
    }
    r.clearcoat_roughness = saturate(m.clearcoat_roughness);
    if (m.clearcoat_roughness_tex != 0u) {
        r.clearcoat_roughness *= tex[NonUniformResourceIndex(m.clearcoat_roughness_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy).g;
        r.clearcoat_roughness = saturate(r.clearcoat_roughness);
    }
    r.clearcoat_normal = geo.geometricNormal;
    if (m.clearcoat_normal_tex != 0u) {
        const float3 craw = tex[NonUniformResourceIndex(m.clearcoat_normal_tex)].SampleGrad(s, geo.uv, geo.uvDdx, geo.uvDdy).xyz * 2.0 - 1.0;
        const float2 cxy = craw.xy;
        const float cz = craw.z >= 0.0 ? craw.z : sqrt(max(0.0, 1.0 - dot(cxy, cxy)));
        const float3 cnts = normalize(float3(cxy * m.clearcoat_normal_scale, max(cz, 1.0e-4)));
        r.clearcoat_normal = normalize(geo.tangent * cnts.x + geo.bitangent * cnts.y + geo.geometricNormal * cnts.z);
    }
    r.blend_mode = m.blend_mode;
    r.material_class = m.material_class;
    return r;
}

SurfaceSample evalSurfaceRT(GlobalData* g, TriangleGeometry geo)
{
    const GPUMaterial m = g->scene.materials[bmMaterialRow(g->scene, geo.materialIndex)];
    const SamplerState s = smp[NonUniformResourceIndex(m.sampler_index)];

    SurfaceSample r;
    const float4 base = m.base_color * tex[NonUniformResourceIndex(m.diffuse_tex)].SampleLevel(s, geo.uv, 0.0);
    r.albedo = base.rgb;
    r.alpha = base.a;

    r.normal = geo.worldNormal;
    if (m.normal_tex != 0u) {
        const float3 raw = tex[NonUniformResourceIndex(m.normal_tex)].SampleLevel(s, geo.uv, 0.0).xyz * 2.0 - 1.0;
        const float2 xy = raw.xy;
        const float z = raw.z >= 0.0 ? raw.z : sqrt(max(0.0, 1.0 - dot(xy, xy)));
        const float3 nts = normalize(float3(xy * m.normal_scale, max(z, 1.0e-4)));
        r.normal = normalize(geo.tangent * nts.x + geo.bitangent * nts.y + geo.worldNormal * nts.z);
    }

    r.roughness = m.roughness;
    r.metalness = m.metalness;
    if (m.roughness_metalness_tex != 0u) {
        const float4 rm = tex[NonUniformResourceIndex(m.roughness_metalness_tex)].SampleLevel(s, geo.uv, 0.0);
        r.roughness *= rm.g;
        r.metalness *= rm.b;
    }
    r.roughness = saturate(r.roughness);
    r.metalness = saturate(r.metalness);

    r.emissive = m.emissive;
    if (m.emissive_tex != 0u && any(m.emissive > 0.0)) {
        r.emissive *= tex[NonUniformResourceIndex(m.emissive_tex)].SampleLevel(s, geo.uv, 0.0).rgb;
    }

    // KHR tail (ray hits use SampleLevel(0): no derivatives, documented mip aliasing).
    r.ior = m.ior;
    r.transmission = m.transmission;
    if (m.transmission_tex != 0u) {
        r.transmission *= tex[NonUniformResourceIndex(m.transmission_tex)].SampleLevel(s, geo.uv, 0.0).r;
    }
    r.thickness = m.volume_thickness;
    if (m.thickness_tex != 0u) {
        r.thickness *= tex[NonUniformResourceIndex(m.thickness_tex)].SampleLevel(s, geo.uv, 0.0).g;
    }
    r.attenuation_distance = m.attenuation_distance;
    r.attenuation_color = m.attenuation_color;
    r.specular_factor = m.specular_factor;
    if (m.specular_tex != 0u) {
        r.specular_factor *= tex[NonUniformResourceIndex(m.specular_tex)].SampleLevel(s, geo.uv, 0.0).a;
    }
    r.specular_color = m.specular_color;
    if (m.specular_color_tex != 0u) {
        r.specular_color *= tex[NonUniformResourceIndex(m.specular_color_tex)].SampleLevel(s, geo.uv, 0.0).rgb;
    }
    r.clearcoat = m.clearcoat;
    if (m.clearcoat_tex != 0u) {
        r.clearcoat *= tex[NonUniformResourceIndex(m.clearcoat_tex)].SampleLevel(s, geo.uv, 0.0).r;
    }
    r.clearcoat_roughness = saturate(m.clearcoat_roughness);
    if (m.clearcoat_roughness_tex != 0u) {
        r.clearcoat_roughness *= tex[NonUniformResourceIndex(m.clearcoat_roughness_tex)].SampleLevel(s, geo.uv, 0.0).g;
        r.clearcoat_roughness = saturate(r.clearcoat_roughness);
    }
    r.clearcoat_normal = geo.geometricNormal;
    if (m.clearcoat_normal_tex != 0u) {
        const float3 craw = tex[NonUniformResourceIndex(m.clearcoat_normal_tex)].SampleLevel(s, geo.uv, 0.0).xyz * 2.0 - 1.0;
        const float2 cxy = craw.xy;
        const float cz = craw.z >= 0.0 ? craw.z : sqrt(max(0.0, 1.0 - dot(cxy, cxy)));
        const float3 cnts = normalize(float3(cxy * m.clearcoat_normal_scale, max(cz, 1.0e-4)));
        r.clearcoat_normal = normalize(geo.tangent * cnts.x + geo.bitangent * cnts.y + geo.geometricNormal * cnts.z);
    }
    r.blend_mode = m.blend_mode;
    r.material_class = m.material_class;
    return r;
}
