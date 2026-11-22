#pragma once
static const float PI = 3.14159265358979;
static const float MIN_ROUGHNESS = 0.045;

float D_GGX(float NoH, float a2)
{
    const float d = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

// Height-correlated Smith visibility V = G / (4 NoL NoV) (Heitz 2014).
float V_SmithGGXCorrelated(float NoV, float NoL, float a2)
{
    const float gv = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    const float gl = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-6);
}

float3 F_Schlick(float3 f0, float VoH)
{
    const float f = pow(saturate(1.0 - VoH), 5.0);
    return f0 + (1.0 - f0) * f;
}

float3 specularF0(float3 albedo, float metalness)
{
    return lerp(float3(0.04, 0.04, 0.04), albedo, metalness);
}

float iorF0(float ior)
{
    if (ior == 1.5) {
        return 0.04;
    }
    const float f = (ior - 1.0) / (ior + 1.0);
    return f * f;
}

float3 specularF0Ior(float3 albedo, float metalness, float ior)
{
    if (ior == 1.5) {
        return specularF0(albedo, metalness);
    }
    return lerp(float3(iorF0(ior)), albedo, metalness);
}

float3 specularF0Material(float3 albedo, float metalness, float ior, float specularFactor, float3 specularColor)
{
    if (specularFactor == 1.0 && all(specularColor == float3(1.0))) {
        return specularF0Ior(albedo, metalness, ior);
    }
    const float3 tint = min(specularFactor * specularColor, float3(1.0));
    return lerp(float3(iorF0(ior)) * tint, albedo, metalness);
}

float schlickScalar(float f0, float cosTheta)
{
    const float x = saturate(1.0 - cosTheta);
    const float x5 = x * x * x * x * x;
    return f0 + (1.0 - f0) * x5;
}

float clearcoatWeight(float clearcoatFactor, float coatF0, float nDotVc)
{
    if (clearcoatFactor <= 0.0) {
        return 0.0;
    }
    return clearcoatFactor * schlickScalar(coatF0, saturate(nDotVc));
}

// The base layer keeps (1 - w): energy conservation per the glTF clearcoat spec.
float clearcoatBaseScale(float w)
{
    return 1.0 - w;
}

float clearcoatDirect(float3 Nc, float3 V, float3 L, float coatRoughness)
{
    const float NoL = dot(Nc, L);
    if (NoL <= 0.0) {
        return 0.0;
    }
    const float NoV = max(dot(Nc, V), 0.0);
    const float3 H = normalize(V + L);
    const float NoH = saturate(dot(Nc, H));
    const float r = clamp(coatRoughness, MIN_ROUGHNESS, 1.0);
    const float alpha = r * r;
    const float a2 = alpha * alpha;
    const float d = NoH * NoH * (a2 - 1.0) + 1.0;
    const float D = a2 / (PI * d * d);
    const float gv = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    const float gl = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    const float vis = 0.5 / max(gv + gl, 1e-6);
    return NoL * D * vis;
}

float3 envBrdfApprox(float3 f0, float roughness, float NoV)
{
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    const float4 r = roughness * c0 + c1;
    const float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    const float2 ab = float2(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

float3 brdfTimesCosine(float3 N, float3 V, float3 L, float3 albedo, float roughness, float metalness)
{    const float NoL = dot(N, L);
    if (NoL <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    const float NoV = max(dot(N, V), 0.0);
    const float3 H = normalize(V + L);
    const float NoH = saturate(dot(N, H));
    const float VoH = saturate(dot(V, H));
    const float r = clamp(roughness, MIN_ROUGHNESS, 1.0);
    const float alpha = r * r;
    const float a2 = alpha * alpha;
    const float3 F = F_Schlick(specularF0(albedo, metalness), VoH);
    const float3 spec = F * (D_GGX(NoH, a2) * V_SmithGGXCorrelated(NoV, NoL, a2));
    const float3 specAlbedo = envBrdfApprox(specularF0(albedo, metalness), r, max(NoV, 1e-4));
    const float3 diffuse = saturate(1.0 - specAlbedo) * (albedo * (1.0 - metalness) / PI);
    return (diffuse + spec) * NoL;
}


float3 specularBrdfTimesCosine(float3 N, float3 V, float3 L, float3 f0, float roughness)
{
    const float NoL = dot(N, L);
    if (NoL <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    const float NoV = max(dot(N, V), 0.0);
    const float3 H = normalize(V + L);
    const float NoH = saturate(dot(N, H));
    const float VoH = saturate(dot(V, H));
    const float r = clamp(roughness, MIN_ROUGHNESS, 1.0);
    const float alpha = r * r;
    const float a2 = alpha * alpha;
    const float3 F = F_Schlick(f0, VoH);
    const float3 spec = F * (D_GGX(NoH, a2) * V_SmithGGXCorrelated(NoV, NoL, a2));
    return spec * NoL;
}
