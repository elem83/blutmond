#pragma once
#include "../../src/shared/globals.inl"

float4 viewRayTanTransform(GlobalData* g)
{
    const float4 a = mul(g->camera.inv_proj, float4(0.0, 0.0, 1.0, 1.0));
    const float4 b = mul(g->camera.inv_proj, float4(1.0, 1.0, 1.0, 1.0));
    const float2 ta = a.xy / (-a.z);
    const float2 tb = b.xy / (-b.z);
    return float4(ta, tb - ta);
}

float3 viewPositionFromDepth(float4 tanTransform, float2 ndc, float viewZ)
{
    const float2 t = tanTransform.xy + ndc * tanTransform.zw;
    return float3(t * viewZ, -viewZ);
}

float2 pixelCenterToNdc(GlobalData* g, float2 pixelCenter)
{
    return pixelCenter / float2(g->render_size) * 2.0 - 1.0;
}
