#pragma once
#include "globals.slang"

static const float3 SKY_ZENITH = float3(0.30, 0.55, 1.10);
static const float3 SKY_HORIZON = float3(0.85, 0.95, 1.10);
static const float3 SKY_GROUND = float3(0.14, 0.12, 0.10);
static const float SUN_DISK_COS = 0.99996192;  // cos(0.5 degrees)
static const float SUN_DISK_RADIANCE = 2000.0;

float dayFactor(float3 sunDir)
{
    return 0.03 + 0.97 * smoothstep(-0.12, 0.25, sunDir.y);
}

float3 analyticSkyNoSun(float3 dir, GlobalData* g)
{
    const float3 sunDir = g->sun_direction;
    const float day = dayFactor(sunDir);
    const float warm = 1.0 - saturate(sunDir.y * 2.5);  // 1 at / below the horizon, 0 above ~24 degrees
    const float towardsSun = pow(saturate(dot(normalize(float3(dir.x, 0.0, dir.z) + float3(1e-5, 0.0, 0.0)), normalize(float3(sunDir.x, 0.0, sunDir.z) + float3(1e-5, 0.0, 0.0)))), 3.0);
    const float horizonBand = pow(1.0 - saturate(abs(dir.y)), 6.0);
    float3 horizon = SKY_HORIZON;
    horizon = lerp(horizon, float3(1.6, 0.75, 0.35), warm * towardsSun * horizonBand);
    float3 sky = lerp(horizon, SKY_ZENITH, pow(saturate(dir.y), 0.5));
    return lerp(sky, SKY_GROUND, smoothstep(0.0, -0.15, dir.y)) * day;
}

float3 analyticSky(float3 dir, GlobalData* g)
{
    const float3 sunDir = g->sun_direction;
    const float cosToSun = dot(dir, sunDir);
    const float disk = smoothstep(SUN_DISK_COS, SUN_DISK_COS + 0.00001, cosToSun) * smoothstep(0.0, 0.02, dir.y);
    return analyticSkyNoSun(dir, g) + g->sun_color * (disk * SUN_DISK_RADIANCE);
}

float3 ambientRadiance(float3 dir, float scale, GlobalData* g)
{
    const float3 skyAverage = lerp(SKY_HORIZON, SKY_ZENITH, 0.5);
    const float3 ground = SKY_GROUND;
    return lerp(ground, skyAverage * 0.55, dir.y * 0.5 + 0.5) * dayFactor(g->sun_direction) * scale;
}
