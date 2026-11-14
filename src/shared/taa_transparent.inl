#pragma once

float taaTransparentAbs(float x)
{
    return x < 0.0 ? -x : x;
}

float taaTransparentClamp01(float x)
{
    return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x);
}

float taaTransparentMax(float a, float b)
{
    return a > b ? a : b;
}

static const float GLASS_REACTIVE_FLOOR = 0.02;

static const float GLASS_VELOCITY_THRESHOLD = 0.5;

float glassReactive(float refractionPixels, float roughness, float coverage)
{
    const float displacement = taaTransparentClamp01(taaTransparentAbs(refractionPixels) / 8.0);
    const float frost = 0.25 * taaTransparentClamp01(roughness);
    return taaTransparentClamp01(taaTransparentMax(displacement, frost) * taaTransparentClamp01(coverage));
}

float glassBlendAlpha(float alpha, float reactive)
{
    return taaTransparentClamp01(taaTransparentMax(alpha, reactive));
}

bool glassUsesVelocity(float reactive)
{
    return reactive > GLASS_VELOCITY_THRESHOLD;
}
