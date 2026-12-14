#pragma once
#include "common/globals.slang"

float frameExposure(GlobalData g)
{
    float exposure = 1.0;
    if (!bmIsNull(g.exposure_state)) {
        const AutoExposureState state = bmLoadExposureState(g.exposure_state);
        if (state.avg_luminance > 0.0) {
            exposure = state.exposure;
        }
    }
    return exposure * g.exposure;
}
