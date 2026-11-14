#pragma once
#include "globals.inl"

#ifdef __SLANG__
static const uint EXPOSURE_GROUP_SIZE = 16u;
#else
constexpr uint EXPOSURE_GROUP_SIZE = 16U;
#endif

struct ExposurePush {
    BM_PTR(GlobalData) globals;
    BM_PTR(uint) histogram;
    BM_PTR(AutoExposureState) previous;
    BM_PTR(AutoExposureState) current;
    uint hdr_slot;
    float dt;
    float speed;
    uint visbuffer_slot;  // bindless sampled slot of the visibility buffer (R32_UINT): pixels without a triangle (sky) are not metered
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(ExposurePush) == 48 && offsetof(ExposurePush, hdr_slot) == 32 && offsetof(ExposurePush, speed) == 40 &&
              offsetof(ExposurePush, visbuffer_slot) == 44);
#endif
