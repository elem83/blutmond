#pragma once
#include "types.inl"

struct LayoutCheck {
    float3 a;                  // offset 0
    float3 b;                  // offset 12
    uint c;                    // offset 24
    BM_REF(float) ptr;         // offset 28
    Transform3x4 xf;           // offset 36
};

#ifndef __SLANG__
#include <cstddef>
static_assert(offsetof(LayoutCheck, a) == 0);
static_assert(offsetof(LayoutCheck, b) == 12);
static_assert(offsetof(LayoutCheck, c) == 24);
static_assert(offsetof(LayoutCheck, ptr) == 28);
static_assert(offsetof(LayoutCheck, xf) == 36);
static_assert(sizeof(LayoutCheck) == 84);
static_assert(alignof(LayoutCheck) == 4);
#endif
