#pragma once
#include "types.inl"

struct LayoutCheck {
    float3 a;                  // offset 0
    float3 b;                  // offset 12
    uint c;                    // offset 24
    BM_PTR(float) ptr;         // offset 32 (8-aligned)
    Transform3x4 xf;           // offset 40
};

#ifndef __SLANG__
#include <cstddef>
static_assert(offsetof(LayoutCheck, a) == 0);
static_assert(offsetof(LayoutCheck, b) == 12);
static_assert(offsetof(LayoutCheck, c) == 24);
static_assert(offsetof(LayoutCheck, ptr) == 32);
static_assert(offsetof(LayoutCheck, xf) == 40);
static_assert(sizeof(LayoutCheck) == 88);
static_assert(alignof(LayoutCheck) == 8);
#endif
