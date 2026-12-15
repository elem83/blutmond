#pragma once
#include "types.inl"

struct ImGuiVertex {
    float2 pos;
    float2 uv;
    uint color;
};

struct ImGuiPush {
    BM_REF(ImGuiVertex) verts;
    float2 scale;
    float2 translate;
    uint tex_slot;
    uint sampler_slot;
};

#ifndef __SLANG__
#include <cstddef>

static_assert(sizeof(ImGuiVertex) == 20 && offsetof(ImGuiVertex, uv) == 8 && offsetof(ImGuiVertex, color) == 16);
static_assert(sizeof(ImGuiPush) == 32 && offsetof(ImGuiPush, scale) == 8 && offsetof(ImGuiPush, tex_slot) == 24 &&
              offsetof(ImGuiPush, sampler_slot) == 28);
#endif
