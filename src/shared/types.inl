#pragma once

#ifdef __SLANG__

#define BM_PTR(T) T*

struct BMRef {
    uint slot;
    uint elem;
};

#define BM_REF(T) BMRef

#else

#include <cstdint>
#include <glm/glm.hpp>

using uint = uint32_t;
using float2 = glm::vec2;
using float3 = glm::vec3;
using float4 = glm::vec4;
using int2 = glm::ivec2;
using int3 = glm::ivec3;
using int4 = glm::ivec4;
using uint2 = glm::uvec2;
using uint3 = glm::uvec3;
using uint4 = glm::uvec4;
using float3x3 = glm::mat3;
using float4x4 = glm::mat4;

template <typename T>
struct DevicePtr {
    uint64_t address = 0;

    constexpr auto operator==(const DevicePtr&) const -> bool = default;
    explicit constexpr operator bool() const {
        return address != 0;
    }
};
static_assert(sizeof(DevicePtr<int>) == sizeof(uint64_t));

#define BM_PTR(T) DevicePtr<T>

template <typename T>
struct DeviceRef {
    uint32_t slot = 0xFFFFFFFFU;
    uint32_t elem = 0;

    constexpr auto operator==(const DeviceRef&) const -> bool = default;
};
static_assert(sizeof(DeviceRef<int>) == sizeof(uint64_t) && alignof(DeviceRef<int>) == 4);

#define BM_REF(T) DeviceRef<T>

#endif  // __SLANG__

struct Transform3x4 {
    float4 row[3];
};

#ifdef __SLANG__

float3 transformPoint(Transform3x4 t, float3 p) {
    const float4 v = float4(p, 1.0);
    return float3(dot(t.row[0], v), dot(t.row[1], v), dot(t.row[2], v));
}

float3 transformDirection(Transform3x4 t, float3 d) {
    return float3(dot(t.row[0].xyz, d), dot(t.row[1].xyz, d), dot(t.row[2].xyz, d));
}

#else

static_assert(sizeof(Transform3x4) == 48, "Transform3x4 must be 3 tightly packed float4 rows");
static_assert(alignof(Transform3x4) == 4, "scalar layout: Transform3x4 aligns to 4");
static_assert(sizeof(float3) == 12 && alignof(float3) == 4, "float3 must be 12 bytes / align 4 (scalar layout)");
static_assert(sizeof(float4x4) == 64, "float4x4 is 64 bytes");

// Rows of the affine part (the last row, 0 0 0 1, is dropped). glm is column-major: m[column][row].
inline auto toTransform3x4(const glm::mat4& m) -> Transform3x4 {
    Transform3x4 t;
    for (int r = 0; r < 3; ++r) {
        t.row[r] = float4{m[0][r], m[1][r], m[2][r], m[3][r]};
    }
    return t;
}

// CPU mirrors of the Slang helpers.
inline auto transformPoint(const Transform3x4& t, const float3& p) -> float3 {
    const float4 v{p, 1.0F};
    return {glm::dot(t.row[0], v), glm::dot(t.row[1], v), glm::dot(t.row[2], v)};
}

inline auto transformDirection(const Transform3x4& t, const float3& d) -> float3 {
    return {glm::dot(float3{t.row[0]}, d), glm::dot(float3{t.row[1]}, d), glm::dot(float3{t.row[2]}, d)};
}

#endif
