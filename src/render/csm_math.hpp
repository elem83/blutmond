#pragma once
#include "scene/camera.hpp"
#include "shared/csm.inl"

#include <algorithm>
#include <array>
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <numeric>
#include <tuple>

inline constexpr float kCsmMinNear = 0.1F;
inline constexpr float kCsmLambda = 0.7F;

struct CsmFitParams {
    glm::vec3 sunDirection{};
    float maxDistance = 0.0F;
    uint32_t cascadeCount = 4;
    uint32_t size = 2048;
    float nearPlane = 0.1F;
    float farPlane = 1000.0F;
    bool hard = false;
    glm::vec3 sceneMin{};
    glm::vec3 sceneMax{};
    bool hasSceneBounds = false;
};

struct CsmFitResult {
    CsmData data{};
    std::array<float, CSM_MAX_CASCADES> splits{};
};

inline auto normalizeCsmPlane(const glm::vec4& p) -> glm::vec4 {
    const float len = glm::length(glm::vec3{p});
    return len > 0.0F ? p / len : p;
}

inline auto csmReverseZOrtho(float left, float right, float bottom, float top, float nearD, float farD) -> glm::mat4 {
    const float w = right - left;
    const float h = top - bottom;
    const float d = farD - nearD;
    glm::mat4 m{0.0F};
    m[0][0] = 2.0F / w;
    m[1][1] = 2.0F / h;
    m[2][2] = 1.0F / d;
    m[3][0] = -(right + left) / w;
    m[3][1] = -(top + bottom) / h;
    m[3][2] = farD / d;
    m[3][3] = 1.0F;
    return m;
}

inline auto fitCsmCascades(const CameraInfo& camera, const CsmFitParams& params) -> CsmFitResult {
    CsmFitResult result{};
    const uint32_t count = std::clamp(params.cascadeCount, 1U, CSM_MAX_CASCADES);
    result.data.cascade_count = count;
    result.data.flags = params.hard ? CSM_FLAG_HARD : 0U;
    const float nearP = params.nearPlane > 0.0F ? params.nearPlane : kCsmMinNear;
    float farP = params.farPlane > nearP ? params.farPlane : nearP * 100.0F;
    if (!(farP < 1.0e8F)) {
        farP = nearP * 1000.0F;
    }
    const float maxDist = params.maxDistance > 0.0F ? params.maxDistance : farP;
    std::array<float, CSM_MAX_CASCADES> splits{};
    if (count == 1) {
        splits[0] = maxDist;
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            const float t = static_cast<float>(i + 1) / static_cast<float>(count);
            const float uniform = nearP + (maxDist - nearP) * t;
            const float logS = nearP * std::pow(maxDist / nearP, t);
            splits[i] = kCsmLambda * logS + (1.0F - kCsmLambda) * uniform;
        }
    }
    result.data.splits = glm::vec4{count > 0 ? splits[0] : 0.0F, count > 1 ? splits[1] : 0.0F,
                                   count > 2 ? splits[2] : 0.0F, count > 3 ? splits[3] : 0.0F};
    result.splits = splits;
    glm::vec3 lightDir = -params.sunDirection;
    if (glm::length(lightDir) < 1.0e-6F) {
        lightDir = glm::vec3{0.3F, -1.0F, 0.2F};
    }
    lightDir = glm::normalize(lightDir);
    const glm::mat4 invVP = glm::inverse(camera.view_proj);
    std::array<glm::vec3, 8> sceneCorners{};
    if (params.hasSceneBounds) {
        size_t s = 0;
        for (int i = 0; i < 8; ++i) {
            sceneCorners[s++] = glm::vec3{(i & 1) ? params.sceneMax.x : params.sceneMin.x,
                                           (i & 2) ? params.sceneMax.y : params.sceneMin.y,
                                           (i & 4) ? params.sceneMax.z : params.sceneMin.z};
        }
    }
    float prev = nearP;
    for (uint32_t c = 0; c < count; ++c) {
        const float splitFar = splits[c];
        std::array<glm::vec3, 8> corners{};
        const float dists[2] = {std::max(prev, nearP), splitFar};
        size_t idx = 0;
        for (int zi = 0; zi < 2; ++zi) {
            const float dist = dists[zi];
            const float zn = nearP / std::max(dist, nearP);
            for (int i = 0; i < 4; ++i) {
                const float x = (i & 1) ? 1.0F : -1.0F;
                const float y = (i & 2) ? 1.0F : -1.0F;
                const glm::vec4 clip{x, y, zn, 1.0F};
                const glm::vec4 w = invVP * clip;
                corners[idx++] = glm::vec3{w.x / w.w, w.y / w.w, w.z / w.w};
            }
        }
        const glm::vec3 center = std::accumulate(corners.begin(), corners.end(), glm::vec3{0.0F}) / 8.0F;
        float radius = 0.0F;
        for (const glm::vec3& p : corners) {
            radius = std::max(radius, glm::length(p - center));
        }
        radius += 1.0F;
        const glm::vec3 absLight = glm::abs(lightDir);
        glm::vec3 upHint{0.0F, 1.0F, 0.0F};
        if (absLight.y <= absLight.x && absLight.y <= absLight.z) {
            upHint = glm::vec3{0.0F, 1.0F, 0.0F};
        } else if (absLight.x <= absLight.z) {
            upHint = glm::vec3{1.0F, 0.0F, 0.0F};
        } else {
            upHint = glm::vec3{0.0F, 0.0F, 1.0F};
        }
        const glm::vec3 right = glm::normalize(glm::cross(upHint, lightDir));
        const glm::vec3 up = glm::cross(lightDir, right);
        const float texelWorld = (2.0F * radius) / static_cast<float>(std::max(params.size, 1U));
        glm::vec3 snappedCenter = center;
        {
            const float cx = glm::dot(center, right);
            const float cy = glm::dot(center, up);
            const float sx = std::round(cx / texelWorld) * texelWorld;
            const float sy = std::round(cy / texelWorld) * texelWorld;
            snappedCenter = center + right * (sx - cx) + up * (sy - cy);
        }
        float eyeDistance = radius;
        if (params.hasSceneBounds) {
            float minDot = 1.0e30F;
            for (const glm::vec3& p : sceneCorners) {
                minDot = std::min(minDot, glm::dot(p, lightDir));
            }
            const float toFront = glm::dot(snappedCenter, lightDir) - minDot + 1.0F;
            eyeDistance = std::max(eyeDistance, toFront);
        }
        const glm::mat4 view = glm::lookAt(snappedCenter - lightDir * eyeDistance, snappedCenter, up);
        float minZ = 1.0e30F;
        float maxZ = -1.0e30F;
        if (params.hasSceneBounds) {
            for (const glm::vec3& p : sceneCorners) {
                const glm::vec4 v = view * glm::vec4{p, 1.0F};
                minZ = std::min(minZ, v.z);
                maxZ = std::max(maxZ, v.z);
            }
        } else {
            for (const glm::vec3& p : corners) {
                const glm::vec4 v = view * glm::vec4{p, 1.0F};
                minZ = std::min(minZ, v.z);
                maxZ = std::max(maxZ, v.z);
            }
        }
        const float nearD = std::max(0.01F, -maxZ);
        const float farMargin = params.hasSceneBounds ? 1.0F : radius;
        const float farD = std::max(nearD + 0.01F, -minZ + farMargin);
        const glm::mat4 proj = csmReverseZOrtho(-radius, radius, -radius, radius, nearD, farD);
        const glm::mat4 vp = proj * view;
        CsmCascade cascade{};
        cascade.view_proj = vp;
        cascade.inv_view_proj = glm::inverse(vp);
        cascade.texel_world = texelWorld;
        cascade.split_far = splitFar;
        const glm::vec4 r0{vp[0][0], vp[1][0], vp[2][0], vp[3][0]};
        const glm::vec4 r1{vp[0][1], vp[1][1], vp[2][1], vp[3][1]};
        const glm::vec4 r2{vp[0][2], vp[1][2], vp[2][2], vp[3][2]};
        const glm::vec4 r3{vp[0][3], vp[1][3], vp[2][3], vp[3][3]};
        cascade.planes[0] = normalizeCsmPlane(r3 + r0);
        cascade.planes[1] = normalizeCsmPlane(r3 - r0);
        cascade.planes[2] = normalizeCsmPlane(r3 + r1);
        cascade.planes[3] = normalizeCsmPlane(r3 - r1);
        cascade.planes[4] = normalizeCsmPlane(r2);
        cascade.planes[5] = normalizeCsmPlane(r3 - r2);
        result.data.cascades[c] = cascade;
        prev = splitFar;
    }
    return result;
}
