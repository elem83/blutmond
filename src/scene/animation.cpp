#include "scene/animation.hpp"

#include <algorithm>
#include <cmath>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

namespace {

auto toQuat(const glm::vec4& v) -> glm::quat {
    const float len2 = glm::dot(v, v);
    if (!(len2 > 1e-20F) || !std::isfinite(len2)) {
        return glm::quat{1.0F, 0.0F, 0.0F, 0.0F};
    }
    return glm::normalize(glm::quat{v.w, v.x, v.y, v.z});
}

auto quatToVec4(const glm::quat& q) -> glm::vec4 {
    return {q.x, q.y, q.z, q.w};
}

auto quatExpPure(const glm::quat& u) -> glm::quat {
    const glm::vec3 v{u.x, u.y, u.z};
    const float len = glm::length(v);
    if (!(len > 1e-12F)) {
        return glm::normalize(glm::quat{1.0F + 0.5F * u.w, 0.5F * v.x, 0.5F * v.y, 0.5F * v.z});
    }
    const float s = std::sin(len) / len;
    return glm::quat{std::cos(len), s * v.x, s * v.y, s * v.z};
}

auto squadQuat(const glm::vec4& q0v, const glm::vec4& q1v, const glm::vec4& m0v, const glm::vec4& m1v, float t,
               float dt) -> glm::vec4 {
    const glm::quat q0 = toQuat(q0v);
    const glm::quat q1 = toQuat(q1v);
    const glm::quat m0{m0v.w, m0v.x, m0v.y, m0v.z};
    glm::quat m1{m1v.w, m1v.x, m1v.y, m1v.z};
    glm::quat qb = q1;
    if (glm::dot(q0, qb) < 0.0F) {
        qb = glm::quat{-qb.w, -qb.x, -qb.y, -qb.z};
        m1 = glm::quat{-m1.w, -m1.x, -m1.y, -m1.z};
    }
    const glm::quat a0 = q0 * quatExpPure(glm::conjugate(q0) * m0 * (0.5F * dt));
    const glm::quat a1 = qb * quatExpPure(glm::conjugate(qb) * m1 * (-0.5F * dt));
    const glm::quat inner = glm::slerp(glm::slerp(q0, qb, t), glm::slerp(a0, a1, t), 2.0F * t * (1.0F - t));
    return {inner.x, inner.y, inner.z, inner.w};
}

auto slerpQuat(const glm::vec4& a, const glm::vec4& b, float t) -> glm::vec4 {
    glm::quat qa = toQuat(a);
    glm::quat qb = toQuat(b);
    if (glm::dot(qa, qb) < 0.0F) {
        qb = glm::quat{-qb.w, -qb.x, -qb.y, -qb.z};
    }
    return quatToVec4(glm::slerp(qa, qb, t));
}

auto hermite(const glm::vec4& p0, const glm::vec4& m0, const glm::vec4& p1, const glm::vec4& m1, float t, float dt)
    -> glm::vec4 {
    const float t2 = t * t;
    const float t3 = t2 * t;
    const float h00 = 2.0F * t3 - 3.0F * t2 + 1.0F;
    const float h10 = t3 - 2.0F * t2 + t;
    const float h01 = -2.0F * t3 + 3.0F * t2;
    const float h11 = t3 - t2;
    return h00 * p0 + dt * h10 * m0 + h01 * p1 + dt * h11 * m1;
}

auto mapTime(float time, float duration, AnimMode mode) -> float {
    if (!(duration > 1e-9F) || !std::isfinite(duration)) {
        return 0.0F;
    }
    switch (mode) {
        case AnimMode::Once:
            return std::clamp(time, 0.0F, duration);
        case AnimMode::PingPong: {
            const float period = 2.0F * duration;
            float t = std::fmod(time, period);
            if (t < 0.0F) {
                t += period;
            }
            return t <= duration ? t : period - t;
        }
        case AnimMode::Loop:
        default: {
            float t = std::fmod(time, duration);
            if (t < 0.0F) {
                t += duration;
            }
            return t;
        }
    }
}

auto sampleSampler(const CpuSampler& sampler, AnimPath path, float time) -> glm::vec4 {
    const size_t keys = sampler.times.size();
    if (keys == 0 || sampler.values.empty()) {
        return {0.0F, 0.0F, 0.0F, 1.0F};
    }
    const bool cubic = sampler.interpolation == AnimInterp::CubicSpline;
    const size_t stride = cubic ? 3U : 1U;
    if (sampler.values.size() < keys * stride) {
        return sampler.values[0];
    }
    const auto valueAt = [&](size_t key) -> glm::vec4 { return sampler.values[key * stride + (cubic ? 1U : 0U)]; };
    if (time <= sampler.times.front()) {
        return valueAt(0);
    }
    if (time >= sampler.times.back()) {
        return valueAt(keys - 1);
    }
    const size_t upper = static_cast<size_t>(std::upper_bound(sampler.times.begin(), sampler.times.end(), time) -
                                             sampler.times.begin());
    const size_t k = upper - 1;
    if (sampler.interpolation == AnimInterp::Step) {
        return valueAt(k);
    }
    const float span = sampler.times[k + 1] - sampler.times[k];
    const float t = span > 1e-12F ? (time - sampler.times[k]) / span : 0.0F;
    if (cubic) {
        if (path == AnimPath::Rotation) {
            return squadQuat(sampler.values[k * 3 + 1], sampler.values[(k + 1) * 3 + 1], sampler.values[k * 3 + 2],
                             sampler.values[(k + 1) * 3 + 0], t, span);
        }
        return hermite(sampler.values[k * 3 + 1], sampler.values[k * 3 + 2], sampler.values[(k + 1) * 3 + 1],
                       sampler.values[(k + 1) * 3 + 0], t, span);
    }
    if (path == AnimPath::Rotation) {
        return slerpQuat(valueAt(k), valueAt(k + 1), t);
    }
    return glm::mix(valueAt(k), valueAt(k + 1), t);
}

auto composeLocal(const glm::vec3& translation, const glm::vec4& rotation, const glm::vec3& scale) -> glm::mat4 {
    return glm::translate(glm::mat4{1.0F}, translation) * glm::mat4_cast(toQuat(rotation)) *
           glm::scale(glm::mat4{1.0F}, scale);
}

auto buildWorlds(const CpuScene& scene, PoseSample& pose) -> void {
    pose.worlds.assign(scene.nodes.size(), glm::mat4{1.0F});
    std::vector<char> done(scene.nodes.size(), 0);
    const auto computeWorld = [&](auto&& self, uint32_t index, uint32_t depth) -> glm::mat4 {
        if (done[index] || depth > scene.nodes.size() + 1) {
            return pose.worlds[index];
        }
        const glm::mat4 local = composeLocal(pose.translations[index], pose.rotations[index], pose.scales[index]);
        const int32_t parent = scene.nodes[index].parent;
        glm::mat4 world = local;
        if (parent >= 0 && static_cast<uint32_t>(parent) < scene.nodes.size()) {
            world = self(self, static_cast<uint32_t>(parent), depth + 1) * local;
        }
        pose.worlds[index] = world;
        done[index] = 1;
        return world;
    };
    for (uint32_t i = 0; i < pose.worlds.size(); ++i) {
        (void)computeWorld(computeWorld, i, 0);
    }
}

void bindPoseInto(const CpuScene& scene, PoseSample& pose) {
    pose.rootDelta = glm::mat4{1.0F};
    pose.rootNode = kNoNode;
    pose.translations.resize(scene.nodes.size());
    pose.rotations.resize(scene.nodes.size());
    pose.scales.resize(scene.nodes.size());
    pose.weights.resize(scene.nodes.size());
    for (size_t i = 0; i < scene.nodes.size(); ++i) {
        const CpuNode& node = scene.nodes[i];
        pose.translations[i] = node.translation;
        pose.rotations[i] = node.rotation;
        pose.scales[i] = node.scale;
        pose.weights[i].assign(node.weights.begin(), node.weights.end());
    }
}

auto bindPose(const CpuScene& scene) -> PoseSample {
    PoseSample pose;
    bindPoseInto(scene, pose);
    return pose;
}

auto applyClip(const CpuScene& scene, uint32_t clip, float time, AnimMode mode, PoseSample& pose) -> void {
    if (clip >= scene.animations.size()) {
        return;
    }
    const CpuAnimation& anim = scene.animations[clip];
    const float t = mapTime(time, anim.duration, mode);
    for (const CpuChannel& channel : anim.channels) {
        if (channel.node >= scene.nodes.size() || channel.sampler.times.empty()) {
            continue;
        }
        if (channel.path == AnimPath::Weights) {
            const CpuSampler& sampler = channel.sampler;
            if (sampler.times.empty() || sampler.values.empty()) {
                continue;
            }
            const bool cubic = sampler.interpolation == AnimInterp::CubicSpline;
            const size_t stride = cubic ? 3U : 1U;
            size_t targetCount = pose.weights[channel.node].size();
            if (targetCount == 0) {
                const size_t perKey = sampler.times.size() * stride;
                targetCount = perKey != 0 ? sampler.values.size() / perKey : 0;
            }
            if (targetCount == 0 || sampler.values.size() < sampler.times.size() * stride * targetCount) {
                continue;
            }
            const auto at = [&](size_t key, size_t part, size_t target) -> glm::vec4 {
                return sampler.values[(key * stride + part) * targetCount + target];
            };
            const auto valueAt = [&](size_t key, size_t target) -> glm::vec4 {
                return at(key, cubic ? 1U : 0U, target);
            };
            const size_t keys = sampler.times.size();
            pose.weights[channel.node].resize(targetCount);
            for (size_t target = 0; target < targetCount; ++target) {
                float result = valueAt(0, target).x;
                if (t > sampler.times.front() && t < sampler.times.back()) {
                    const size_t upper = static_cast<size_t>(
                        std::upper_bound(sampler.times.begin(), sampler.times.end(), t) - sampler.times.begin());
                    const size_t k = upper - 1;
                    if (sampler.interpolation == AnimInterp::Step) {
                        result = valueAt(k, target).x;
                    } else {
                        const float span = sampler.times[k + 1] - sampler.times[k];
                        const float frac = span > 1e-12F ? (t - sampler.times[k]) / span : 0.0F;
                        if (cubic) {
                            result = hermite(valueAt(k, target), at(k, 2, target), valueAt(k + 1, target),
                                             at(k + 1, 0, target), frac, span)
                                         .x;
                        } else {
                            result = glm::mix(valueAt(k, target).x, valueAt(k + 1, target).x, frac);
                        }
                    }
                } else if (t >= sampler.times.back()) {
                    result = valueAt(keys - 1, target).x;
                }
                pose.weights[channel.node][target] = result;
            }
            continue;
        }
        const glm::vec4 v = sampleSampler(channel.sampler, channel.path, t);
        switch (channel.path) {
            case AnimPath::Translation:
                pose.translations[channel.node] = {v.x, v.y, v.z};
                break;
            case AnimPath::Rotation:
                pose.rotations[channel.node] = v;
                break;
            case AnimPath::Scale:
                pose.scales[channel.node] = {v.x, v.y, v.z};
                break;
            case AnimPath::Weights:
                break;
        }
    }
}

}

auto animationDuration(const CpuScene& scene, uint32_t clip) -> float {
    if (clip >= scene.animations.size()) {
        return 0.0F;
    }
    return scene.animations[clip].duration;
}

auto sampleBindPose(const CpuScene& scene) -> PoseSample {
    PoseSample pose = bindPose(scene);
    buildWorlds(scene, pose);
    return pose;
}

void samplePoseInto(const CpuScene& scene, const AnimState& state, float time, PoseSample& pose) {
    bindPoseInto(scene, pose);
    const float effective = time * state.speed + state.timeOffset;
    applyClip(scene, state.clip, effective, state.mode, pose);
    if (state.clip2 >= 0 && state.blend > 0.0F) {
        const float w = std::clamp(state.blend, 0.0F, 1.0F);
        if (w >= 1.0F) {
            pose = bindPose(scene);
            applyClip(scene, static_cast<uint32_t>(state.clip2), effective, state.mode, pose);
        } else {
            PoseSample other = bindPose(scene);
            applyClip(scene, static_cast<uint32_t>(state.clip2), effective, state.mode, other);
            for (size_t i = 0; i < pose.translations.size(); ++i) {
                pose.translations[i] = glm::mix(pose.translations[i], other.translations[i], w);
                pose.scales[i] = glm::mix(pose.scales[i], other.scales[i], w);
                pose.rotations[i] = slerpQuat(pose.rotations[i], other.rotations[i], w);
                if (pose.weights[i].size() == other.weights[i].size()) {
                    for (size_t k = 0; k < pose.weights[i].size(); ++k) {
                        pose.weights[i][k] = glm::mix(pose.weights[i][k], other.weights[i][k], w);
                    }
                }
            }
        }
    }
    buildWorlds(scene, pose);
    if (state.rootMotion > 0.0F && !scene.nodes.empty()) {
        uint32_t root = state.rootNode;
        if (root >= scene.nodes.size()) {
            const auto topAncestor = [&](uint32_t node) -> uint32_t {
                uint32_t cur = node;
                uint32_t guard = 0;
                while (scene.nodes[cur].parent >= 0 && guard++ <= scene.nodes.size()) {
                    cur = static_cast<uint32_t>(scene.nodes[cur].parent);
                }
                return cur;
            };
            root = kNoNode;
            const uint32_t clips[2] = {state.clip, state.clip2 >= 0 ? static_cast<uint32_t>(state.clip2) : 0xFFFFFFFFU};
            for (const uint32_t clipIndex : clips) {
                if (clipIndex >= scene.animations.size()) {
                    continue;
                }
                for (const CpuChannel& channel : scene.animations[clipIndex].channels) {
                    if (channel.node < scene.nodes.size()) {
                        root = topAncestor(channel.node);
                        break;
                    }
                }
                if (root != kNoNode) {
                    break;
                }
            }
        }
        if (root != kNoNode && root < scene.nodes.size()) {
            PoseSample bind = bindPose(scene);
            buildWorlds(scene, bind);
            const glm::vec3 deltaT = glm::vec3{pose.worlds[root][3]} - glm::vec3{bind.worlds[root][3]};
            const float amount = std::clamp(state.rootMotion, 0.0F, 1.0F);
            pose.rootDelta = glm::translate(glm::mat4{1.0F}, deltaT * amount);
            pose.rootNode = root;
            pose.translations[root] = bind.translations[root];
            buildWorlds(scene, pose);
        }
    }
}

auto samplePose(const CpuScene& scene, const AnimState& state, float time) -> PoseSample {
    PoseSample pose;
    samplePoseInto(scene, state, time, pose);
    return pose;
}

auto affectedNodes(const CpuScene& scene, uint32_t clip) -> std::vector<uint32_t> {
    std::vector<uint32_t> out;
    if (clip >= scene.animations.size()) {
        return out;
    }
    std::vector<char> seen(scene.nodes.size(), 0);
    std::vector<uint32_t> stack;
    for (const CpuChannel& channel : scene.animations[clip].channels) {
        if (channel.node < scene.nodes.size() && !seen[channel.node]) {
            seen[channel.node] = 1;
            stack.push_back(channel.node);
        }
    }
    while (!stack.empty()) {
        const uint32_t node = stack.back();
        stack.pop_back();
        out.push_back(node);
        for (const uint32_t child : scene.nodes[node].children) {
            if (child < scene.nodes.size() && !seen[child]) {
                seen[child] = 1;
                stack.push_back(child);
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

auto skinMatrices(const CpuScene& scene, const std::vector<glm::mat4>& worlds, uint32_t skinIndex,
                  const glm::mat4& assetWorld) -> std::vector<glm::mat4> {
    std::vector<glm::mat4> out;
    if (skinIndex >= scene.skins.size()) {
        return out;
    }
    const CpuSkin& skin = scene.skins[skinIndex];
    out.reserve(skin.joints.size());
    for (size_t j = 0; j < skin.joints.size(); ++j) {
        const uint32_t joint = skin.joints[j];
        const glm::mat4 jointWorld = joint < worlds.size() ? worlds[joint] : glm::mat4{1.0F};
        const glm::mat4 ibm = j < skin.inverseBindMatrices.size() ? skin.inverseBindMatrices[j] : glm::mat4{1.0F};
        out.push_back(assetWorld * jointWorld * ibm);
    }
    return out;
}
