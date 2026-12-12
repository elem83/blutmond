#pragma once
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "scene/gltf_loader.hpp"

enum class AnimMode : uint8_t { Loop, Once, PingPong };

struct AnimState {
    uint32_t clip = 0;
    int32_t clip2 = -1;
    float blend = 0.0F;
    float timeOffset = 0.0F;
    float speed = 1.0F;
    AnimMode mode = AnimMode::Loop;
    float rootMotion = 0.0F;
    uint32_t rootNode = kNoNode;
};

struct PoseSample {
    std::vector<glm::vec3> translations;
    std::vector<glm::vec4> rotations;
    std::vector<glm::vec3> scales;
    std::vector<std::vector<float>> weights;
    std::vector<glm::mat4> worlds;
    glm::mat4 rootDelta{1.0F};
    uint32_t rootNode = kNoNode;
    void clearPose() {
        translations.clear();
        rotations.clear();
        scales.clear();
        weights.clear();
        worlds.clear();
        rootDelta = glm::mat4{1.0F};
        rootNode = kNoNode;
    }
};

auto animationDuration(const CpuScene& scene, uint32_t clip) -> float;
auto samplePose(const CpuScene& scene, const AnimState& state, float time) -> PoseSample;
void samplePoseInto(const CpuScene& scene, const AnimState& state, float time, PoseSample& out);
auto sampleBindPose(const CpuScene& scene) -> PoseSample;
auto affectedNodes(const CpuScene& scene, uint32_t clip) -> std::vector<uint32_t>;
auto skinMatrices(const CpuScene& scene, const std::vector<glm::mat4>& worlds, uint32_t skinIndex,
                  const glm::mat4& assetWorld) -> std::vector<glm::mat4>;
