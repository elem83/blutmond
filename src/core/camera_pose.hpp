#pragma once
// Pure camera pose data shared by the scene camera and flicker script.
#include <glm/glm.hpp>

struct CameraPose {
    glm::vec3 position{0.0F};
    float yaw = 0.0F;    // radians; forward.xz = (cos yaw, sin yaw), so yaw = -pi/2 looks down -Z
    float pitch = 0.0F;  // radians, positive looks up
};
