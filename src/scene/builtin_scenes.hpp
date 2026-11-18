#pragma once
// Synthetic/procedural meshes and builtin scenes (cornell/hall) used by the app and scene setup.
#include <cstdint>

#include "scene/gltf_loader.hpp"
#include "scene/meshlets.hpp"

#include <glm/glm.hpp>

auto gridMesh(uint32_t n, float width, float height) -> MeshInput;

// Unit cube, per-face vertices, outward normals, counter-clockwise seen from outside.
auto boxMesh() -> MeshInput;

inline constexpr const char* kBuiltinCornell = "builtin:cornell";
inline constexpr glm::vec3 kCornellCameraPos{0.0F, 1.5F, -0.4F};  // inside the room, looking down -Z (yaw -90 degrees)
auto cornellScene() -> CpuScene;

inline constexpr const char* kBuiltinHall = "builtin:hall";
inline constexpr glm::vec3 kHallMin{0.0F, 0.0F, -3.0F};
inline constexpr glm::vec3 kHallMax{66.0F, 4.0F, 3.0F};
auto hallScene() -> CpuScene;

inline constexpr const char* kBuiltinTintedShadow = "builtin:tinted-shadow";
inline constexpr glm::vec3 kTintedShadowCameraPos{0.0F, 7.0F, 24.0F};  // looking down -Z (yaw -90 degrees), pitch -18
inline constexpr float kTintedShadowCameraPitchDeg = -18.0F;
auto tintedShadowScene() -> CpuScene;

inline constexpr const char* kBuiltinTintStack = "builtin:tint-stack";
inline constexpr glm::vec3 kTintStackCameraPos{0.0F, 4.0F, 14.0F};  // straight-on view (yaw -90), pitch -8
inline constexpr float kTintStackCameraPitchDeg = -8.0F;
inline constexpr float kTintStackCameraYawDeg = -90.0F;
auto tintStackScene() -> CpuScene;
