#pragma once
#include <cstdint>

#include "core/camera_pose.hpp"
#include "shared/globals.inl"

#include <glm/glm.hpp>
#include <optional>

struct GLFWwindow;
struct CpuScene;

class Camera {
   public:
    glm::vec3 position{0.0F, 2.0F, 0.0F};
    float yaw = -1.5707964F;  // -pi/2: looking down -Z
    float pitch = 0.0F;
    float fovY = 1.0471976F;  // 60 degrees, radians
    float nearPlane = 0.1F;
    float moveSpeed = 5.0F;  // world units per second (hold left shift for x4)
    float mouseSensitivity = 0.0025F;

    auto forward() const -> glm::vec3;
    auto pose() const -> CameraPose;
    void setPose(const CameraPose& pose);

    // View, projection (reverse-Z infinite, Vulkan), view_proj, inv_proj, position, near plane and the 5 world-space
    // frustum planes (left, right, bottom, top, near) for the given aspect ratio. `jitterNdc` (TAA, render/taa_math.hpp
    // taaJitterNdc) shifts the projection: proj, view_proj, inv_proj and the frustum planes are all derived from the
    // jittered projection, so culling and rasterisation agree.
    auto info(float aspect, glm::vec2 jitterNdc = {0.0F, 0.0F}) const -> CameraInfo;

    // Mouse look (the cursor must be captured) + WASD on the horizontal plane, Q/E down/up.
    void update(GLFWwindow* window, float dt);

    // Resets the internal mouse state (call when re-capturing the cursor to avoid a jump).
    void resetMouseState();

    // Vulkan clip space, reverse-Z, infinite far (see the conventions above). fovY in radians.
    static auto reverseZInfinite(float fovY, float aspect, float near) -> glm::mat4;

   private:
    double lastMouseX_ = 0.0;
    double lastMouseY_ = 0.0;
    bool firstMouse_ = true;
};

struct CameraPathBounds {
    glm::vec3 min{-15.0F, 0.0F, -6.0F};
    glm::vec3 max{15.0F, 15.0F, 6.0F};
    std::optional<glm::vec3> focus;
};

enum class CameraPathStyle : uint8_t {
    Sweep,  // generic: back and forth along the longer horizontal axis at ~15% of the height
    Hero,   // courtyard fly-through at eye height with the sun-lit floor and the colonnades in view (Intel Sponza
            // proportions)
};

inline constexpr glm::vec3 kSponzaBoundsMin{-16.25F, -1.13F, -9.40F};
inline constexpr glm::vec3 kSponzaBoundsMax{20.00F, 18.76F, 14.36F};

auto heroPathApplies(const CameraPathBounds& bounds) -> bool;
// Hero when it applies, Sweep otherwise.
auto pathStyleFor(const CameraPathBounds& bounds) -> CameraPathStyle;

class CameraPath {
   public:
    explicit CameraPath(const CameraPathBounds& bounds = {}, float periodSeconds = 40.0F,
                        CameraPathStyle style = CameraPathStyle::Sweep);
    auto sample(float t) const -> CameraPose;
    auto period() const -> float {
        return period_;
    }

   private:
    auto sampleSweep(float wrapped) const -> CameraPose;
    auto sampleHero(float wrapped) const -> CameraPose;
    CameraPathBounds bounds_;
    float period_;
    CameraPathStyle style_;
};

auto sceneBounds(const CpuScene& scene) -> std::optional<CameraPathBounds>;
