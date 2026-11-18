#include "scene/camera.hpp"

#include <cmath>

#include "render/taa_math.hpp"
#include "scene/gltf_loader.hpp"

#include <GLFW/glfw3.h>
#include <algorithm>
#include <glm/gtc/matrix_transform.hpp>
#include <numbers>
#include <volk.h>

namespace {

constexpr float kPi = std::numbers::pi_v<float>;
constexpr float kMaxPitch = (kPi * 0.5F) - (kPi / 180.0F);

// Row `i` of a glm (column-major) matrix.
auto row(const glm::mat4& m, int i) -> glm::vec4 {
    return {m[0][i], m[1][i], m[2][i], m[3][i]};
}

auto normalizedPlane(const glm::vec4& p) -> glm::vec4 {
    return p / glm::length(glm::vec3{p});
}

}  // namespace

auto Camera::forward() const -> glm::vec3 {
    return {std::cos(pitch) * std::cos(yaw), std::sin(pitch), std::cos(pitch) * std::sin(yaw)};
}

auto Camera::pose() const -> CameraPose {
    return {.position = position, .yaw = yaw, .pitch = pitch};
}

void Camera::setPose(const CameraPose& p) {
    position = p.position;
    yaw = p.yaw;
    pitch = std::clamp(p.pitch, -kMaxPitch, kMaxPitch);
}

auto Camera::reverseZInfinite(float fovY, float aspect, float near) -> glm::mat4 {
    const float f = 1.0F / std::tan(fovY * 0.5F);
    glm::mat4 m{0.0F};  // glm: m[column][row]
    m[0][0] = f / aspect;
    m[1][1] = -f;     // Vulkan: NDC y points down
    m[2][3] = -1.0F;  // clip.w = -z_view
    m[3][2] = near;   // clip.z = near, so depth = near / -z_view
    return m;
}

auto Camera::info(float aspect, glm::vec2 jitterNdc) const -> CameraInfo {
    CameraInfo out{};
    out.view = glm::lookAt(position, position + forward(), glm::vec3{0.0F, 1.0F, 0.0F});
    out.proj = jitterProjection(reverseZInfinite(fovY, aspect, nearPlane), jitterNdc);
    out.view_proj = out.proj * out.view;
    out.inv_proj = glm::inverse(out.proj);
    out.position = position;
    out.near_plane = nearPlane;

    const glm::vec4 r0 = row(out.view_proj, 0);
    const glm::vec4 r1 = row(out.view_proj, 1);
    const glm::vec4 r2 = row(out.view_proj, 2);
    const glm::vec4 r3 = row(out.view_proj, 3);
    out.frustum_planes[0] = normalizedPlane(r3 + r0);  // left
    out.frustum_planes[1] = normalizedPlane(r3 - r0);  // right
    out.frustum_planes[2] = normalizedPlane(r3 - r1);  // bottom
    out.frustum_planes[3] = normalizedPlane(r3 + r1);  // top
    out.frustum_planes[4] = normalizedPlane(r3 - r2);  // near
    return out;
}

void Camera::update(GLFWwindow* window, float dt) {
    double mouseX = 0.0;
    double mouseY = 0.0;
    glfwGetCursorPos(window, &mouseX, &mouseY);
    if (firstMouse_) {
        lastMouseX_ = mouseX;
        lastMouseY_ = mouseY;
        firstMouse_ = false;
    }
    const auto dx = static_cast<float>(mouseX - lastMouseX_);
    const auto dy = static_cast<float>(mouseY - lastMouseY_);
    lastMouseX_ = mouseX;
    lastMouseY_ = mouseY;

    yaw += dx * mouseSensitivity;
    pitch = std::clamp(pitch - (dy * mouseSensitivity), -kMaxPitch, kMaxPitch);  // mouse down looks down

    const glm::vec3 fwd = forward();
    const glm::vec3 flatForward = glm::normalize(glm::vec3{fwd.x, 0.0F, fwd.z});
    const glm::vec3 right = glm::normalize(glm::cross(flatForward, glm::vec3{0.0F, 1.0F, 0.0F}));
    const bool fast = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS;
    const float step = moveSpeed * (fast ? 4.0F : 1.0F) * dt;
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) {
        position += flatForward * step;
    }
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) {
        position -= flatForward * step;
    }
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
        position += right * step;
    }
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
        position -= right * step;
    }
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) {
        position.y += step;
    }
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) {
        position.y -= step;
    }
}

void Camera::resetMouseState() {
    firstMouse_ = true;
}

auto heroPathApplies(const CameraPathBounds& bounds) -> bool {
    const glm::vec3 size = bounds.max - bounds.min;
    const glm::vec3 reference = kSponzaBoundsMax - kSponzaBoundsMin;
    for (int axis = 0; axis < 3; ++axis) {
        const float ratio = size[axis] / reference[axis];
        if (ratio <= 0.6F || ratio >= 1.4F) {
            return false;
        }
    }
    return true;
}

auto pathStyleFor(const CameraPathBounds& bounds) -> CameraPathStyle {
    return heroPathApplies(bounds) ? CameraPathStyle::Hero : CameraPathStyle::Sweep;
}

CameraPath::CameraPath(const CameraPathBounds& bounds, float periodSeconds, CameraPathStyle style)
    : bounds_(bounds), period_(std::max(periodSeconds, 1.0F)), style_(style) {}

auto CameraPath::sample(float t) const -> CameraPose {
    float wrapped = std::fmod(t, period_);
    if (wrapped < 0.0F) {
        wrapped += period_;
    }
    return style_ == CameraPathStyle::Hero ? sampleHero(wrapped) : sampleSweep(wrapped);
}

auto CameraPath::sampleHero(float wrapped) const -> CameraPose {
    const float a = 2.0F * kPi * wrapped / period_;
    const glm::vec3 size = bounds_.max - bounds_.min;
    const glm::vec3 centre = bounds_.focus.value_or((bounds_.min + bounds_.max) * 0.5F);
    const float scale = size.y / (kSponzaBoundsMax.y - kSponzaBoundsMin.y);  // 1 at Sponza's size
    const bool alongX = size.x >= size.z;
    const float length = alongX ? size.x : size.z;
    const float start = alongX ? bounds_.min.x : bounds_.min.z;
    const float along = start + (0.40F * length) - (0.26F * length * std::cos(a));  // a = 0: the near end of the nave
    const float across = (alongX ? centre.z : centre.x) + (0.045F * (alongX ? size.z : size.x) * std::sin(a));
    const float eye = bounds_.min.y + (0.057F * size.y) + (1.7F * scale);

    CameraPose pose;
    pose.position = alongX ? glm::vec3{along, eye, across} : glm::vec3{across, eye, along};
    pose.yaw = (alongX ? 0.0F : 0.5F * kPi) - std::sin(a);
    pose.pitch = 0.06F + (0.10F * std::sin(2.0F * a));
    return pose;
}

auto CameraPath::sampleSweep(float wrapped) const -> CameraPose {
    const float a = 2.0F * kPi * wrapped / period_;

    const glm::vec3 half = (bounds_.max - bounds_.min) * 0.5F;
    const glm::vec3 centre =
        glm::clamp(bounds_.focus.value_or((bounds_.min + bounds_.max) * 0.5F), bounds_.min, bounds_.max);
    const float height = bounds_.max.y - bounds_.min.y;
    const bool alongX = half.x >= half.z;  // travel along the longer horizontal axis, look down it

    const float lo = alongX ? centre.x - bounds_.min.x : centre.z - bounds_.min.z;
    const float hi = alongX ? bounds_.max.x - centre.x : bounds_.max.z - centre.z;
    const float sweep = 0.7F * std::min(lo, hi);
    const float lateralRoom = alongX ? std::min(centre.z - bounds_.min.z, bounds_.max.z - centre.z)
                                     : std::min(centre.x - bounds_.min.x, bounds_.max.x - centre.x);
    const float along = sweep * std::sin(a);
    const float lateral = std::min(0.08F * (alongX ? half.z : half.x), 0.7F * lateralRoom) * std::sin(2.0F * a);

    CameraPose pose;
    const float y = bounds_.min.y + (0.15F * height) + (0.03F * height * std::sin(3.0F * a));
    pose.position = alongX ? glm::vec3{centre.x + along, y, centre.z + lateral}
                           : glm::vec3{centre.x + lateral, y, centre.z + along};
    pose.yaw = (alongX ? 0.0F : 0.5F * kPi) + (0.35F * std::sin(3.0F * a));
    pose.pitch = 0.05F + (0.08F * std::sin(2.0F * a));
    return pose;
}

auto sceneBounds(const CpuScene& scene) -> std::optional<CameraPathBounds> {
    std::vector<std::optional<std::pair<glm::vec3, glm::vec3>>> local(scene.meshGroups.size());
    auto localBounds = [&](uint32_t group) -> const std::optional<std::pair<glm::vec3, glm::vec3>>& {
        auto& cached = local[group];
        if (!cached) {
            const auto& positions = scene.meshGroups[group].mesh.positions;
            if (!positions.empty()) {
                glm::vec3 lo = positions.front();
                glm::vec3 hi = lo;
                for (const glm::vec3& p : positions) {
                    lo = glm::min(lo, p);
                    hi = glm::max(hi, p);
                }
                cached = std::pair{lo, hi};
            }
        }
        return cached;
    };

    std::optional<CameraPathBounds> out;
    std::vector<glm::vec3> centres;  // world-space box centre of every entity
    for (const CpuEntity& entity : scene.entities) {
        if (entity.meshGroupIndex >= scene.meshGroups.size()) {
            continue;
        }
        const auto& box = localBounds(entity.meshGroupIndex);
        if (!box) {
            continue;
        }
        glm::vec3 entityLo{};
        glm::vec3 entityHi{};
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 p{(corner & 1) != 0 ? box->second.x : box->first.x,
                              (corner & 2) != 0 ? box->second.y : box->first.y,
                              (corner & 4) != 0 ? box->second.z : box->first.z};
            const glm::vec3 w = glm::vec3{entity.world * glm::vec4{p, 1.0F}};
            entityLo = corner == 0 ? w : glm::min(entityLo, w);
            entityHi = corner == 0 ? w : glm::max(entityHi, w);
            if (!out) {
                out = CameraPathBounds{.min = w, .max = w};
            } else {
                out->min = glm::min(out->min, w);
                out->max = glm::max(out->max, w);
            }
        }
        centres.push_back((entityLo + entityHi) * 0.5F);
    }
    if (out && !centres.empty()) {
        glm::vec3 median{};
        for (int axis = 0; axis < 3; ++axis) {
            const auto mid = centres.begin() + static_cast<std::ptrdiff_t>(centres.size() / 2);
            std::nth_element(centres.begin(), mid, centres.end(),
                             [axis](const glm::vec3& l, const glm::vec3& r) { return l[axis] < r[axis]; });
            median[axis] = (*mid)[axis];
        }
        out->focus = median;
    }
    return out;
}
