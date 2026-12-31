#pragma once
#include <cmath>

#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "shared/globals.inl"

#include <algorithm>
#include <array>
#include <glm/glm.hpp>

class GlobalsRing {
   public:
    GlobalsRing(const Context& ctx, Bindless& bindless);
    explicit GlobalsRing(frame::CreateMode mode);

    auto upload(uint32_t frameIndex, const GlobalData& data) -> DeviceRef<GlobalData>;

    auto buffer(uint32_t frameIndex) const -> const Buffer& {
        return buffers_[frameIndex % kFramesInFlight];
    }

   private:
    const Context* ctx_;
    std::array<Buffer, kFramesInFlight> buffers_;
    std::array<uint32_t, kFramesInFlight> slots_{};
};

inline auto sunDirection(float azimuth, float elevation) -> glm::vec3 {
    return {std::cos(elevation) * std::cos(azimuth), std::sin(elevation), std::cos(elevation) * std::sin(azimuth)};
}

inline auto sunColorForElevation(float elevation) -> glm::vec3 {
    const float s = std::clamp(std::sin(elevation), 0.0F, 1.0F);
    const float strength = glm::mix(0.02F, 1.0F, glm::smoothstep(0.0F, 0.15F, s));
    const glm::vec3 low{1.0F, 0.45F, 0.2F};
    const glm::vec3 high{1.0F, 0.95F, 0.85F};
    return 5.0F * strength * glm::mix(low, high, glm::smoothstep(0.0F, 0.45F, s));
}

// The sun / exposure / ambient settings of a frame (GlobalData). Defaults: a high afternoon sun.
struct SunSettings {
    float azimuth = glm::radians(31.0F);
    float elevation = glm::radians(50.0F);
    glm::vec3 color = sunColorForElevation(glm::radians(50.0F));  // irradiance on a perpendicular surface
    float exposure = 1.0F;  // manual exposure compensation on top of the auto exposure (the tonemap applies both)
    float ambient = 1.0F;
    uint32_t shadingFlags = 0;  // SHADE_FLAG_* debug switches (GlobalData::shading_flags)
    bool enableShadows = false;
    uint32_t shadowRays = 0;
    float sunTanRadius = 0.0174551F;  // tan(1 degree)
    uint32_t shadowFilterIterations = 3;
    uint32_t shadowFlags = 0;
    float shadowMaxT = 0.0F;
    float shadowBias = 1.0e-3F;         // world units, see GlobalData::shadow_bias
    DeviceRef<AutoExposureState> exposureState{};  // previous frame's AutoExposureState (render/exposure.hpp), 0 = none
    DeviceRef<PgiData> pgi{};            // this frame's PgiData (render/pgi.hpp, Pgi::prepare), 0 = no probe GI
    DeviceRef<GpuLight> lights{};
    DeviceRef<uint> lightsMask{};
    uint32_t lightCount = 0;
    DeviceRef<RtInstance> rtInstances{};
    uint32_t rtInstanceCount = 0;
    uint32_t stbnSlot = 0;
};

struct TaaFrame {
    bool enabled = false;
    glm::vec2 jitter{0.0F};  // this frame's sample offset from the pixel centre, pixels
    glm::vec2 jitterPrev{0.0F};
    glm::mat4 viewProjUnjittered{1.0F};
    glm::mat4 prevViewProjUnjittered{1.0F};
    float sharpen = 0.0F;
    uint32_t debug = 0;  // TAA_DEBUG_*
};

auto makeGlobalData(const GPUScenePointers& scene, const CameraInfo& camera, const CameraInfo& cameraPrev,
                    uint2 renderSize, uint32_t frameIndex, uint32_t debugView = 0, DeviceRef<Readback> readback = {},
                    const HizInfo& hiz = {}, const SunSettings& sun = {}, const TaaFrame* taa = nullptr,
                    float time = 0.0F, float deltaTime = 1.0F / 60.0F) -> GlobalData;
