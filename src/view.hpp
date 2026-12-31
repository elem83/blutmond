#pragma once
#include <cstdint>

#include "frame/fallbacks.hpp"
#include "frame/frame.hpp"
#include "frame/history.hpp"
#include "frame/resources.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/bloom.hpp"
#include "render/cull.hpp"
#include "render/debug_view.hpp"
#include "render/exposure.hpp"
#include "render/fsr_upscaler.hpp"
#include "render/gbuffer.hpp"
#include "render/globals.hpp"
#include "render/gtao.hpp"
#include "render/hiz.hpp"
#include "render/reflection.hpp"
#include "render/shading.hpp"
#include "render/stbn.hpp"
#include "render/taa.hpp"
#include "render/tonemap.hpp"
#include "render/transmittance.hpp"
#include "render/transparent.hpp"
#include "render/volumetrics.hpp"
#include "render/visbuffer.hpp"
#include "scene/camera.hpp"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <volk.h>

struct GLFWwindow;
struct RenderSettings;

inline constexpr gfx::Format kLdrFormat = gfx::Format::R8G8B8A8Unorm;

class ShaderSystem;

class View {
   public:
    View(const Context& ctx, Bindless& bindless, UploadContext& upload, const RenderSettings& settings,
         gfx::Extent2D extent, gfx::Extent2D displayExtent = {});
    View(frame::CreateMode mode, const RenderSettings& settings, gfx::Extent2D extent, gfx::Extent2D displayExtent = {});
    ~View();
    View(const View&) = delete;
    auto operator=(const View&) -> View& = delete;
    View(View&&) = delete;
    auto operator=(View&&) -> View& = delete;

    auto id() const -> uint32_t {
        return id_;
    }

    void afterResize();
    void updateCamera(float dt, float timeSeconds, const RenderSettings& settings, GLFWwindow* window,
                      bool mouseCaptured);
    void applyPoseOverrides(const RenderSettings& settings);
    void setPath(const CameraPathBounds& bounds, const RenderSettings& settings);
    void resetPath();
    void resetHistory();
    void registerPersistentResources();

    auto camera() -> Camera& {
        return camera_;
    }
    auto camera() const -> const Camera& {
        return camera_;
    }
    auto debugView() -> DebugViewSettings& {
        return debugView_;
    }
    auto debugView() const -> const DebugViewSettings& {
        return debugView_;
    }
    auto sun() -> SunSettings& {
        return sun_;
    }
    auto sun() const -> const SunSettings& {
        return sun_;
    }
    auto path() -> std::optional<CameraPath>& {
        return path_;
    }
    auto path() const -> const std::optional<CameraPath>& {
        return path_;
    }
    auto ldr() -> ScreenImage& {
        return *ldr_;
    }
    auto ldr() const -> const ScreenImage& {
        return *ldr_;
    }
    auto ldrState() -> ResourceState& {
        return ldrState_;
    }
    auto extent() const -> gfx::Extent2D {
        return extent_;
    }
    auto displayExtent() const -> gfx::Extent2D {
        return displayExtent_.width > 0 ? displayExtent_ : extent_;
    }
    auto pgiCenter() const -> const std::optional<glm::vec3>& {
        return pgiCenter_;
    }
    void setPgiCenter(std::optional<glm::vec3> center) {
        pgiCenter_ = center;
    }
    auto frozenExposure() const -> const std::optional<float>& {
        return frozenExposure_;
    }
    void setFrozenExposure(std::optional<float> exposure) {
        frozenExposure_ = exposure;
    }
    auto frameDt() const -> float {
        return frameDt_;
    }
    void setFrameDt(float dt) {
        frameDt_ = dt;
    }
    auto frameTime() const -> float {
        return frameTime_;
    }
    void setFrameTime(float time) {
        frameTime_ = time;
    }

    // Per-view frame modules.
    auto visbuffer() -> Visbuffer& {
        return visbuffer_;
    }
    auto hiz() -> Hiz& {
        return hiz_;
    }
    auto cull() -> CullPasses& {
        return cull_;
    }
    auto debugPass() -> DebugView& {
        return debugPass_;
    }
    auto gbuffer() -> Gbuffer& {
        return gbuffer_;
    }
    auto shading() -> Shading& {
        return shading_;
    }
    auto taa() -> Taa& {
        return taa_;
    }
    auto fsr() -> FsrUpscaler& {
        return fsr_;
    }
    auto fsr() const -> const FsrUpscaler& {
        return fsr_;
    }
    auto exposure() -> Exposure& {
        return exposure_;
    }
    auto bloom() -> Bloom& {
        return bloom_;
    }
    auto tonemap() -> Tonemap& {
        return tonemap_;
    }
    auto globals() -> GlobalsRing& {
        return globals_;
    }
    auto gtao() -> Gtao* {
        return gtao_ ? &*gtao_ : nullptr;
    }
    auto gtao() const -> const Gtao* {
        return gtao_ ? &*gtao_ : nullptr;
    }
    auto reflection() -> Reflection* {
        return reflection_ ? &*reflection_ : nullptr;
    }
    auto reflection() const -> const Reflection* {
        return reflection_ ? &*reflection_ : nullptr;
    }
    auto transparent() -> Transparent* {
        return transparent_ ? &*transparent_ : nullptr;
    }
    auto transparent() const -> const Transparent* {
        return transparent_ ? &*transparent_ : nullptr;
    }
    // Coloured sun transmittance; present only with --transparent-shadows.
    auto transmittance() -> Transmittance* {
        return transmittance_ ? &*transmittance_ : nullptr;
    }
    auto volumetrics() -> Volumetrics* {
        return volumetrics_ ? &*volumetrics_ : nullptr;
    }
    auto stbnSlot() const -> uint32_t {
        return stbn_ ? stbn_->slot() : 0U;
    }
    auto fallbacks() -> frame::FrameFallbacks& {
        return fallbacks_;
    }
    auto fallbacks() const -> const frame::FrameFallbacks& {
        return fallbacks_;
    }
    auto emptyInstances() -> Buffer& {
        return emptyInstances_;
    }
    auto emptyInstancesRef() const -> DeviceRef<MeshInstancesHead> {
        return {.slot = emptyInstancesHeadSlot_, .elem = 0};
    }
    auto emptyInstances() const -> const Buffer& {
        return emptyInstances_;
    }
    auto drawCapacity() const -> uint32_t {
        return drawCapacity_;
    }

    auto shaders() -> ShaderSystem&;
    auto shaders() const -> const ShaderSystem&;

    auto runtime() -> frame::FrameRuntime& {
        return runtime_;
    }
    auto runtime() const -> const frame::FrameRuntime& {
        return runtime_;
    }
    auto historyRegistry() -> std::unordered_map<std::string, bool>& {
        return history_;
    }
    auto history(std::string_view name, const rg::TextureDesc& desc) -> frame::HistoryTarget&;
    // Named persistence for the frame builders (frame/resources.hpp, scope view).
    auto resources() -> frame::FrameResources& {
        return resources_;
    }
    auto resources() const -> const frame::FrameResources& {
        return resources_;
    }

    // Consumed by the renderer for jitter / motion vectors / HiZ reprojection.
    CameraInfo prevCameraInfo{};
    glm::mat4 prevViewProjUnjittered{1.0F};
    glm::vec2 prevJitter{0.0F};
    bool havePrevCamera = false;

   private:
    uint32_t id_ = 0;
    std::optional<ScreenImage> ldr_;
    gfx::Extent2D extent_{};
    gfx::Extent2D displayExtent_{};
    ResourceState ldrState_;
    DebugViewSettings debugView_;
    SunSettings sun_;
    Camera camera_;
    std::optional<CameraPath> path_;
    std::optional<CameraPose> driftBase_;
    std::optional<glm::vec3> pgiCenter_;
    std::optional<float> frozenExposure_;
    float frameDt_ = 1.0F / 60.0F;
    float frameTime_ = 0.0F;

    // Declaration order here is construction order: Tonemap needs the LDR image to already exist.
    Visbuffer visbuffer_;
    Hiz hiz_;
    CullPasses cull_;
    DebugView debugPass_;
    Gbuffer gbuffer_;
    Shading shading_;
    Taa taa_;
    FsrUpscaler fsr_;
    Exposure exposure_;
    Bloom bloom_;
    Tonemap tonemap_;
    GlobalsRing globals_;
    std::optional<Gtao> gtao_;
    std::optional<Reflection> reflection_;
    std::optional<Transparent> transparent_;
    std::optional<Transmittance> transmittance_;
    std::optional<Volumetrics> volumetrics_;
    std::optional<Stbn> stbn_;
    frame::FrameFallbacks fallbacks_;
    Buffer emptyInstances_;
    uint32_t emptyInstancesHeadSlot_ = 0xFFFFFFFFU;
    uint32_t drawCapacity_ = 0;

    std::unique_ptr<ShaderSystem> shaders_;
    frame::FrameRuntime runtime_{};
    frame::FrameResources resources_{frame::ResourceScope::View};
    std::unordered_map<std::string, bool> history_;
    std::unordered_map<std::string, frame::HistoryTarget> histories_;
};
