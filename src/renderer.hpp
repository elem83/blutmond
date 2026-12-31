#pragma once
#include <cstdint>

#include "frame/cache.hpp"
#include "frame/frame.hpp"
#include "gfx/graph.hpp"
#include "gfx/graph_exec.hpp"
#include "gfx/render_target.hpp"
#include "gfx/resources.hpp"
#include "render/globals.hpp"
#include "scene/scene_runtime.hpp"
#include "settings.hpp"

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <volk.h>

class Bindless;
class View;
struct GLFWwindow;

struct RendererEnv {
    const Context* context = nullptr;
    Bindless* bindless = nullptr;
    UploadContext* upload = nullptr;
    GLFWwindow* window = nullptr;
    uint32_t swapchainImages = 2;
    void (*registerScreen)(void* user, ScreenResources* resources) = nullptr;
    void* user = nullptr;
};

// Per-frame inputs; the App owns acquire / submit / present.
struct FrameContext {
    uint32_t slot = 0;
    uint64_t frameIndex = 0;
    float dt = 1.0F / 60.0F;
    gfx::CommandEncoder* encoder = nullptr;
    // where this frame is drawn: a swapchain image, or any image the host owns and keeps.
    RenderTarget target;
    float smoothedFrameMs = 0.0F;

    [[nodiscard]] auto extent() const -> gfx::Extent2D {
        return target.extent;
    }
};

class Renderer {
   public:
    Renderer(const RendererEnv& env, View& view, const RenderSettings& settings);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    auto operator=(const Renderer&) -> Renderer& = delete;
    Renderer(Renderer&&) = delete;
    auto operator=(Renderer&&) -> Renderer& = delete;

    void registerScreenResources(View& view);
    void setFrameBuilder(std::string_view id);
    // must match the View it configures.
    void configureScene(SceneRuntime& scene, const RenderSettings& settings, gfx::Extent2D extent);

    // one view per frame for now.
    void renderView(View& view, const FrameContext& frame);
    void collectGpuTimers(uint32_t slot, uint64_t frameIndex);
    void printGpuTimers() const;
    auto readExposureState(uint64_t frameIndex) -> AutoExposureState;
    void printExposure(uint64_t frameIndex);

    auto pgi() -> Pgi* {
        return scene_ != nullptr ? scene_->pgi() : nullptr;
    }
    auto sun() -> SunSettings&;
    auto hizMipCount() const -> uint32_t;
    auto compileCount() const -> uint32_t {
        return cache_.compileCount();
    }
    void setOverlayVisible(bool visible) {
        overlayVisible_ = visible;
    }
    auto frameId() -> const std::string& {
        return viewState().activeFrameId;
    }
    auto overlayVisible() const -> bool {
        return overlayVisible_;
    }

   private:
    void createGpuTimers();
    void initOverlay();
    void updateOverlay(float smoothedFrameMs);

    const Context* ctx_ = nullptr;
    UploadContext* upload_ = nullptr;
    GLFWwindow* window_ = nullptr;
    uint32_t swapchainImages_ = 2;
    void (*registerScreen_)(void* user, ScreenResources* resources) = nullptr;
    void* screenUser_ = nullptr;
    View* view_ = nullptr;  // primary view: diagnostics (timings, exposure, overlay)
    SceneRuntime* scene_ = nullptr;
    const RenderSettings* settings_ = nullptr;
    rg::GraphExecutor rgExecutor_;
    rg::RenderGraph rgGraph_;
    frame::FrameGraphCache cache_;  // shared; keys carry the view id

    struct ViewState {
        std::string activeFrameId;
        frame::FrameBuilder builder = nullptr;
        frame::FrameKey activeKey{};
        std::shared_ptr<const rg::CompiledGraph> activeGraph;
        std::array<std::shared_ptr<const rg::CompiledGraph>, kFramesInFlight> slotGraphs{};
        std::array<bool, kFramesInFlight> slotBusy{};
        uint32_t framesInFlight = 0;
        RenderSettings lastSettings{};
        gfx::Extent2D lastExtent{};
        bool haveLastSettings = false;
        uint64_t lastFrameIndex = UINT64_MAX;
    };
    auto viewState(const View* primary = nullptr) -> ViewState&;
    void resetViewState(ViewState& state);
    std::vector<std::pair<uint32_t, ViewState>> viewStates_;  // keyed by View::id()
    gfx::Extent2D lastExtent_{};                                 // last rendered extent, for the timing report
    uint64_t lastFrameIndex_ = UINT64_MAX;                    // guards one view per frame
    uint32_t lastViewId_ = 0;

    struct GraphReport {
        uint64_t transientSummed = 0;
        uint64_t transientPeak = 0;
        uint64_t aliasSaved = 0;
        uint64_t aliasPlanTotal = 0;
        uint32_t passesDeclared = 0;
        uint32_t passesExecuted = 0;
        std::vector<std::string> culled;
    };
    GraphReport lastGraphReport_{};
    bool rgDumped_ = false;
    bool frameDumped_ = false;
    bool rgAliasReported_ = false;
    std::string frameBuilderId_;
    static void reportAliasPlan(const rg::CompiledGraph& graph);

    bool imguiInited_ = false;
    bool overlayVisible_ = true;
    float smoothedFrameMs_ = 0.0F;

    static constexpr uint32_t kTimestampsPerFrame = 34;
    gfx::TimestampPool timestampPool_;
    std::array<bool, kFramesInFlight> timestampsPending_{};
    double gpuFrameMs_ = 0.0;
    double gpuShadeMs_ = 0.0;
    double gpuPgiMs_ = 0.0;
    double gpuTaaMs_ = 0.0;
    double gpuReflectionMs_ = 0.0;
    std::array<double, 3> gpuShadowMs_{};
    std::array<double, 3> gpuAoMs_{};
    double gpuBloomMs_ = 0.0;
    double gpuGbufferMs_ = 0.0;
    double gpuGenGbufferMs_ = 0.0;
    std::array<double, 6> gpuSceneMs_{};
    double gpuExposureMs_ = 0.0;
    double gpuTailMs_ = 0.0;
    uint32_t gpuSamples_ = 0;
};
