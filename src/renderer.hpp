#pragma once
#include <cstdint>

#include "frame/cache.hpp"
#include "frame/frame.hpp"
#include "gfx/graph.hpp"
#include "gfx/graph_exec.hpp"
#include "gfx/resources.hpp"
#include "render/exposure.hpp"
#include "render/globals.hpp"
#include "scene/scene_runtime.hpp"
#include "settings.hpp"

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <volk.h>

class Device;
class View;

// Per-frame inputs; the App owns acquire / submit / present.
struct FrameContext {
    uint32_t slot = 0;
    uint64_t frameIndex = 0;
    float dt = 1.0F / 60.0F;
    VkExtent2D extent{};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkImage swapImage = VK_NULL_HANDLE;
    float smoothedFrameMs = 0.0F;
};

class Renderer {
   public:
    Renderer(Device& device, View& view, const RenderSettings& settings);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    auto operator=(const Renderer&) -> Renderer& = delete;
    Renderer(Renderer&&) = delete;
    auto operator=(Renderer&&) -> Renderer& = delete;

    void registerScreenResources();  // after the App registered the View's LDR target
    void configureScene(SceneRuntime& scene, const RenderSettings& settings);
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
    auto frameId() const -> const std::string& {
        return activeFrameId_;
    }
    auto overlayVisible() const -> bool {
        return overlayVisible_;
    }

   private:
    void createGpuTimers();
    void initOverlay();
    void updateOverlay(float smoothedFrameMs);
    void recordOverlayPass(rg::RenderGraph& graph, rg::TextureHandle ldr, const ScreenImage& ldrImage);

    Device* device_ = nullptr;
    View* view_ = nullptr;
    SceneRuntime* scene_ = nullptr;
    const RenderSettings* settings_ = nullptr;
    rg::GraphExecutor rgExecutor_;
    rg::RenderGraph rgGraph_;
    std::string activeFrameId_;
    frame::FrameBuilder frameBuilder_ = nullptr;
    frame::FrameGraphCache cache_;
    frame::FrameKey activeKey_;
    std::shared_ptr<const rg::CompiledGraph> activeGraph_;
    std::array<std::shared_ptr<const rg::CompiledGraph>, kFramesInFlight> slotGraphs_{};
    std::array<bool, kFramesInFlight> slotBusy_{};
    uint32_t framesInFlight_ = 0;
    RenderSettings lastSettings_{};
    VkExtent2D lastExtent_{};
    bool haveLastSettings_ = false;
    uint64_t lastViewFrameIndex_ = UINT64_MAX;

    // Byte/lifetime report of the last compiled frame, printed with the GPU timings.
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
    static void reportAliasPlan(const rg::CompiledGraph& graph);

    bool imguiInited_ = false;
    bool overlayVisible_ = true;
    float smoothedFrameMs_ = 0.0F;

    static constexpr uint32_t kTimestampsPerFrame = 28;
    VkQueryPool timestampPool_ = VK_NULL_HANDLE;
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
    double gpuExposureMs_ = 0.0;
    double gpuTailMs_ = 0.0;
    uint32_t gpuSamples_ = 0;
};
