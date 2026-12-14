#pragma once
// Owns the frame loop; rendering lives in Renderer::renderView.
#include <cstdint>

#include "blutmond.hpp"
#ifdef BLUTMOND_BACKEND_VULKAN
#include "gfx/backend/vulkan/host_device.hpp"
#else
struct HostDevice {};
#endif

#include <array>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class App {
   public:
    explicit App(RenderSettings settings);
    ~App();
    App(const App&) = delete;
    auto operator=(const App&) -> App& = delete;
    App(App&&) = delete;
    auto operator=(App&&) -> App& = delete;

    // Returns the process exit code.
    auto run() -> int;

    // Copies the rendered LDR target into `rgba` (width * height * 4 bytes).
    auto readLdr(const ScreenImage& ldr, std::vector<uint8_t>& rgba) -> bool;
    auto saveScreenshot(const ScreenImage& ldr, const std::filesystem::path& path) -> bool;

   private:
    auto renderFrame() -> bool;
    auto renderOffscreenFrame(const RenderTarget& target) -> bool;
    auto renderAdoptedFrame() -> bool;
    void resizePanel(gfx::Extent2D extent);
    // Flicker measurement (--flicker <dir>).
    auto runFlicker() -> int;
    // False only when an explicitly requested scene cannot be loaded.
    auto loadScene() -> bool;
    void pollDebugViewKeys();
    void onResize();
    void applyScheduledChanges();
    void applyToggle(const std::string& name);
    void applyMutationTestStep();
    void applyAssetTestStep();

    RenderSettings settings_;
    std::optional<HostDevice> host_;
    std::optional<ContextConfig> adopt_;
    Device device_;
    SceneRuntime scene_;
    View view_;
    std::optional<blutmond::ViewResources> viewResources_;
    Renderer renderer_;
    Image adoptedTarget_;  // never read back by the demo
    Image panelTarget_;

    std::array<bool, 10> digitDown_{};
    std::array<bool, 2> bracketDown_{};
    bool escapeDown_ = false;
    bool mouseCaptured_ = true;
    bool f1Down_ = false;
    float smoothedFrameMs_ = 0.0F;
    bool haveFrameMs_ = false;
    std::optional<blutmond::ImageReadback> ldrReadback_;
    uint64_t framesRendered_ = 0;
    bool resized_ = false;
    std::unordered_set<uint32_t> reloadsDone_;
    std::set<std::pair<uint64_t, std::string>> togglesDone_;  // (frame index, name); survives failed acquisitions
    std::unordered_map<std::string, float> toggleOriginal_;
    std::unordered_map<std::string, bool> toggleOn_;
    scene::runtime::AssetHandle assetTestHandle_{};
    bool assetTestLoaded_ = false;
    std::vector<scene::runtime::InstanceHandle> mutationInstances_;
    uint32_t runtimeEpoch_ = 0;
    std::vector<scene::runtime::LightHandle> mutationLights_;
    bool panelResized_ = false;
    bool panelCompileCheckPending_ = false;
    bool panelTestFailed_ = false;
    uint32_t panelCompilesBefore_ = 0;
    uint32_t panelCompilesSettled_ = 0;
};
