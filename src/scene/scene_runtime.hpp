#pragma once
// Owns the loaded SceneCollection, RtScene and punctual lights.
#include <cstdint>

#include "frame/frame.hpp"
#include "frame/resources.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"
#include "render/lights.hpp"
#include "render/pgi.hpp"
#include "render/shadow_sun.hpp"
#include "scene/camera.hpp"
#include "scene/rt_scene.hpp"
#include "scene/scene_collection.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <volk.h>

// RenderSettings projects onto this scene-layer subset.
struct RenderSettings;

struct SceneLoadSettings {
    std::string scene;                   // --scene <path | name>
    std::vector<std::string> sceneAdds;  // --scene-add / repeated --scene / "a+b"
    bool sponzaAddons = false;           // --sponza-addons
    uint32_t maxTextureSize = 2048;
    bool noShadows = false;    // --no-shadows: skip the RtScene
    bool buildRt = false;      // build the RtScene even with noShadows (the DEBUG_VIEW_TRACE_PRIMARY raster-match test)
    uint32_t debugLights = 0;  // --debug-lights N
    TransparencyMode transparencyMode = TransparencyMode::LegacyCutout;  // --transparency: load-time routing
};

class SceneRuntime {
   public:
    enum class LoadResult {
        Ok,      // at least one scene loaded
        Empty,   // no scene (default Sponza missing / nothing could be loaded but not explicitly requested)
        Failed,  // an explicitly requested scene could not be loaded
    };

    SceneRuntime(const Context& ctx, Bindless& bindless, UploadContext& upload);
    SceneRuntime(frame::CreateMode mode, frame::SceneFrameCaps caps);
    ~SceneRuntime();
    SceneRuntime(const SceneRuntime&) = delete;
    auto operator=(const SceneRuntime&) -> SceneRuntime& = delete;
    SceneRuntime(SceneRuntime&&) = delete;
    auto operator=(SceneRuntime&&) -> SceneRuntime& = delete;

    // Replaces the current scene set (device must be idle).
    auto load(const SceneLoadSettings& settings) -> LoadResult;

    auto collection() -> SceneCollection* {
        return collection_.get();
    }
    auto collection() const -> const SceneCollection* {
        return collection_.get();
    }
    auto rt() -> RtScene* {
        return rt_.get();
    }
    auto rt() const -> const RtScene* {
        return rt_.get();
    }
    auto lights() -> LightsPool& {
        return *lights_;
    }
    auto pgi() -> Pgi* {
        return pgi_.get();
    }
    auto shadow() -> ShadowSun* {
        return shadow_.get();
    }
    void registerShadowResources();
    void removeShadowResources();
    void registerSceneResources();
    void removeSceneResources();
    void afterResize() {
        registerSceneResources();
    }

    auto resources() -> frame::FrameResources& {
        return resources_;
    }
    auto resources() const -> const frame::FrameResources& {
        return resources_;
    }
    void configureFrame(const RenderSettings& settings, VkExtent2D extent,
                        const std::function<void(ScreenResources*)>& registerScreen);
    auto hasTlas() const -> bool {
        return declareMode_ ? caps_.hasTlas : (rt_ && rt_->hasTlas());
    }
    auto caps() const -> const frame::SceneFrameCaps& {
        return caps_;
    }
    auto declareMode() const -> bool {
        return declareMode_;
    }
    auto bounds() const -> const std::optional<CameraPathBounds>& {
        return bounds_;
    }
    auto label() const -> const std::string& {
        return label_;
    }
    auto counts() const -> SceneCollection::Counts;

   private:
    const Context* ctx_ = nullptr;
    Bindless* bindless_ = nullptr;
    UploadContext* upload_ = nullptr;
    bool declareMode_ = false;
    frame::SceneFrameCaps caps_{};
    std::unique_ptr<SceneCollection> collection_;
    std::unique_ptr<RtScene> rt_;
    std::unique_ptr<LightsPool> lights_;
    std::unique_ptr<Pgi> pgi_;
    std::unique_ptr<ShadowSun> shadow_;
    frame::FrameResources resources_{frame::ResourceScope::Scene};
    std::optional<CameraPathBounds> bounds_;
    std::string label_;
};
