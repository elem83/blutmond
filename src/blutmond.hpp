#pragma once

#include <cstdint>

#include "device.hpp"
#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/render_target.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/globals.hpp"
#include "render/shader_system.hpp"
#include "render/volumetric_math.hpp"
#include "renderer.hpp"
#include "scene/bc_cook.hpp"
#include "scene/scene_runtime.hpp"
#include "settings.hpp"
#include "view.hpp"

#include <filesystem>
#include <span>
#include <vector>
#include <volk.h>

struct GLFWwindow;

namespace blutmond {

inline constexpr uint32_t kApiVersion = 1;

using ::kLdrFormat;

using ::allRequiredFeatures;
using ::Bindless;
using ::Context;
using ::ContextConfig;
using ::createContext;  // creating a Context without Device
using ::Device;
using ::Caps;
using ::FrameRing;
using ::missingFeatures;
using ::ScreenResources;

using ::Swapchain;
using ::UploadContext;
using scene::cookTextures;

using ::BlendDesc;
using ::ColorAttachmentDesc;
using ::createComputePipeline;
using ::createFullscreenPipeline;
using ::createMeshPipeline;
using ::createRasterPipeline;
using ::loadShader;
using ::MeshPipelineDesc;
using ::setShaderDir;
using ::shaderDir;

using ::aspectOf;
using ::Buffer;
using ::createBuffer;
using ::createImage;
using ::formatPixelBytes;
using ::Image;
using ::ImageDesc;
using ::MemKind;

using ::SceneLoadSettings;
using ::LoadedTexture2D;
using ::loadTexture2D;
using ::SceneRuntime;
using Scene = SceneRuntime;
using LoadResult = SceneRuntime::LoadResult;
using InstanceAnimationState = SceneRuntime::InstanceAnimationState;
using ::AnimMode;
using ::AnimState;

using ::AutoExposureState;
using ::Camera;
using ::CameraInfo;
using ::CameraPath;
using ::CameraPathBounds;
using ::CameraPose;
using ::DebugViewSettings;
using ::sunColorForElevation;
using ::SunSettings;
using ::sunTanRadius;
using ::View;
using ::FogVolume;
namespace volumetric = ::volumetric;

using ::FrameContext;
using ::imageTarget;
using ::Renderer;
using ::ShaderEffect;
using ::ShaderSystem;
using ::ShaderType;
using ::ShaderFeature;
using ::ShaderUniform;
using ::RendererEnv;
using ::RenderTarget;
using ::swapchainTarget;

using ::RenderSettings;
using Settings = RenderSettings;
auto defaultSettings() -> Settings;
using ::applySceneSettings;
using ::applyViewSettings;

namespace frame = ::frame;
namespace rg = ::rg;
namespace scene = ::scene::runtime;

struct Config {
    GLFWwindow* window = nullptr;                     // null: headless, the engine supplies every target
    gfx::Extent2D extent{.width = 1280, .height = 720};  // initial LDR extent; ignored when `window` is set
    bool validationLayers = false;
    bool disableRayTracing = false;
};

auto makeDeviceSettings(const Config& config) -> Settings;

auto envFor(Device& device) -> RendererEnv;

void registerView(Device& device, Renderer& renderer, View& view);

void resizeView(View& view, std::span<ScreenResources*> resources, gfx::Extent2D extent);

class ViewResources {
   public:
    explicit ViewResources(View& view);

    void add(ScreenResources* resources);
    static void addScreen(void* user, ScreenResources* resources);

    void resize(gfx::Extent2D extent);

    auto resources() -> std::span<ScreenResources*>;

   private:
    View* view_ = nullptr;
    std::vector<ScreenResources*> resources_;
    gfx::Extent2D extent_{};
};

enum class FrameStatus : uint8_t {
    Rendered,
    OutOfDate,
};

auto renderSwapchainFrame(Device& device, Renderer& renderer, View& view, uint64_t frameIndex, float dt,
                          float smoothedFrameMs) -> FrameStatus;

class ImageReadback {
   public:
    explicit ImageReadback(const Context& ctx);
    ImageReadback(const ImageReadback&) = delete;
    auto operator=(const ImageReadback&) -> ImageReadback& = delete;
    ImageReadback(ImageReadback&&) = delete;
    auto operator=(ImageReadback&&) -> ImageReadback& = delete;
    ~ImageReadback();

    auto read(UploadContext& upload, const gfx::Image& image, gfx::ImageState layout, gfx::Extent2D extent,
              gfx::Format format, std::vector<uint8_t>& rgba) -> bool;

   private:
    const Context* ctx_ = nullptr;
    Buffer staging_{};
    bool haveStaging_ = false;
};

auto writePng(const std::filesystem::path& path, gfx::Extent2D extent, std::span<const uint8_t> rgba) -> bool;

}  // namespace blutmond
