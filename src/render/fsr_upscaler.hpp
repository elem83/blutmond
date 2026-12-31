#pragma once

#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/resources.hpp"
#include "settings.hpp"

#include <cstdint>
#include <string>

auto fsrRenderExtent(gfx::Extent2D displayExtent, UpscalerMode mode, FsrQuality quality) -> gfx::Extent2D;

struct FsrUpscalerFrameParams {
    glm::vec2 jitterOffset{};
    glm::vec2 motionVectorScale{1.0F, 1.0F};
    float frameTimeDeltaMs = 16.666F;
    float cameraNear = 0.1F;
    float cameraFar = 1000.0F;
    float cameraFovVertical = 1.04719755F;
    float sharpness = 0.0F;
    bool reset = false;
    UpscalerMode requestedMode = UpscalerMode::Off;
    FsrQuality quality = FsrQuality::Quality;
};

class FsrUpscaler final : public ScreenResources {
   public:
    FsrUpscaler(const Context& ctx, Bindless& bindless, gfx::Extent2D renderExtent, gfx::Extent2D displayExtent,
                UpscalerMode mode, FsrQuality quality);
    FsrUpscaler(frame::CreateMode mode, gfx::Extent2D renderExtent, gfx::Extent2D displayExtent);
    ~FsrUpscaler() override;

    FsrUpscaler(const FsrUpscaler&) = delete;
    auto operator=(const FsrUpscaler&) -> FsrUpscaler& = delete;

    void resize(gfx::Extent2D extent) override;
    void setExtents(gfx::Extent2D renderExtent, gfx::Extent2D displayExtent);

    [[nodiscard]] auto available() const -> bool;
    [[nodiscard]] auto activeMode() const -> UpscalerMode;
    [[nodiscard]] auto activeQuality() const -> FsrQuality { return activeQuality_; }
    [[nodiscard]] auto providerName() const -> const std::string&;
    [[nodiscard]] auto renderExtent() const -> gfx::Extent2D { return renderExtent_; }
    [[nodiscard]] auto displayExtent() const -> gfx::Extent2D { return displayExtent_; }
    [[nodiscard]] auto outputDesc() const -> rg::TextureDesc;
    [[nodiscard]] auto depthR32Desc() const -> rg::TextureDesc;
    [[nodiscard]] auto renderResolution(gfx::Extent2D displayExtent, FsrQuality quality) const -> gfx::Extent2D;

    auto record(rg::RenderGraph& graph, rg::TextureHandle color, rg::TextureHandle depth,
                rg::TextureHandle motionVectors, rg::TextureHandle reactive,
                const FsrUpscalerFrameParams& params) -> rg::TextureHandle;

   private:
    auto loadLibrary() -> bool;
    auto createContext(gfx::Extent2D renderExtent, gfx::Extent2D displayExtent, UpscalerMode mode,
                       FsrQuality quality) -> bool;
    void destroyContext();

    const Context* ctx_ = nullptr;
    Bindless* bindless_ = nullptr;
    gfx::Extent2D renderExtent_{};
    gfx::Extent2D displayExtent_{};
    void* module_ = nullptr;
    void* ffxContext_ = nullptr;
    bool loaded_ = false;
    bool contextValid_ = false;
    UpscalerMode activeMode_ = UpscalerMode::Off;
    FsrQuality activeQuality_ = FsrQuality::Quality;
    std::string providerName_;
    void* funcs_ = nullptr;
    uint64_t fsr4VersionId_ = 0;
    uint64_t fsr3VersionId_ = 0;
    Image output_;
    Pipeline copyDepthPipeline_{};
    uint32_t outputSampled_ = 0;
    uint32_t outputStorage_ = 0;
};
