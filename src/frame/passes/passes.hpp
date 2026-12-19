#pragma once

#include "frame/frame.hpp"
#include "gfx/graph.hpp"
#include "render/cull.hpp"
#include "render/debug_view.hpp"
#include "render/gbuffer.hpp"
#include "render/pgi.hpp"
#include "render/shadow_sun.hpp"
#include "render/shading.hpp"
#include "settings.hpp"

#include <optional>

namespace frame::passes {

inline auto rgTextureDesc(const ImageDesc& desc) -> rg::TextureDesc {
    rg::TextureDesc out;
    out.size = rg::SizeSpec::absolute(desc.extent.width, desc.extent.height);
    out.format = desc.format;
    out.mipLevels = desc.mips;
    out.arrayLayers = desc.layers;
    out.samples = desc.samples;
    out.usage = desc.usage;
    out.aspect = aspectOf(desc.format);
    return out;
}

// Handles and per-frame values shared by the passes of one default frame.
struct FrameState {
    DeviceRef<GlobalData> globals{};
    DeviceRef<MeshInstancesHead> meshInstances{};
    uint32_t meshInstanceCount = 0;
    uint32_t maxMeshletsPerMesh = 0;
    uint32_t frameParity = 0;
    bool taaOn = false;
    bool showHiz = false;
    bool usePgi = false;
    bool useShadowChain = false;
    bool useLightCull = false;

    rg::TextureHandle ldr{};
    rg::TextureHandle target{};
    const gfx::Image* ldrImage = nullptr;
    rg::TextureHandle visbuffer{};
    rg::TextureHandle depth{};
    rg::TextureHandle previousDepth{};
    std::optional<rg::TextureHandle> hiz{};
    rg::BufferHandle hizCounter{};
    rg::BufferHandle meshlets{};
    CullRgBuffers cullBuffers{};

    rg::BufferHandle tlas{};
    rg::BufferHandle tlasScratch{};
    rg::BufferHandle lights{};

    ShadowRgTargets shadowTargets{};
    bool useCsm = false;
    DeviceRef<CsmData> csmData{};
    std::array<rg::TextureHandle, 4> csmDepth{};
    rg::BufferHandle csmDataBuffer{};
    glm::vec3 sunDirection{0.0F, 1.0F, 0.0F};
    glm::mat4 cameraViewProj{1.0F};
    float cameraNear = 0.1F;
    float sceneDistance = 0.0F;
    glm::vec3 sceneMin{};
    glm::vec3 sceneMax{};
    bool hasSceneBounds = false;

    GbufferRgTargets gbuffer{};
    rg::TextureHandle hdr{};
    rg::TextureHandle reflection{};
    frame::HistoryFrame taaHistory{};
    bool taaHistoryImported = false;

    ShadingRgInputs shadeInputs{};
    rg::TextureHandle velocity{};
    rg::TextureHandle glassVelocity{};
    rg::TextureHandle glassReactive{};
    rg::BufferHandle exposureCurrent{};

    rg::TextureHandle bloom{};
    uint32_t bloomSamplerSlot = 0;
    float bloomStrength = 0.0F;
};

void cullPasses(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void geometryPasses(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings,
                    FrameState& state);
void pgiPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void sunShadow(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void transmittancePass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings,
                       FrameState& state);
void gtaoPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void reflectionPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void shadingPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void transparencyPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void volumetricsPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void taaPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void exposurePass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void bloomPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void tonemapPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void debugViewPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);
void presentPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state);

}  // namespace frame::passes
