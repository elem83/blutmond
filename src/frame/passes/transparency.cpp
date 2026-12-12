#include "frame/passes/passes.hpp"
#include "frame/view_keys.hpp"

#include "render/transparent.hpp"
#include "scene/scene_collection.hpp"
#include "scene/scene_runtime.hpp"
#include "view.hpp"

namespace frame::passes {

void transparencyPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings,
                      FrameState& state) {
    Transparent* transparent = view.transparent();
    if (transparent == nullptr) {
        return;
    }
    const VkExtent2D extent = builder.extent();
    const uint32_t slot = builder.runtime().frameSlot;
    uint32_t drawCount = 0;
    if (scene.collection() != nullptr) {
        drawCount = transparent->prepare(scene.instanceSource(),
                                         view.camera().info(static_cast<float>(extent.width) /
                                                            static_cast<float>(extent.height)),
                                         slot, settings.lodThreshold, static_cast<float>(extent.height));
    }
    auto& runtime = builder.runtime();
    runtime.transparent.globals = state.globals;
    runtime.transparent.drawCount = drawCount;
    runtime.transparent.extent = extent;

    const bool hasTlas = scene.rt() != nullptr && scene.rt()->hasTlas();
    const bool rt = settings.tier == QualityTier::FullRt && hasTlas;
    const bool rtReflection =
        settings.glassReflection && settings.tier != QualityTier::Raster && settings.tier != QualityTier::Ssr && hasTlas;
    state.glassVelocity = {};
    state.glassReactive = {};
    if (settings.taaTransparent) {
        state.glassVelocity = builder.graph().createTexture(rg::TextureDesc{
            .size = rg::SizeSpec::relative(1.0F, 1.0F),
            .format = VK_FORMAT_R16G16_SFLOAT,
            .mipLevels = 1,
            .arrayLayers = 1,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        }, "transparent.velocity");
        state.glassReactive = builder.graph().createTexture(rg::TextureDesc{
            .size = rg::SizeSpec::relative(1.0F, 1.0F),
            .format = VK_FORMAT_R8_UNORM,
            .mipLevels = 1,
            .arrayLayers = 1,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        }, "transparent.reactive");
    }
    TransparentRgInputs in{
        .hdr = state.hdr,
        .depth = state.depth,
        .gbufDepthHalf = state.gbuffer.depthHalf,
        .gbufNormalHalf = state.gbuffer.normalRoughHalf,
        .draws = view.resources().buffer(builder, frame::view_keys::kTransparentDraws),
        .shadowSlot = state.shadeInputs.shadowSlot,
        .shadowScale = state.shadeInputs.shadowScale,
        .csmAddress = state.shadeInputs.csmAddress,
        .csmDepth = state.csmDepth,
        .csmData = state.csmDataBuffer,
        .drawCount = drawCount,
        .hasGlass = scene.caps().hasTransmissive,
        .rtRefraction = rt,
        .rtReflection = rtReflection,
        .reflectionCut = settings.reflectionRoughnessCut,
        .maxTransmissive = settings.maxTransmissiveEvents,
        .thicknessScale = 1.0F,
        .refraction = 1.0F,
        .leakTolerance = settings.leakTolerance,
        .maxDistance = 60.0F,
        .taaTransparent = settings.taaTransparent,
        .glassVelocity = state.glassVelocity,
        .glassReactive = state.glassReactive,
    };
    transparent->record(builder.graph(), in, state.globals, extent);
}

}  // namespace frame::passes
