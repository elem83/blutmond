#include "frame/passes/passes.hpp"
#include "render/debug_view.hpp"
#include "view.hpp"

namespace frame::passes {

namespace {

auto filterableColorFormat(const VkFormat format) -> bool {
    switch (format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:
            return true;
        default:
            return false;
    }
}

}  // namespace

void debugViewPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)scene;
    (void)settings;
    view.debugPass().record(builder.graph(), state.ldr, state.visbuffer, state.depth, state.meshlets, builder.extent(),
                            state.globals, view.debugView(), state.hiz, state.showHiz ? view.hiz().mipCount() : 0U);
}

void presentPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)view;
    (void)scene;
    (void)settings;
    rg::RenderGraph& graph = builder.graph();
    const ToolingRuntime& tooling = builder.runtime().tooling;

    if (builder.runtime().tooling.overlayRecord != nullptr) {
        rg::PassUsageVisitor overlayUsages;
        overlayUsages.texture(state.ldr, rg::UsageMode::ReadWrite, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kColorAll);
        graph.addPass("imgui_overlay", std::move(overlayUsages),
                      [record = builder.runtime().tooling.overlayRecord, ldr = state.ldr](VkCommandBuffer cmd,
                                                                                          const rg::PassContext& ctx) {
                          const VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                                                                .imageView = ctx.view(ldr),
                                                                .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                                                .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                                                                .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
                          const VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                                                          .renderArea = {.extent = ctx.extent(ldr)},
                                                          .layerCount = 1,
                                                          .colorAttachmentCount = 1,
                                                          .pColorAttachments = &color};
                          vkCmdBeginRendering(cmd, &rendering);
                          record(cmd);
                          vkCmdEndRendering(cmd);
                      },
                      {.sideEffect = true, .neverCull = true});
    }

    rg::PassUsageVisitor blitUsages;
    blitUsages.texture(state.ldr, rg::UsageMode::Read, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                       VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, kColorAll);
    blitUsages.texture(state.target, rg::UsageMode::Write, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, kColorAll);
    graph.addPass(
        "blit_to_target", std::move(blitUsages),
        [ldr = state.ldr](VkCommandBuffer c, const rg::PassContext& ctx) {
            VkImage targetImage = VK_NULL_HANDLE;
            VkExtent2D targetExtent{};
            VkFormat targetFormat = VK_FORMAT_UNDEFINED;
            if (const auto* t = ctx.tooling<frame::ToolingRuntime>(); t != nullptr) {
                targetImage = t->targetImage;
                targetExtent = t->targetExtent;
                targetFormat = t->targetFormat;
            }
            const VkExtent2D srcExtent = ctx.extent(ldr);
            if (targetImage == VK_NULL_HANDLE || targetExtent.width == 0 || targetExtent.height == 0) {
                return;
            }
            const bool scaled = srcExtent.width != targetExtent.width || srcExtent.height != targetExtent.height;
            const VkImageBlit2 region{
                .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
                .srcSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                   .mipLevel = 0,
                                   .baseArrayLayer = 0,
                                   .layerCount = 1},
                .srcOffsets = {{.x = 0, .y = 0, .z = 0},
                               {.x = static_cast<int32_t>(srcExtent.width),
                                .y = static_cast<int32_t>(srcExtent.height),
                                .z = 1}},
                .dstSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                   .mipLevel = 0,
                                   .baseArrayLayer = 0,
                                   .layerCount = 1},
                .dstOffsets = {{.x = 0, .y = 0, .z = 0},
                               {.x = static_cast<int32_t>(targetExtent.width),
                                .y = static_cast<int32_t>(targetExtent.height),
                                .z = 1}},
            };
            const VkBlitImageInfo2 blit{
                .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
                .srcImage = ctx.image(ldr),
                .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .dstImage = targetImage,
                .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .regionCount = 1,
                .pRegions = &region,
                .filter = scaled && filterableColorFormat(targetFormat) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
            };
            vkCmdBlitImage2(c, &blit);
        },
        {.sideEffect = true});

    // Hand the target over in the state its owner expects: presentation for a swapchain image,
    // whatever the host asked for otherwise. Transition only, no work.
    rg::PassUsageVisitor targetUsages;
    targetUsages.texture(state.target, rg::UsageMode::Write, tooling.targetFinalStage, tooling.targetFinalAccess,
                         tooling.targetFinalLayout, kColorAll);
    graph.addPass(tooling.targetPresent ? "present" : "target_final", std::move(targetUsages), rg::RecordFn{},
                  {.sideEffect = true, .neverCull = true});
}

}  // namespace frame::passes
