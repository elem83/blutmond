#include "render/debug_view.hpp"

#include <cassert>

DebugView::DebugView(frame::CreateMode mode) : bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
}

auto debugViewName(uint32_t view) -> std::string_view {
    switch (view) {
        case DEBUG_VIEW_FINAL:
            return "final (shaded)";
        case DEBUG_VIEW_TRIANGLE_ID:
            return "triangle id";
        case DEBUG_VIEW_MESHLET:
            return "meshlet";
        case DEBUG_VIEW_WORLD_NORMAL:
            return "world normal";
        case DEBUG_VIEW_DEPTH:
            return "depth";
        case DEBUG_VIEW_OVERDRAW:
            return "overdraw (reserved)";
        case DEBUG_VIEW_HIZ_MIP:
            return "hiz mip";
        case DEBUG_VIEW_SHADING_NORMAL:
            return "shading normal";
        case DEBUG_VIEW_ALBEDO:
            return "albedo";
        case DEBUG_VIEW_ROUGH_METAL:
            return "roughness / metalness";
        case DEBUG_VIEW_TRACE_PRIMARY:
            return "trace primary (RT)";
        default:
            return "reserved";
    }
}

DebugView::DebugView(const Context& ctx, Bindless& bindless, VkFormat colorFormat) : bindless_(&bindless) {
    const vkw::ShaderModule module = loadShader(ctx, "debug_view");
    pipeline_ = createFullscreenPipeline(ctx, bindless, module.get(), "vsMain", "fsMain", colorFormat);
}

void DebugView::record(rg::RenderGraph& graph, rg::TextureHandle color, rg::TextureHandle visbuffer,
                       rg::TextureHandle depth, rg::BufferHandle meshlets, VkExtent2D extent,
                       VkDeviceAddress globals, const DebugViewSettings& settings,
                       std::optional<rg::TextureHandle> hiz, uint32_t hizMips) {
    constexpr VkPipelineStageFlags2 kFragment = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    rg::PassUsageVisitor usages;
    usages.texture(color, rg::UsageMode::Write, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kColorAll);
    usages.texture(visbuffer, rg::UsageMode::Read, kFragment, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    usages.texture(depth, rg::UsageMode::Read, kFragment, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    usages.buffer(meshlets, rg::UsageMode::Read, kFragment, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    if (hiz && hizMips > 0) {
        usages.texture(*hiz, rg::UsageMode::Read, kFragment, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .baseMipLevel = 0,
                        .levelCount = hizMips,
                        .baseArrayLayer = 0,
                        .layerCount = 1});
    }
    graph.addPass(
        "debug_view", std::move(usages),
        [this, color, visbuffer, depth, meshlets, extent, globals, settings](VkCommandBuffer cmd,
                                                                            const rg::PassContext& ctx) {
            DebugViewPush push{.globals = {globals},
                               .head = {ctx.bufferAddress(meshlets)},
                               .visbuffer_slot = ctx.sampledSlot(visbuffer),
                               .depth_slot = ctx.sampledSlot(depth),
                               .view = settings.view,
                               .hiz_mip = settings.hizMip};
            if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                push.globals = {rt->debugView.globals};
                push.view = rt->debugView.view;
                push.hiz_mip = rt->debugView.hizMip;
            }
            const VkRenderingAttachmentInfo attachment{
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = ctx.view(color),
                .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,  // the fullscreen triangle writes every pixel
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            };
            const VkRenderingInfo rendering{
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = {.offset = {.x = 0, .y = 0}, .extent = extent},
                .layerCount = 1,
                .colorAttachmentCount = 1,
                .pColorAttachments = &attachment,
            };
            vkCmdBeginRendering(cmd, &rendering);
            const VkViewport viewport{.x = 0.0F,
                                      .y = 0.0F,
                                      .width = static_cast<float>(extent.width),
                                      .height = static_cast<float>(extent.height),
                                      .minDepth = 0.0F,
                                      .maxDepth = 1.0F};
            const VkRect2D scissor{.offset = {.x = 0, .y = 0}, .extent = extent};
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.get());
            const VkDescriptorSet set = bindless_->set();
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bindless_->pipelineLayout(), 0, 1, &set, 0,
                                    nullptr);
            vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
        });
}
