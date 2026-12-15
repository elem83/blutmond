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

DebugView::DebugView(const Context& ctx, Bindless& bindless, gfx::Format colorFormat) : bindless_(&bindless) {
    const ShaderModule module = loadShader(ctx, "debug_view");
    pipeline_ = createFullscreenPipeline(ctx, bindless, module, "vsMain", "fsMain", colorFormat);
}

void DebugView::record(rg::RenderGraph& graph, rg::TextureHandle color, rg::TextureHandle visbuffer,
                       rg::TextureHandle depth, rg::BufferHandle meshlets,
                       DeviceRef<MeshletInstancesHead> meshletHead, gfx::Extent2D extent,
                       DeviceRef<GlobalData> globals, const DebugViewSettings& settings,
                       std::optional<rg::TextureHandle> hiz, uint32_t hizMips) {
    constexpr gfx::Stage kFragment = gfx::Stage::FragmentShader;
    rg::PassUsageVisitor usages;
    usages.texture(color, rg::UsageMode::Write, gfx::Stage::ColorAttachmentOutput,
                   gfx::Access::ColorAttachmentWrite, gfx::ImageState::ColorAttachment, kColorAll);
    usages.texture(visbuffer, rg::UsageMode::Read, kFragment, gfx::Access::ShaderSampledRead,
                   gfx::ImageState::ShaderReadOnly, kColorAll);
    usages.texture(depth, rg::UsageMode::Read, kFragment, gfx::Access::ShaderSampledRead,
                   gfx::ImageState::ShaderReadOnly, kColorAll);
    usages.buffer(meshlets, rg::UsageMode::Read, kFragment, gfx::Access::ShaderStorageRead);
    if (hiz && hizMips > 0) {
        usages.texture(*hiz, rg::UsageMode::Read, kFragment, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly,
                       {.aspect = gfx::Aspect::Color,
                        .baseMipLevel = 0,
                        .mipLevelCount = hizMips,
                        .baseArrayLayer = 0,
                        .layerCount = 1});
    }
    graph.addPass(
        "debug_view", std::move(usages),
        [this, color, visbuffer, depth, meshlets, meshletHead, extent, globals, settings](gfx::CommandEncoder& cmd,
                                                                            const rg::PassContext& ctx) {
            DebugViewPush push{.globals = {globals},
                               .head = meshletHead,
                               .visbuffer_slot = ctx.sampledSlot(visbuffer),
                               .depth_slot = ctx.sampledSlot(depth),
                               .view = settings.view,
                               .hiz_mip = settings.hizMip};
            if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                push.globals = {rt->debugView.globals};
                push.view = rt->debugView.view;
                push.hiz_mip = rt->debugView.hizMip;
            }
            const gfx::RenderingDesc rendering{
                .area = {.offset = {.x = 0, .y = 0}, .extent = extent},
                .colorAttachments = {gfx::RenderingAttachment{.view = ctx.view(color),
                                                              .layout = gfx::ImageState::ColorAttachment,
                                                              .loadOp = gfx::LoadOp::DontCare,
                                                              .storeOp = gfx::StoreOp::Store}},
                .colorAttachmentCount = 1,
            };
            cmd.beginRendering(rendering);
            const gfx::Viewport viewport{.x = 0.0F,
                                      .y = 0.0F,
                                      .width = static_cast<float>(extent.width),
                                      .height = static_cast<float>(extent.height),
                                      .minDepth = 0.0F,
                                      .maxDepth = 1.0F};
            const gfx::Rect2D scissor{.offset = {.x = 0, .y = 0}, .extent = extent};
            cmd.setViewport(viewport);
            cmd.setScissor(scissor);
            cmd.bindPipeline(pipeline_);
            cmd.bindBindless(gfx::BindPoint::Graphics);
            cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
            cmd.draw(3, 1, 0, 0);
            cmd.endRendering();
        });
}
