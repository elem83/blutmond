#include "frame/passes/passes.hpp"
#include "render/debug_view.hpp"
#include "view.hpp"

namespace frame::passes {

namespace {

auto filterableColorFormat(const gfx::Format format) -> bool {
    switch (format) {
        case gfx::Format::R8G8B8A8Unorm:
        case gfx::Format::R8G8B8A8Srgb:
        case gfx::Format::B8G8R8A8Unorm:
        case gfx::Format::B8G8R8A8Srgb:
            return true;
        default:
            return false;
    }
}

}  // namespace

void debugViewPass(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings, FrameState& state) {
    (void)scene;
    (void)settings;
    view.debugPass().record(builder.graph(), state.ldr, state.visbuffer, state.depth, state.meshlets,
                            view.cull().meshletInstancesHead(), builder.extent(),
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
        overlayUsages.texture(state.ldr, rg::UsageMode::ReadWrite, gfx::Stage::ColorAttachmentOutput,
                              gfx::Access::ColorAttachmentRead | gfx::Access::ColorAttachmentWrite,
                              gfx::ImageState::ColorAttachment, kColorAll);
        graph.addPass("imgui_overlay", std::move(overlayUsages),
                      [record = builder.runtime().tooling.overlayRecord, ldr = state.ldr](gfx::CommandEncoder& cmd,
                                                                                          const rg::PassContext& ctx) {
                          const gfx::RenderingDesc rendering{
                              .area = {.extent = ctx.extent(ldr)},
                              .colorAttachments = {gfx::RenderingAttachment{.view = ctx.view(ldr),
                                                                            .layout = gfx::ImageState::ColorAttachment}},
                              .colorAttachmentCount = 1};
                          cmd.beginRendering(rendering);
                          record(cmd);
                          cmd.endRendering();
                      },
                      {.sideEffect = true, .neverCull = true});
    }

    rg::PassUsageVisitor blitUsages;
    blitUsages.texture(state.ldr, rg::UsageMode::Read, gfx::Stage::AllTransfer,
                       gfx::Access::TransferRead, gfx::ImageState::TransferSrc, kColorAll);
    blitUsages.texture(state.target, rg::UsageMode::Write, gfx::Stage::AllTransfer,
                       gfx::Access::TransferWrite, gfx::ImageState::TransferDst, kColorAll);
    graph.addPass(
        "blit_to_target", std::move(blitUsages),
        [ldr = state.ldr](gfx::CommandEncoder& c, const rg::PassContext& ctx) {
            const gfx::Image* targetImage = nullptr;
            gfx::Extent2D targetExtent{};
            gfx::Format targetFormat = gfx::Format::Undefined;
            if (const auto* t = ctx.tooling<frame::ToolingRuntime>(); t != nullptr) {
                targetImage = t->targetImage;
                targetExtent = t->targetExtent;
                targetFormat = t->targetFormat;
            }
            const gfx::Extent2D srcExtent = ctx.extent(ldr);
            if (targetImage == nullptr || targetExtent.width == 0 || targetExtent.height == 0) {
                return;
            }
            const bool scaled = srcExtent.width != targetExtent.width || srcExtent.height != targetExtent.height;
            const gfx::ImageBlitRegion region{
                .srcRange = {.aspect = gfx::Aspect::Color, .mipLevelCount = 1, .layerCount = 1},
                .srcOffset = {.x = 0, .y = 0, .z = 0},
                .srcExtent = {.width = srcExtent.width, .height = srcExtent.height, .depth = 1},
                .dstRange = {.aspect = gfx::Aspect::Color, .mipLevelCount = 1, .layerCount = 1},
                .dstOffset = {.x = 0, .y = 0, .z = 0},
                .dstExtent = {.width = targetExtent.width, .height = targetExtent.height, .depth = 1},
            };
            c.blitImage(ctx.image(ldr), gfx::ImageState::TransferSrc, *targetImage, gfx::ImageState::TransferDst,
                        scaled && filterableColorFormat(targetFormat) ? gfx::Filter::Linear : gfx::Filter::Nearest,
                        std::array{region});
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
