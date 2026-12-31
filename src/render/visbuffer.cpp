#include "render/visbuffer.hpp"

#include "render/shader_system.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <print>

using vkw::chk;

auto meshDrawCapacity(const MeshDrawLimits& limits) -> uint32_t {
    if (limits.maxWorkGroupCountX < DRAW_LIST_WIDTH || limits.maxWorkGroupCountY == 0) {
        return 0;
    }
    const uint64_t byRows = static_cast<uint64_t>(limits.maxWorkGroupCountY) * DRAW_LIST_WIDTH;
    const uint64_t byTotal = (static_cast<uint64_t>(limits.maxWorkGroupTotalCount) / DRAW_LIST_WIDTH) * DRAW_LIST_WIDTH;
    return static_cast<uint32_t>(std::min<uint64_t>({MESHLET_INSTANCE_CAPACITY, byRows, byTotal}));
}

auto queryMeshDrawLimits(const Context& ctx) -> MeshDrawLimits {
    const gfx::MeshShaderLimits mesh = gfx::meshShaderLimits(ctx);
    MeshDrawLimits limits{.maxWorkGroupCountX = mesh.maxWorkGroupCount[0],
                          .maxWorkGroupCountY = mesh.maxWorkGroupCount[1],
                          .maxWorkGroupTotalCount = mesh.maxWorkGroupTotalCount};
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::println(
            "mesh shader limits: workgroup count ({}, {}, {}), total {}, size {}, output {} vertices / {} primitives",
            mesh.maxWorkGroupCount[0], mesh.maxWorkGroupCount[1], mesh.maxWorkGroupCount[2],
            mesh.maxWorkGroupTotalCount, mesh.maxWorkGroupSize[0], mesh.maxOutputVertices,
            mesh.maxOutputPrimitives);
        if (mesh.maxOutputVertices < MAX_MESHLET_VERTICES || mesh.maxOutputPrimitives < MAX_MESHLET_TRIANGLES) {
            std::println(stderr, "warning: the device mesh output limits are below the 64 / 64 meshlet size");
        }
    }
    if (limits.maxWorkGroupCountX == 0) {  // Vulkan minimums (spec: 65535 per dimension, 2^22 total)
        limits = {.maxWorkGroupCountX = 65535, .maxWorkGroupCountY = 65535, .maxWorkGroupTotalCount = 1U << 22U};
    }
    return limits;
}

Visbuffer::Visbuffer(frame::CreateMode mode, gfx::Extent2D extent) : ctx_(nullptr), bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
    const gfx::Extent3D size{.width = extent.width, .height = extent.height, .depth = 1};
    for (Image& d : depth) {
        d.desc = {.format = kVisDepthFormat,
                  .extent = size,
                  .usage = gfx::ImageUsage::DepthAttachment | gfx::ImageUsage::Sampled |
                           gfx::ImageUsage::TransferSrc | gfx::ImageUsage::TransferDst};
    }
}

Visbuffer::Visbuffer(const Context& ctx, Bindless& bindless, gfx::Extent2D extent) : ctx_(&ctx), bindless_(&bindless) {
    raster_ = !ctx.features.meshShader;
    const ShaderModule module =
        loadShader(ctx, raster_ ? "draw_visbuffer_raster" : "draw_visbuffer");
    if (raster_) {
        rasterOpaque_ =
            createRasterPipeline(ctx, bindless, module, "vsMain", "fsOpaque", kVisbufferFormat, kVisDepthFormat);
        rasterMasked_ =
            createRasterPipeline(ctx, bindless, module, "vsMain", "fsMasked", kVisbufferFormat, kVisDepthFormat);
    } else {
        const MeshPipelineDesc desc{.colorFormat = kVisbufferFormat, .depthFormat = kVisDepthFormat};
        opaque_ = createMeshPipeline(ctx, bindless, module, "meshMain", "fsOpaque", desc);
        masked_ = createMeshPipeline(ctx, bindless, module, "meshMain", "fsMasked", desc);
    }
    createImages(extent);
}

Visbuffer::~Visbuffer() {
    if (bindless_ != nullptr) {  // declare mode owns no slots
        releaseSlots();
    }
}

auto Visbuffer::visbufferDesc() const -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::relative(1.0F, 1.0F),
        .format = kVisbufferFormat,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = gfx::ImageUsage::ColorAttachment | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
    };
}

void Visbuffer::createImages(gfx::Extent2D extent) {
    const gfx::Extent3D size{.width = extent.width, .height = extent.height, .depth = 1};
    for (Image& d : depth) {
        d = createImage(*ctx_, {.format = kVisDepthFormat,
                                .extent = size,
                                .usage = gfx::ImageUsage::DepthAttachment | gfx::ImageUsage::Sampled |
                                         gfx::ImageUsage::TransferSrc |   // readback in selftests
                                         gfx::ImageUsage::TransferDst});  // clear of a never written previous depth
    }
    for (size_t i = 0; i < depth.size(); ++i) {
        depthSlots_[i] = bindless_->addSampled(depth[i].view).value_or(0);
    }
}

void Visbuffer::releaseSlots() {
    for (const uint32_t slot : depthSlots_) {
        bindless_->remove(slot);
    }
    depthSlots_ = {};
}

void Visbuffer::resize(gfx::Extent2D extent) {
    releaseSlots();
    createImages(extent);
}

void Visbuffer::setVertexShader(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                                const ShaderEffect* effect) {
    if (!module) {
        return;
    }
    const gfx::CullMode cullMode = (effect == nullptr || effect->isTwoSided()) ? gfx::CullMode::None : gfx::CullMode::Back;
    if (raster_) {
        Pipeline opaque = createRasterPipeline(ctx, bindless, module, "vsMain", "fsOpaque", kVisbufferFormat,
                                               kVisDepthFormat, true, {}, cullMode);
        Pipeline masked = createRasterPipeline(ctx, bindless, module, "vsMain", "fsMasked", kVisbufferFormat,
                                               kVisDepthFormat, true, {}, cullMode);
        if (opaque && masked) {
            rasterOpaqueCustom_ = std::move(opaque);
            rasterMaskedCustom_ = std::move(masked);
            vertexEffect_ = effect;
        }
        return;
    }
    const MeshPipelineDesc desc{.colorFormat = kVisbufferFormat, .depthFormat = kVisDepthFormat, .cullMode = cullMode};
    Pipeline opaque = createMeshPipeline(ctx, bindless, module, "meshMain", "fsOpaque", desc);
    Pipeline masked = createMeshPipeline(ctx, bindless, module, "meshMain", "fsMasked", desc);
    if (opaque && masked) {
        opaqueCustom_ = std::move(opaque);
        maskedCustom_ = std::move(masked);
        vertexEffect_ = effect;
    }
}

void Visbuffer::clearVertexShader() {
    opaqueCustom_ = {};
    maskedCustom_ = {};
    rasterOpaqueCustom_ = {};
    rasterMaskedCustom_ = {};
    vertexEffect_ = nullptr;
}

void Visbuffer::setAlphaShader(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                               const ShaderEffect* effect) {
    if (!module) {
        return;
    }
    const gfx::CullMode cullMode = (effect == nullptr || effect->isTwoSided()) ? gfx::CullMode::None : gfx::CullMode::Back;
    if (raster_) {
        Pipeline alpha = createRasterPipeline(ctx, bindless, module, "vsMain", "fsMasked", kVisbufferFormat,
                                              kVisDepthFormat, true, {}, cullMode);
        if (alpha) {
            rasterAlphaCustom_ = std::move(alpha);
            alphaEffect_ = effect;
        }
        return;
    }
    const MeshPipelineDesc desc{.colorFormat = kVisbufferFormat, .depthFormat = kVisDepthFormat, .cullMode = cullMode};
    Pipeline alpha = createMeshPipeline(ctx, bindless, module, "meshMain", "fsMasked", desc);
    if (alpha) {
        alphaCustom_ = std::move(alpha);
        alphaEffect_ = effect;
    }
}

void Visbuffer::clearAlphaShader() {
    alphaCustom_ = {};
    rasterAlphaCustom_ = {};
    alphaEffect_ = nullptr;
}

void Visbuffer::record(rg::RenderGraph& graph, const VisRgResources& res, const CullPasses& cull,
                       DeviceRef<GlobalData> globals, int pass, std::optional<rg::TextureHandle> hiz, uint32_t hizMips) {
    const bool clear = pass == 1;
    const Buffer commands = cull.commandBuffer();
    const DeviceRef<MeshletInstancesHead> head = cull.meshletInstancesHead();
    const gfx::Extent2D size = extent();
    const rg::TextureHandle colorHandle = res.visbuffer;
    const rg::TextureHandle depthHandle = res.currentDepth;
    const uint32_t settings = cull.settings();
    const bool useHiz = pass == 2 && (settings & CULL_SETTING_HIZ) != 0 && hiz.has_value();

    rg::PassUsageVisitor usages;
    usages.texture(res.visbuffer, rg::UsageMode::Write, gfx::Stage::ColorAttachmentOutput,
                   gfx::Access::ColorAttachmentRead | gfx::Access::ColorAttachmentWrite,
                   gfx::ImageState::ColorAttachment, kColorAll);
    usages.texture(res.currentDepth, rg::UsageMode::Write,
                   gfx::Stage::EarlyFragmentTests | gfx::Stage::LateFragmentTests,
                   gfx::Access::DepthStencilAttachmentRead | gfx::Access::DepthStencilAttachmentWrite,
                   gfx::ImageState::DepthAttachment, kDepthAll);
    usages.buffer(res.cull.commands, rg::UsageMode::Read, gfx::Stage::DrawIndirect,
                  gfx::Access::IndirectCommandRead);
    const gfx::Stage geometryStage =
        raster_ ? gfx::Stage::VertexShader : gfx::Stage::MeshShader;
    usages.buffer(res.cull.meshlets, rg::UsageMode::Read, geometryStage | gfx::Stage::FragmentShader,
                  gfx::Access::ShaderStorageRead);
    usages.buffer(res.cull.stats, rg::UsageMode::ReadWrite, geometryStage,
                  gfx::Access::ShaderStorageRead | gfx::Access::ShaderStorageWrite);
    if (useHiz) {
        usages.texture(*hiz, rg::UsageMode::Read, geometryStage,
                       gfx::Access::ShaderSampledRead, gfx::ImageState::ShaderReadOnly,
                       {.aspect = gfx::Aspect::Color,
                        .baseMipLevel = 0,
                        .mipLevelCount = hizMips,
                        .baseArrayLayer = 0,
                        .layerCount = 1});
    }
    graph.addPass(pass == 1 ? "visbuffer" : "visbuffer_pass2", std::move(usages),
                  [this, pass, clear, commands, head, globals, size, colorHandle, depthHandle,
                   settings](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                      const gfx::RenderingDesc rendering{
                          .area = {.offset = {.x = 0, .y = 0}, .extent = size},
                          .colorAttachments =
                              {gfx::RenderingAttachment{
                                  .view = ctx.view(colorHandle),
                                  .layout = gfx::ImageState::ColorAttachment,
                                  .loadOp = clear ? gfx::LoadOp::Clear : gfx::LoadOp::Load,
                                  .clear = gfx::ClearValue::fromUint({INVALID_TRIANGLE_ID, INVALID_TRIANGLE_ID,
                                                                       INVALID_TRIANGLE_ID, INVALID_TRIANGLE_ID})}},
                          .colorAttachmentCount = 1,
                          .depthAttachment =
                              gfx::RenderingAttachment{.view = ctx.view(depthHandle),
                                                       .layout = gfx::ImageState::DepthAttachment,
                                                       .loadOp = clear ? gfx::LoadOp::Clear : gfx::LoadOp::Load,
                                                       .clear = gfx::ClearValue::fromDepthStencil(0.0F, 0)}};
                      cmd.beginRendering(rendering);
                      const gfx::Viewport viewport{.x = 0.0F,
                                                .y = 0.0F,
                                                .width = static_cast<float>(size.width),
                                                .height = static_cast<float>(size.height),
                                                .minDepth = 0.0F,
                                                .maxDepth = 1.0F};
                      const gfx::Rect2D scissor{.offset = {.x = 0, .y = 0}, .extent = size};
                      cmd.setViewport(viewport);
                      cmd.setScissor(scissor);
                      cmd.bindBindless(gfx::BindPoint::Graphics);

                      for (const uint32_t list : {MESHLET_LIST_OPAQUE, MESHLET_LIST_MASKED}) {
                          const bool custom = vertexEffect_ != nullptr;
                          const Pipeline& pipeline =
                              alphaEffect_ != nullptr
                                  ? (raster_ ? rasterAlphaCustom_ : alphaCustom_)
                                  : (raster_ ? (list == MESHLET_LIST_OPAQUE
                                                    ? (custom ? rasterOpaqueCustom_ : rasterOpaque_)
                                                    : (custom ? rasterMaskedCustom_ : rasterMasked_))
                                             : (list == MESHLET_LIST_OPAQUE ? (custom ? opaqueCustom_ : opaque_)
                                                                            : (custom ? maskedCustom_ : masked_)));
                          cmd.bindPipeline(pipeline);
                          VisbufferPush push{.globals = {globals},
                                             .head = {head},
                                             .list = list,
                                             .pass = static_cast<uint>(pass),
                                             .settings = settings,
                                             .pad = 0};
                          if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                              push.globals = {rt->scene.globals};
                              if (rt->scene.meshletInstancesHead) {
                                  push.head = {rt->scene.meshletInstancesHead};
                              }
                              push.settings = rt->scene.cullSettings;
                          }
                          const ShaderEffect* const fx = alphaEffect_ != nullptr ? alphaEffect_ : vertexEffect_;
                          if (fx != nullptr) {
                              push.artist_params_slot = fx->paramSlot();
                              push.artist_params_offset = fx->paramOffsetFloats();
                              push.artist_sampler_slot = fx->artistSamplerSlot();
                          }
                          cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
                          if (raster_) {
                              cmd.drawIndirect(commands, CullPasses::rasterCommandOffset(static_cast<uint32_t>(pass), list), 1, 16);
                          } else {
                              cmd.drawMeshTasksIndirect(commands, CullPasses::commandOffset(static_cast<uint32_t>(pass), list), 1, sizeof(VisbufferDrawCommand));
                          }
                      }
                      cmd.endRendering();
                  });
}

void Visbuffer::recordFrame(rg::RenderGraph& graph, CullPasses& cull, Hiz& hiz, const VisRgResources& res,
                            const CullRgInputs& inputs, DeviceRef<GlobalData> globals, bool clearPreviousDepth,
                            bool finalHiz, const std::function<void(uint32_t)>& stageStamp) {
    const auto stamp = [&](uint32_t idx) {
        if (stageStamp) {
            stageStamp(idx);
        }
    };
    const bool twoPass = (inputs.settings & CULL_SETTING_HIZ) != 0;
    if (!twoPass) {
        CullRgInputs pass1 = inputs;
        pass1.settings &= ~CULL_SETTING_HIZ;
        stamp(0);
        cull.record(graph, res.cull, pass1, 1);
        stamp(1);
        record(graph, res, cull, globals, 1, {}, 0);
        stamp(2);
    } else {
        const gfx::Extent2D size = extent();
        if (clearPreviousDepth) {
            rg::PassUsageVisitor usages;
            usages.texture(res.previousDepth, rg::UsageMode::Write, gfx::Stage::AllTransfer,
                           gfx::Access::TransferWrite, gfx::ImageState::TransferDst, kDepthAll);
            const rg::TextureHandle previousDepth = res.previousDepth;
            graph.addPass("clear_previous_depth", std::move(usages),
                          [previousDepth](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                              const gfx::SubresourceRange range{.aspect = gfx::Aspect::Depth,
                                                                  .baseMipLevel = 0,
                                                                  .mipLevelCount = 1,
                                                                  .baseArrayLayer = 0,
                                                                  .layerCount = 1};
                              cmd.clearDepthStencilImage(ctx.image(previousDepth), gfx::ImageState::TransferDst, 0.0F,
                                                         0, std::array{range});
                          });
        }
        hiz.record(graph, *res.hiz, res.hizCounter, res.previousDepth, size, "hiz_previous_depth");
        stamp(0);
        cull.record(graph, res.cull, inputs, 1);
        stamp(1);
        record(graph, res, cull, globals, 1, res.hiz, inputs.hizMips);
        stamp(2);
        hiz.record(graph, *res.hiz, res.hizCounter, res.currentDepth, size, "hiz_pass1_depth");
        stamp(3);
        cull.record(graph, res.cull, inputs, 2);
        stamp(4);
        record(graph, res, cull, globals, 2, res.hiz, inputs.hizMips);
        stamp(5);
    }
    if (finalHiz) {
        hiz.record(graph, *res.hiz, res.hizCounter, res.currentDepth, extent(), "hiz_final_depth");
    }
}
