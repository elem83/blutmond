#include "render/visbuffer.hpp"

#include <algorithm>
#include <cassert>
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
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &mesh};
    vkGetPhysicalDeviceProperties2(ctx.phys, &props);
    MeshDrawLimits limits{.maxWorkGroupCountX = mesh.maxMeshWorkGroupCount[0],
                          .maxWorkGroupCountY = mesh.maxMeshWorkGroupCount[1],
                          .maxWorkGroupTotalCount = mesh.maxMeshWorkGroupTotalCount};
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::println(
            "mesh shader limits: workgroup count ({}, {}, {}), total {}, size {}, output {} vertices / {} primitives",
            mesh.maxMeshWorkGroupCount[0], mesh.maxMeshWorkGroupCount[1], mesh.maxMeshWorkGroupCount[2],
            mesh.maxMeshWorkGroupTotalCount, mesh.maxMeshWorkGroupSize[0], mesh.maxMeshOutputVertices,
            mesh.maxMeshOutputPrimitives);
        if (mesh.maxMeshOutputVertices < MAX_MESHLET_VERTICES || mesh.maxMeshOutputPrimitives < MAX_MESHLET_TRIANGLES) {
            std::println(stderr, "warning: the device mesh output limits are below the 64 / 64 meshlet size");
        }
    }
    if (limits.maxWorkGroupCountX == 0) {  // Vulkan minimums (spec: 65535 per dimension, 2^22 total)
        limits = {.maxWorkGroupCountX = 65535, .maxWorkGroupCountY = 65535, .maxWorkGroupTotalCount = 1U << 22U};
    }
    return limits;
}

Visbuffer::Visbuffer(frame::CreateMode mode, VkExtent2D extent) : ctx_(nullptr), bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
    const VkExtent3D size{.width = extent.width, .height = extent.height, .depth = 1};
    for (Image& d : depth) {
        d.desc = {.format = kVisDepthFormat,
                  .extent = size,
                  .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    }
}

Visbuffer::Visbuffer(const Context& ctx, Bindless& bindless, VkExtent2D extent) : ctx_(&ctx), bindless_(&bindless) {
    raster_ = !ctx.features.meshShader;
    const vkw::ShaderModule module =
        loadShader(ctx, raster_ ? "draw_visbuffer_raster" : "draw_visbuffer");
    if (raster_) {
        rasterOpaque_ =
            createRasterPipeline(ctx, bindless, module.get(), "vsMain", "fsOpaque", kVisbufferFormat, kVisDepthFormat);
        rasterMasked_ =
            createRasterPipeline(ctx, bindless, module.get(), "vsMain", "fsMasked", kVisbufferFormat, kVisDepthFormat);
    } else {
        const MeshPipelineDesc desc{.colorFormat = kVisbufferFormat, .depthFormat = kVisDepthFormat};
        opaque_ = createMeshPipeline(ctx, bindless, module.get(), "meshMain", "fsOpaque", desc);
        masked_ = createMeshPipeline(ctx, bindless, module.get(), "meshMain", "fsMasked", desc);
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
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
}

void Visbuffer::createImages(VkExtent2D extent) {
    const VkExtent3D size{.width = extent.width, .height = extent.height, .depth = 1};
    for (Image& d : depth) {
        d = createImage(*ctx_, {.format = kVisDepthFormat,
                                .extent = size,
                                .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |   // readback in selftests
                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT});  // clear of a never written previous depth
    }
    for (size_t i = 0; i < depth.size(); ++i) {
        depthSlots_[i] = bindless_->addSampled(depth[i].view.get()).value_or(0);
    }
}

void Visbuffer::releaseSlots() {
    for (const uint32_t slot : depthSlots_) {
        bindless_->remove(slot);
    }
    depthSlots_ = {};
}

void Visbuffer::resize(VkExtent2D extent) {
    releaseSlots();
    createImages(extent);
}

void Visbuffer::record(rg::RenderGraph& graph, const VisRgResources& res, const CullPasses& cull,
                       VkDeviceAddress globals, int pass, std::optional<rg::TextureHandle> hiz, uint32_t hizMips) {
    const bool clear = pass == 1;
    const VkBuffer commands = cull.commandBuffer().handle();
    const VkDeviceAddress head = cull.meshletInstancesHead();
    const VkExtent2D size = extent();
    const rg::TextureHandle colorHandle = res.visbuffer;
    const rg::TextureHandle depthHandle = res.currentDepth;
    const uint32_t settings = cull.settings();
    const bool useHiz = pass == 2 && (settings & CULL_SETTING_HIZ) != 0 && hiz.has_value();

    rg::PassUsageVisitor usages;
    usages.texture(res.visbuffer, rg::UsageMode::Write, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kColorAll);
    usages.texture(res.currentDepth, rg::UsageMode::Write,
                   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, kDepthAll);
    usages.buffer(res.cull.commands, rg::UsageMode::Read, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                  VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    const VkPipelineStageFlags2 geometryStage =
        raster_ ? VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT : VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
    usages.buffer(res.cull.meshlets, rg::UsageMode::Read, geometryStage | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    usages.buffer(res.cull.stats, rg::UsageMode::ReadWrite, geometryStage,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    if (useHiz) {
        usages.texture(*hiz, rg::UsageMode::Read, geometryStage,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .baseMipLevel = 0,
                        .levelCount = hizMips,
                        .baseArrayLayer = 0,
                        .layerCount = 1});
    }
    graph.addPass(pass == 1 ? "visbuffer" : "visbuffer_pass2", std::move(usages),
                  [this, pass, clear, commands, head, globals, size, colorHandle, depthHandle,
                   settings](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                      const VkImageView colorView = ctx.view(colorHandle);
                      const VkImageView depthView = ctx.view(depthHandle);
                      const VkRenderingAttachmentInfo color{
                          .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                          .imageView = colorView,
                          .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          .loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
                          .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                          .clearValue = {.color = {.uint32 = {INVALID_TRIANGLE_ID, INVALID_TRIANGLE_ID,
                                                              INVALID_TRIANGLE_ID, INVALID_TRIANGLE_ID}}},
                      };
                      const VkRenderingAttachmentInfo depthAttachment{
                          .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                          .imageView = depthView,
                          .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                          .loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
                          .storeOp = VK_ATTACHMENT_STORE_OP_STORE,  // the HiZ pyramid is built from it
                          .clearValue = {.depthStencil = {.depth = 0.0F, .stencil = 0}},  // reverse-Z: far = 0
                      };
                      const VkRenderingInfo rendering{
                          .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                          .renderArea = {.offset = {.x = 0, .y = 0}, .extent = size},
                          .layerCount = 1,
                          .colorAttachmentCount = 1,
                          .pColorAttachments = &color,
                          .pDepthAttachment = &depthAttachment,
                      };
                      vkCmdBeginRendering(cmd, &rendering);
                      const VkViewport viewport{.x = 0.0F,
                                                .y = 0.0F,
                                                .width = static_cast<float>(size.width),
                                                .height = static_cast<float>(size.height),
                                                .minDepth = 0.0F,
                                                .maxDepth = 1.0F};
                      const VkRect2D scissor{.offset = {.x = 0, .y = 0}, .extent = size};
                      vkCmdSetViewport(cmd, 0, 1, &viewport);
                      vkCmdSetScissor(cmd, 0, 1, &scissor);
                      const VkDescriptorSet set = bindless_->set();
                      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bindless_->pipelineLayout(), 0, 1,
                                              &set, 0, nullptr);

                      for (const uint32_t list : {MESHLET_LIST_OPAQUE, MESHLET_LIST_MASKED}) {
                          const VkPipeline pipeline =
                              raster_ ? (list == MESHLET_LIST_OPAQUE ? rasterOpaque_.get() : rasterMasked_.get())
                                      : (list == MESHLET_LIST_OPAQUE ? opaque_.get() : masked_.get());
                          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                          VisbufferPush push{.globals = {globals},
                                             .head = {head},
                                             .list = list,
                                             .pass = static_cast<uint>(pass),
                                             .settings = settings,
                                             .pad = 0};
                          if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                              push.globals = {rt->scene.globals};
                              if (rt->scene.meshletInstancesHead != 0) {
                                  push.head = {rt->scene.meshletInstancesHead};
                              }
                              push.settings = rt->scene.cullSettings;
                          }
                          vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push),
                                             &push);
                          if (raster_) {
                              vkCmdDrawIndirect(cmd, commands,
                                                CullPasses::rasterCommandOffset(static_cast<uint32_t>(pass), list), 1,
                                                sizeof(VkDrawIndirectCommand));
                          } else {
                              vkCmdDrawMeshTasksIndirectEXT(
                                  cmd, commands, CullPasses::commandOffset(static_cast<uint32_t>(pass), list), 1,
                                  sizeof(VisbufferDrawCommand));
                          }
                      }
                      vkCmdEndRendering(cmd);
                  });
}

void Visbuffer::recordFrame(rg::RenderGraph& graph, CullPasses& cull, Hiz& hiz, const VisRgResources& res,
                            const CullRgInputs& inputs, VkDeviceAddress globals, bool clearPreviousDepth,
                            bool finalHiz) {
    const bool twoPass = (inputs.settings & CULL_SETTING_HIZ) != 0;
    if (!twoPass) {
        CullRgInputs pass1 = inputs;
        pass1.settings &= ~CULL_SETTING_HIZ;
        cull.record(graph, res.cull, pass1, 1);
        record(graph, res, cull, globals, 1, {}, 0);
    } else {
        const VkExtent2D size = extent();
        if (clearPreviousDepth) {
            rg::PassUsageVisitor usages;
            usages.texture(res.previousDepth, rg::UsageMode::Write, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, kDepthAll);
            const rg::TextureHandle previousDepth = res.previousDepth;
            graph.addPass("clear_previous_depth", std::move(usages),
                          [previousDepth](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                              const VkClearDepthStencilValue zero{.depth = 0.0F, .stencil = 0};
                              const VkImageSubresourceRange range{.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                                                                  .baseMipLevel = 0,
                                                                  .levelCount = 1,
                                                                  .baseArrayLayer = 0,
                                                                  .layerCount = 1};
                              vkCmdClearDepthStencilImage(cmd, ctx.image(previousDepth),
                                                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
                          });
        }
        hiz.record(graph, *res.hiz, res.hizCounter, res.previousDepth, size, "hiz_previous_depth");
        cull.record(graph, res.cull, inputs, 1);
        record(graph, res, cull, globals, 1, res.hiz, inputs.hizMips);
        hiz.record(graph, *res.hiz, res.hizCounter, res.currentDepth, size, "hiz_pass1_depth");
        cull.record(graph, res.cull, inputs, 2);
        record(graph, res, cull, globals, 2, res.hiz, inputs.hizMips);
    }
    if (finalHiz) {
        hiz.record(graph, *res.hiz, res.hizCounter, res.currentDepth, extent(), "hiz_final_depth");
    }
}
