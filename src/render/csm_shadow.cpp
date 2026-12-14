#include "render/csm_shadow.hpp"

#include <cassert>
#include <cstring>

#include "frame/frame.hpp"
#include "gfx/pipelines.hpp"
#include "render/csm_math.hpp"

using vkw::chk;

namespace {

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags2 kTransfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
constexpr VkAccessFlags2 kRead = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
constexpr VkAccessFlags2 kWrite = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
constexpr VkAccessFlags2 kReadWrite = kRead | kWrite;
constexpr VkBufferUsageFlags kStorageIndirect = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

void bindCompute(VkCommandBuffer cmd, const Bindless& bindless) {
    const VkDescriptorSet set = bindless.set();
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless.pipelineLayout(), 0, 1, &set, 0, nullptr);
}

template <typename T>
void pushCompute(VkCommandBuffer cmd, const Bindless& bindless, VkPipeline pipeline, const T& push) {
    bindCompute(cmd, bindless);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdPushConstants(cmd, bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(T), &push);
}

auto samplerCreate() -> VkSamplerCreateInfo {
    return {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_LINEAR,
            .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .maxLod = 0.0F};
}

void transferResetBarrier(VkCommandBuffer cmd) {
    const VkMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT};
    const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                               .memoryBarrierCount = 1,
                               .pMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(cmd, &dep);
}

}

CsmShadow::CsmShadow(frame::CreateMode mode, const CsmOptions& options)
    : options_(options) {
    assert(mode == frame::CreateMode::Declare);
    size_ = std::clamp(options_.size, 256U, 4096U);
    cascadeCount_ = std::clamp(options_.cascades, 1U, CSM_MAX_CASCADES);
    const VkExtent3D extent{.width = size_, .height = size_, .depth = 1};
    for (Image& image : depth_) {
        image.desc = {.format = kCsmDepthFormat,
                      .extent = extent,
                      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    }
}

CsmShadow::CsmShadow(const Context& ctx, Bindless& bindless, const CsmOptions& options)
    : ctx_(&ctx), bindless_(&bindless), options_(options) {
    size_ = std::clamp(options_.size, 256U, 4096U);
    cascadeCount_ = std::clamp(options_.cascades, 1U, CSM_MAX_CASCADES);
    raster_ = !ctx.features.meshShader;

    meshlets_ = createBuffer(ctx, CullPasses::meshletBufferSize(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device);
    work_ = createBuffer(ctx, CullPasses::workBufferSize(MAX_ENTITIES), kStorageIndirect, MemKind::Device);
    commands_ = createBuffer(ctx, CullPasses::kCommandBytes, kStorageIndirect, MemKind::Device);
    workAddr_ = work_.addr;
    meshletsAddr_ = meshlets_.addr;
    commandsAddr_ = commands_.addr;
    for (Buffer& buffer : data_) {
        buffer = createBuffer(ctx, sizeof(CsmData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::HostSequential);
    }

    sampler_ = vkw::create<vkw::Sampler>(ctx.device.get(), samplerCreate(), vkCreateSampler);
    samplerSlot_ = bindless.addSampler(sampler_.get());

    const vkw::ShaderModule module = loadShader(ctx, raster_ ? "draw_shadow_depth_raster" : "draw_shadow_depth");
    if (raster_) {
        rasterOpaque_ = createRasterPipeline(ctx, bindless, module.get(), "vsMain", "fsOpaque", VK_FORMAT_UNDEFINED, kCsmDepthFormat);
        rasterMasked_ = createRasterPipeline(ctx, bindless, module.get(), "vsMain", "fsMasked", VK_FORMAT_UNDEFINED, kCsmDepthFormat);
    } else {
        const MeshPipelineDesc desc{.colorFormat = VK_FORMAT_UNDEFINED, .depthFormat = kCsmDepthFormat, .colorAttachmentCount = 0};
        opaque_ = createMeshPipeline(ctx, bindless, module.get(), "meshMain", "fsOpaque", desc);
        masked_ = createMeshPipeline(ctx, bindless, module.get(), "meshMain", "fsMasked", desc);
    }

    const vkw::ShaderModule cullMeshesModule = loadShader(ctx, "csm_cull_meshes");
    const vkw::ShaderModule cullMeshletsModule = loadShader(ctx, "csm_cull_meshlets");
    const vkw::ShaderModule commandsModule = loadShader(ctx, "write_commands");
    cullMeshes_ = createComputePipeline(ctx, bindless, cullMeshesModule.get(), "cullMeshes", false);
    cullMeshlets_ = createComputePipeline(ctx, bindless, cullMeshletsModule.get(), "cullMeshlets", true);
    writeCommands_ = createComputePipeline(ctx, bindless, commandsModule.get(), "writeCommands", false);

    createTargets();
}

CsmShadow::~CsmShadow() {
    if (bindless_ != nullptr) {
        releaseSlots();
    }
}

void CsmShadow::createTargets() {
    const VkExtent3D extent{.width = size_, .height = size_, .depth = 1};
    for (Image& image : depth_) {
        image = createImage(*ctx_, {.format = kCsmDepthFormat,
                                    .extent = extent,
                                    .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT});
    }
    for (uint32_t i = 0; i < CSM_MAX_CASCADES; ++i) {
        depthSlots_[i] = bindless_->addSampled(depth_[i].view.get()).value_or(0);
    }
}

void CsmShadow::releaseSlots() {
    for (const uint32_t slot : depthSlots_) {
        bindless_->remove(slot);
    }
    depthSlots_ = {};
}

void CsmShadow::resize(VkExtent2D) {
}

void CsmShadow::setDepthSlots(CsmData& data) const {
    for (uint32_t i = 0; i < CSM_MAX_CASCADES; ++i) {
        data.depth_slots[i] = depthSlots_[i];
    }
    data.sampler_slot = samplerSlot_;
    data.size = size_;
}

auto CsmShadow::prepare(uint32_t frameSlot, const CsmFitParams& ignored) -> VkDeviceAddress {
    (void)ignored;
    if (ctx_ == nullptr) {
        return dataAddressForSlot(frameSlot);
    }
    Buffer& buffer = data_[frameSlot % kFramesInFlight];
    CsmData data{};
    setDepthSlots(data);
    std::memcpy(buffer.mapped, &data, sizeof(data));
    flushBuffer(*ctx_, buffer, 0, sizeof(data));
    return buffer.addr;
}

void CsmShadow::record(rg::RenderGraph& graph, const CsmRgTargets& targets, const CsmRgInputs& in) {
    if (ctx_ == nullptr || bindless_ == nullptr) {
        return;
    }
    const uint32_t count = std::min(in.meshInstanceCount, MAX_ENTITIES);
    const uint32_t meshGroups = (count + CULL_MESHES_GROUP_SIZE - 1U) / CULL_MESHES_GROUP_SIZE;
    if (meshGroups == 0) {
        return;
    }
    const uint32_t cascadeCount = std::max(1U, cascadeCount_);
    const glm::vec3 sun = glm::length(in.sunDirection) > 1.0e-6F ? glm::normalize(in.sunDirection) : glm::vec3{0.0F, 1.0F, 0.0F};
    CameraInfo camera{};
    camera.view_proj = in.cameraViewProj;
    camera.near_plane = in.cameraNear > 0.0F ? in.cameraNear : 0.1F;
    const float nearPlane = camera.near_plane;
    float farPlane = 1000.0F;
    if (options_.distance > 0.0F) {
        farPlane = options_.distance;
    } else if (in.sceneDistance > 0.0F) {
        farPlane = in.sceneDistance;
    } else if (in.cameraNear > 0.0F) {
        farPlane = nearPlane * 10000.0F;
    }
    CsmFitParams fit{};
    fit.sunDirection = sun;
    fit.maxDistance = options_.distance;
    fit.cascadeCount = cascadeCount;
    fit.size = size_;
    fit.nearPlane = nearPlane;
    fit.farPlane = farPlane;
    fit.hard = options_.hard;
    fit.sceneMin = in.sceneMin;
    fit.sceneMax = in.sceneMax;
    fit.hasSceneBounds = in.hasSceneBounds;
    CsmFitResult fitted = fitCsmCascades(camera, fit);
    fitted.data.cascade_count = cascadeCount;
    setDepthSlots(fitted.data);

    Buffer& hostBuffer = data_[in.frameSlot % kFramesInFlight];
    std::memcpy(hostBuffer.mapped, &fitted.data, sizeof(CsmData));
    flushBuffer(*ctx_, hostBuffer, 0, sizeof(CsmData));
    const VkDeviceAddress csmAddr = hostBuffer.addr;
    const VkDeviceAddress workAddr = workAddr_;
    const VkDeviceAddress meshletsAddr = meshletsAddr_;
    const VkDeviceAddress commandsAddr = commandsAddr_;

    for (uint32_t cascade = 0; cascade < cascadeCount; ++cascade) {
        {
            rg::PassUsageVisitor usages;
            usages.buffer(targets.work, rg::UsageMode::Write, kTransfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            usages.buffer(targets.meshlets, rg::UsageMode::Write, kTransfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            graph.addPass("csm_init_" + std::to_string(cascade), std::move(usages),
                          [this, workAddr, meshletsAddr](VkCommandBuffer cmd, const rg::PassContext&) {
                              transferResetBarrier(cmd);
                              const WorkExpansionHead work{
                                  .thread_count = 0, .arg_count = 0, .dispatchX = 0, .dispatchY = 1, .dispatchZ = 1, .lock = 0, .args = {workAddr + CullPasses::kWorkHeadBytes}};
                              vkCmdUpdateBuffer(cmd, work_.handle(), 0, sizeof(work), &work);
                              const MeshletInstancesHead head{
                                  .count = 0,
                                  .overflow = 0,
                                  .list_count = {0, 0},
                                  .instances = {DevicePtr<MeshletInstance>{meshletsAddr + CullPasses::kInstancesOffset}},
                                  .lists = {DevicePtr<uint>{meshletsAddr + CullPasses::listOffset(0)},
                                            DevicePtr<uint>{meshletsAddr + CullPasses::listOffset(1)}},
                                  .pass_begin = {0, 0}};
                              vkCmdUpdateBuffer(cmd, meshlets_.handle(), 0, sizeof(head), &head);
                          });
        }
        {
            const CsmCullMeshesPush push{.globals = {in.globals},
                                         .mesh_instances = {in.meshInstances},
                                         .work = {workAddr},
                                         .meshlet_head = {meshletsAddr},
                                         .csm = {csmAddr},
                                         .cascade = cascade,
                                         .settings = in.settings & ~CULL_SETTING_HIZ,
                                         .args_capacity = MAX_ENTITIES,
                                         .pad = 0};
            rg::PassUsageVisitor usages;
            usages.buffer(targets.work, rg::UsageMode::ReadWrite, kCompute, kReadWrite);
            usages.buffer(targets.meshlets, rg::UsageMode::ReadWrite, kCompute, kReadWrite);
            usages.buffer(targets.data, rg::UsageMode::Read, kCompute, kRead);
            graph.addPass("csm_cull_meshes_" + std::to_string(cascade), std::move(usages),
                          [this, push, meshGroups, csmAddr](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                              CsmCullMeshesPush pc = push;
                              if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                                  pc.globals = {rt->scene.globals};
                                  pc.mesh_instances = {rt->scene.meshInstances};
                                  pc.settings = rt->scene.cullSettings & ~CULL_SETTING_HIZ;
                                  pc.csm = {csmAddr};
                              }
                              pushCompute(cmd, *bindless_, cullMeshes_.get(), pc);
                              vkCmdDispatch(cmd, meshGroups, 1, 1);
                          });
        }
        {
            const CsmCullMeshletsPush push{.globals = {in.globals},
                                           .mesh_instances = {in.meshInstances},
                                           .work = {workAddr},
                                           .meshlet_head = {meshletsAddr},
                                           .csm = {csmAddr},
                                           .cascade = cascade,
                                           .settings = in.settings & ~CULL_SETTING_HIZ,
                                           .capacity = MESHLET_INSTANCE_CAPACITY,
                                           .args_capacity = MAX_ENTITIES,
                                           .pad = 0,
                                           .instance_materials = {in.instanceMaterials}};
            rg::PassUsageVisitor usages;
            usages.buffer(targets.work, rg::UsageMode::Read, kCompute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                          kRead | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
            usages.buffer(targets.meshlets, rg::UsageMode::ReadWrite, kCompute, kReadWrite);
            usages.buffer(targets.data, rg::UsageMode::Read, kCompute, kRead);
            graph.addPass("csm_cull_meshlets_" + std::to_string(cascade), std::move(usages),
                          [this, push, csmAddr](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                              CsmCullMeshletsPush pc = push;
                              if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                                  pc.globals = {rt->scene.globals};
                                  pc.mesh_instances = {rt->scene.meshInstances};
                                  pc.instance_materials = {rt->scene.instanceMaterials};
                                  pc.settings = rt->scene.cullSettings & ~CULL_SETTING_HIZ;
                                  pc.csm = {csmAddr};
                              }
                              bindCompute(cmd, *bindless_);
                              vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cullMeshlets_.get());
                              vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
                              vkCmdDispatchIndirect(cmd, work_.handle(), offsetof(WorkExpansionHead, dispatchX));
                          });
        }
        {
            const WriteCommandsPush push{.head = {meshletsAddr},
                                         .commands = {commandsAddr},
                                         .capacity = MESHLET_INSTANCE_CAPACITY,
                                         .pass = 1,
                                         .raster_commands = {commandsAddr + VISBUFFER_RASTER_COMMAND_OFFSET}};
            rg::PassUsageVisitor usages;
            usages.buffer(targets.meshlets, rg::UsageMode::ReadWrite, kCompute, kReadWrite);
            usages.buffer(targets.commands, rg::UsageMode::Write, kCompute, kWrite);
            graph.addPass("csm_write_commands_" + std::to_string(cascade), std::move(usages),
                          [this, push](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                              WriteCommandsPush pc = push;
                              if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr &&
                                  rt->scene.drawCapacity != 0) {
                                  pc.capacity = std::min(rt->scene.drawCapacity, MESHLET_INSTANCE_CAPACITY);
                              }
                              pushCompute(cmd, *bindless_, writeCommands_.get(), pc);
                              vkCmdDispatch(cmd, 1, 1, 1);
                          });
        }
        {
            const rg::TextureHandle depthHandle = targets.depth[cascade];
            rg::PassUsageVisitor usages;
            usages.texture(depthHandle, rg::UsageMode::Write,
                           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                           VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, kDepthAll);
            usages.buffer(targets.commands, rg::UsageMode::Read, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                          VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
            const VkPipelineStageFlags2 geometryStage =
                raster_ ? VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT : VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
            usages.buffer(targets.meshlets, rg::UsageMode::Read, geometryStage | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, kRead);
            usages.buffer(targets.data, rg::UsageMode::Read, geometryStage, kRead);
            const uint32_t size = size_;
            const VkDeviceAddress globalsFallback = in.globals;
            graph.addPass("csm_depth_" + std::to_string(cascade), std::move(usages),
                          [this, depthHandle, cascade, size, csmAddr, globalsFallback](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                              const VkImageView depthView = ctx.view(depthHandle);
                              const VkRenderingAttachmentInfo depthAttachment{
                                  .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                                  .imageView = depthView != VK_NULL_HANDLE ? depthView : depth_[cascade].view.get(),
                                  .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                                  .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                  .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                                  .clearValue = {.depthStencil = {.depth = 0.0F, .stencil = 0}}};
                              const VkRenderingInfo rendering{
                                  .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                                  .renderArea = {.offset = {.x = 0, .y = 0}, .extent = {.width = size, .height = size}},
                                  .layerCount = 1,
                                  .colorAttachmentCount = 0,
                                  .pColorAttachments = nullptr,
                                  .pDepthAttachment = &depthAttachment};
                              vkCmdBeginRendering(cmd, &rendering);
                              const VkViewport viewport{.x = 0.0F,
                                                        .y = 0.0F,
                                                        .width = static_cast<float>(size),
                                                        .height = static_cast<float>(size),
                                                        .minDepth = 0.0F,
                                                        .maxDepth = 1.0F};
                              const VkRect2D scissor{.offset = {.x = 0, .y = 0}, .extent = {.width = size, .height = size}};
                              vkCmdSetViewport(cmd, 0, 1, &viewport);
                              vkCmdSetScissor(cmd, 0, 1, &scissor);
                              const VkDescriptorSet set = bindless_->set();
                              vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bindless_->pipelineLayout(), 0, 1, &set, 0, nullptr);
                              VkDeviceAddress globalsAddr = globalsFallback;
                              if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                                  globalsAddr = rt->scene.globals;
                              }
                              for (const uint32_t list : {MESHLET_LIST_OPAQUE, MESHLET_LIST_MASKED}) {
                                  const VkPipeline pipeline =
                                      raster_ ? (list == MESHLET_LIST_OPAQUE ? rasterOpaque_.get() : rasterMasked_.get())
                                              : (list == MESHLET_LIST_OPAQUE ? opaque_.get() : masked_.get());
                                  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                                  const CsmDrawPush push{.globals = {globalsAddr},
                                                         .head = {meshletsAddr_},
                                                         .csm = {csmAddr},
                                                         .list = list,
                                                         .cascade = cascade,
                                                         .pass = 1,
                                                         .pad = 0};
                                  vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
                                  if (raster_) {
                                      vkCmdDrawIndirect(cmd, commands_.handle(),
                                                        CullPasses::rasterCommandOffset(1, list), 1, sizeof(VkDrawIndirectCommand));
                                  } else {
                                      vkCmdDrawMeshTasksIndirectEXT(cmd, commands_.handle(),
                                                                    CullPasses::commandOffset(1, list), 1,
                                                                    sizeof(VisbufferDrawCommand));
                                  }
                              }
                              vkCmdEndRendering(cmd);
                          });
        }
    }
}
