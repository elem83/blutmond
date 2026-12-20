#include "render/csm_shadow.hpp"

#include <cassert>
#include <cstring>

#include "frame/frame.hpp"
#include "gfx/pipelines.hpp"
#include "render/shader_system.hpp"
#include "render/csm_math.hpp"

using vkw::chk;

namespace {

constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
constexpr gfx::Stage kTransfer = gfx::Stage::AllTransfer;
constexpr gfx::Access kRead = gfx::Access::ShaderStorageRead;
constexpr gfx::Access kWrite = gfx::Access::ShaderStorageWrite;
constexpr gfx::Access kReadWrite = kRead | kWrite;
constexpr gfx::BufferUsage kStorageIndirect = gfx::BufferUsage::Storage | gfx::BufferUsage::Indirect;

void bindCompute(gfx::CommandEncoder& cmd, const Bindless& bindless) {
    cmd.bindBindless(gfx::BindPoint::Compute);
}

template <typename T>
void pushCompute(gfx::CommandEncoder& cmd, const Bindless& bindless, const Pipeline& pipeline, const T& push) {
    bindCompute(cmd, bindless);
    cmd.bindPipeline(pipeline);
    cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(T)});
}

auto samplerCreate() -> SamplerDesc {
    return {.magFilter = gfx::Filter::Linear,
            .minFilter = gfx::Filter::Linear,
            .mipmapMode = gfx::MipmapMode::Nearest,
            .addressU = gfx::AddressMode::ClampToEdge,
            .addressV = gfx::AddressMode::ClampToEdge,
            .addressW = gfx::AddressMode::ClampToEdge,
            .maxLod = 0.0F};
}

void transferResetBarrier(gfx::CommandEncoder& cmd) {
    cmd.pipelineBarriers({}, {},
                         std::array{gfx::MemoryBarrier{.srcStage = gfx::Stage::AllTransfer | gfx::Stage::ComputeShader |
                                                         gfx::Stage::DrawIndirect | gfx::Stage::MeshShader |
                                                         gfx::Stage::FragmentShader | gfx::Stage::VertexShader,
                                             .srcAccess = gfx::Access::TransferWrite | gfx::Access::ShaderStorageRead |
                                                          gfx::Access::ShaderStorageWrite |
                                                          gfx::Access::IndirectCommandRead,
                                             .dstStage = gfx::Stage::AllTransfer,
                                             .dstAccess = gfx::Access::TransferWrite}});
}

}

CsmShadow::CsmShadow(frame::CreateMode mode, const CsmOptions& options)
    : options_(options) {
    assert(mode == frame::CreateMode::Declare);
    size_ = std::clamp(options_.size, 256U, 4096U);
    cascadeCount_ = std::clamp(options_.cascades, 1U, CSM_MAX_CASCADES);
    const gfx::Extent3D extent{.width = size_, .height = size_, .depth = 1};
    for (Image& image : depth_) {
        image.desc = {.format = kCsmDepthFormat,
                      .extent = extent,
                      .usage = gfx::ImageUsage::DepthAttachment | gfx::ImageUsage::Sampled};
    }
}

CsmShadow::CsmShadow(const Context& ctx, Bindless& bindless, const CsmOptions& options)
    : ctx_(&ctx), bindless_(&bindless), options_(options) {
    size_ = std::clamp(options_.size, 256U, 4096U);
    cascadeCount_ = std::clamp(options_.cascades, 1U, CSM_MAX_CASCADES);
    raster_ = !ctx.features.meshShader;

    meshlets_ = createBuffer(ctx, CullPasses::meshletBufferSize(), gfx::BufferUsage::Storage, MemKind::Device);
    work_ = createBuffer(ctx, CullPasses::workBufferSize(MAX_ENTITIES), kStorageIndirect, MemKind::Device);
    commands_ = createBuffer(ctx, CullPasses::kCommandBytes, kStorageIndirect, MemKind::Device);
    registerHeapBuffer(bindless_, BufferHeapKind::WorkExpansionHead, work_, workHeadSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint2, work_, workUint2Slot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, work_, workUintSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::MeshletInstancesHead, meshlets_, meshletHeadSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::MeshletInstance, meshlets_, meshletInstanceSlot_,
                       CullPasses::kInstancesOffset);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, meshlets_, meshletsUintSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::VisbufferDrawCommand, commands_, commandsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, commands_, commandsUintSlot_);
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        data_[i] = createBuffer(ctx, sizeof(CsmData), gfx::BufferUsage::Storage, MemKind::HostSequential);
        registerHeapBuffer(bindless_, BufferHeapKind::CsmData, data_[i], dataSlots_[i]);
    }

    sampler_ = createSampler(ctx, samplerCreate());
    samplerSlot_ = bindless.addSampler(sampler_);

    const ShaderModule module = loadShader(ctx, raster_ ? "draw_shadow_depth_raster" : "draw_shadow_depth");
    if (raster_) {
        rasterOpaque_ = createRasterPipeline(ctx, bindless, module, "vsMain", "fsOpaque", gfx::Format::Undefined, kCsmDepthFormat);
        rasterMasked_ = createRasterPipeline(ctx, bindless, module, "vsMain", "fsMasked", gfx::Format::Undefined, kCsmDepthFormat);
    } else {
        const MeshPipelineDesc desc{.colorFormat = gfx::Format::Undefined, .depthFormat = kCsmDepthFormat, .colorAttachmentCount = 0};
        opaque_ = createMeshPipeline(ctx, bindless, module, "meshMain", "fsOpaque", desc);
        masked_ = createMeshPipeline(ctx, bindless, module, "meshMain", "fsMasked", desc);
    }

    const ShaderModule cullMeshesModule = loadShader(ctx, "csm_cull_meshes");
    const ShaderModule cullMeshletsModule = loadShader(ctx, "csm_cull_meshlets");
    const ShaderModule commandsModule = loadShader(ctx, "write_commands");
    cullMeshes_ = createComputePipeline(ctx, bindless, cullMeshesModule, "cullMeshes", false);
    cullMeshlets_ = createComputePipeline(ctx, bindless, cullMeshletsModule, "cullMeshlets", true);
    writeCommands_ = createComputePipeline(ctx, bindless, commandsModule, "writeCommands", false);

    createTargets();
}

CsmShadow::~CsmShadow() {
    if (bindless_ != nullptr) {
        releaseSlots();
    }
}

void CsmShadow::createTargets() {
    const gfx::Extent3D extent{.width = size_, .height = size_, .depth = 1};
    for (Image& image : depth_) {
        image = createImage(*ctx_, {.format = kCsmDepthFormat,
                                    .extent = extent,
                                    .usage = gfx::ImageUsage::DepthAttachment | gfx::ImageUsage::Sampled});
    }
    for (uint32_t i = 0; i < CSM_MAX_CASCADES; ++i) {
        depthSlots_[i] = bindless_->addSampled(depth_[i].view).value_or(0);
    }
}

void CsmShadow::releaseSlots() {
    for (const uint32_t slot : depthSlots_) {
        bindless_->remove(slot);
    }
    depthSlots_ = {};
}

void CsmShadow::resize(gfx::Extent2D) {
}

void CsmShadow::setDepthSlots(CsmData& data) const {
    for (uint32_t i = 0; i < CSM_MAX_CASCADES; ++i) {
        data.depth_slots[i] = depthSlots_[i];
    }
    data.sampler_slot = samplerSlot_;
    data.size = size_;
}

auto CsmShadow::prepare(uint32_t frameSlot, const CsmFitParams& ignored) -> DeviceRef<CsmData> {
    (void)ignored;
    if (ctx_ != nullptr) {
        Buffer& buffer = data_[frameSlot % kFramesInFlight];
        CsmData data{};
        setDepthSlots(data);
        std::memcpy(buffer.mapped, &data, sizeof(data));
        flushBuffer(*ctx_, buffer, 0, sizeof(data));
    }
    return dataRefForSlot(frameSlot);
}

void CsmShadow::setVertexShader(const Context& ctx, const Bindless& bindless, const gfx::ShaderModule& module,
                                const ShaderEffect* effect) {
    if (!module) {
        return;
    }
    const gfx::CullMode cullMode = (effect == nullptr || effect->isTwoSided()) ? gfx::CullMode::None : gfx::CullMode::Back;
    if (raster_) {
        Pipeline opaque = createRasterPipeline(ctx, bindless, module, "vsMain", "fsOpaque", gfx::Format::Undefined,
                                               kCsmDepthFormat, true, {}, cullMode);
        Pipeline masked = createRasterPipeline(ctx, bindless, module, "vsMain", "fsMasked", gfx::Format::Undefined,
                                               kCsmDepthFormat, true, {}, cullMode);
        if (opaque && masked) {
            rasterOpaqueCustom_ = std::move(opaque);
            rasterMaskedCustom_ = std::move(masked);
            vertexEffect_ = effect;
        }
        return;
    }
    const MeshPipelineDesc desc{.colorFormat = gfx::Format::Undefined,
                                .depthFormat = kCsmDepthFormat,
                                .cullMode = cullMode,
                                .colorAttachmentCount = 0};
    Pipeline opaque = createMeshPipeline(ctx, bindless, module, "meshMain", "fsOpaque", desc);
    Pipeline masked = createMeshPipeline(ctx, bindless, module, "meshMain", "fsMasked", desc);
    if (opaque && masked) {
        opaqueCustom_ = std::move(opaque);
        maskedCustom_ = std::move(masked);
        vertexEffect_ = effect;
    }
}

void CsmShadow::clearVertexShader() {
    opaqueCustom_ = {};
    maskedCustom_ = {};
    rasterOpaqueCustom_ = {};
    rasterMaskedCustom_ = {};
    vertexEffect_ = nullptr;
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
    const DeviceRef<CsmData> csmAddr = dataRefForSlot(in.frameSlot);
    const DeviceRef<WorkExpansionHead> workAddr = {.slot = workHeadSlot_, .elem = 0};
    const DeviceRef<MeshletInstancesHead> meshletsAddr = {.slot = meshletHeadSlot_, .elem = 0};
    const DeviceRef<VisbufferDrawCommand> commandsAddr = {.slot = commandsSlot_, .elem = 0};

    for (uint32_t cascade = 0; cascade < cascadeCount; ++cascade) {
        {
            rg::PassUsageVisitor usages;
            usages.buffer(targets.work, rg::UsageMode::Write, kTransfer, gfx::Access::TransferWrite);
            usages.buffer(targets.meshlets, rg::UsageMode::Write, kTransfer, gfx::Access::TransferWrite);
            graph.addPass("csm_init_" + std::to_string(cascade), std::move(usages),
                          [this, workAddr, meshletsAddr](gfx::CommandEncoder& cmd, const rg::PassContext&) {
                              transferResetBarrier(cmd);
                              const WorkExpansionHead work{
                                  .thread_count = 0, .arg_count = 0, .dispatchX = 0, .dispatchY = 1, .dispatchZ = 1, .pad = 0, .args = {.slot = workUint2Slot_, .elem = static_cast<uint32_t>(CullPasses::kWorkHeadBytes / sizeof(uint2))}, .owners = {.slot = workUintSlot_, .elem = static_cast<uint32_t>((CullPasses::kWorkHeadBytes + gfx::DeviceSize{MAX_ENTITIES} * sizeof(uint2)) / sizeof(uint32_t))}};
                              cmd.updateBuffer(work_, 0, {reinterpret_cast<const std::byte*>(&work), sizeof(work)});
                              const MeshletInstancesHead head{
                                  .count = 0,
                                  .overflow = 0,
                                  .list_count = {0, 0},
                                  .instances = {.slot = meshletInstanceSlot_, .elem = 0},
                                  .lists = {{.slot = meshletsUintSlot_, .elem = static_cast<uint32_t>(CullPasses::listOffset(0) / sizeof(uint32_t))},
                                            {.slot = meshletsUintSlot_, .elem = static_cast<uint32_t>(CullPasses::listOffset(1) / sizeof(uint32_t))}},
                                  .pass_begin = {0, 0}};
                              cmd.updateBuffer(meshlets_, 0, {reinterpret_cast<const std::byte*>(&head), sizeof(head)});
                          });
        }
        {
            const CsmCullMeshesPush push{.globals = {in.globals},
                                         .mesh_instances = {in.meshInstances},
                                         .work = workAddr,
                                         .meshlet_head = meshletsAddr,
                                         .csm = csmAddr,
                                         .cascade = cascade,
                                         .settings = in.settings & ~CULL_SETTING_HIZ,
                                         .args_capacity = MAX_ENTITIES,
                                         .owners_capacity = CullPasses::kOwnersCapacity};
            rg::PassUsageVisitor usages;
            usages.buffer(targets.work, rg::UsageMode::ReadWrite, kCompute, kReadWrite);
            usages.buffer(targets.meshlets, rg::UsageMode::ReadWrite, kCompute, kReadWrite);
            usages.buffer(targets.data, rg::UsageMode::Read, kCompute, kRead);
            graph.addPass("csm_cull_meshes_" + std::to_string(cascade), std::move(usages),
                          [this, push, meshGroups, csmAddr](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                              CsmCullMeshesPush pc = push;
                              if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                                  pc.globals = {rt->scene.globals};
                                  pc.mesh_instances = {rt->scene.meshInstances};
                                  pc.settings = rt->scene.cullSettings & ~CULL_SETTING_HIZ;
                                  pc.csm = csmAddr;
                              }
                              pushCompute(cmd, *bindless_, cullMeshes_, pc);
                              cmd.dispatch(meshGroups, 1, 1);
                          });
        }
        {
            const CsmCullMeshletsPush push{.globals = {in.globals},
                                           .mesh_instances = {in.meshInstances},
                                           .work = workAddr,
                                           .meshlet_head = meshletsAddr,
                                           .csm = csmAddr,
                                           .cascade = cascade,
                                           .settings = in.settings & ~CULL_SETTING_HIZ,
                                           .capacity = MESHLET_INSTANCE_CAPACITY,
                                           .args_capacity = MAX_ENTITIES,
                                           .pad = 0,
                                           .instance_materials = {in.instanceMaterials}};
            rg::PassUsageVisitor usages;
            usages.buffer(targets.work, rg::UsageMode::Read, kCompute | gfx::Stage::DrawIndirect,
                          kRead | gfx::Access::IndirectCommandRead);
            usages.buffer(targets.meshlets, rg::UsageMode::ReadWrite, kCompute, kReadWrite);
            usages.buffer(targets.data, rg::UsageMode::Read, kCompute, kRead);
            graph.addPass("csm_cull_meshlets_" + std::to_string(cascade), std::move(usages),
                          [this, push, csmAddr](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                              CsmCullMeshletsPush pc = push;
                              if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                                  pc.globals = {rt->scene.globals};
                                  pc.mesh_instances = {rt->scene.meshInstances};
                                  pc.instance_materials = {rt->scene.instanceMaterials};
                                  pc.settings = rt->scene.cullSettings & ~CULL_SETTING_HIZ;
                                  pc.csm = csmAddr;
                              }
                              bindCompute(cmd, *bindless_);
                              cmd.bindPipeline(cullMeshlets_);
                              cmd.pushConstants({reinterpret_cast<const std::byte*>(&pc), sizeof(pc)});
                              cmd.dispatchIndirect(work_, offsetof(WorkExpansionHead, dispatchX));
                          });
        }
        {
            const WriteCommandsPush push{.head = meshletsAddr,
                                         .commands = commandsAddr,
                                         .capacity = MESHLET_INSTANCE_CAPACITY,
                                         .pass = 1,
                                         .raster_commands = {.slot = commandsUintSlot_, .elem = static_cast<uint32_t>(VISBUFFER_RASTER_COMMAND_OFFSET / sizeof(uint32_t))}};
            rg::PassUsageVisitor usages;
            usages.buffer(targets.meshlets, rg::UsageMode::ReadWrite, kCompute, kReadWrite);
            usages.buffer(targets.commands, rg::UsageMode::Write, kCompute, kWrite);
            graph.addPass("csm_write_commands_" + std::to_string(cascade), std::move(usages),
                          [this, push](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                              WriteCommandsPush pc = push;
                              if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr &&
                                  rt->scene.drawCapacity != 0) {
                                  pc.capacity = std::min(rt->scene.drawCapacity, MESHLET_INSTANCE_CAPACITY);
                              }
                              pushCompute(cmd, *bindless_, writeCommands_, pc);
                              cmd.dispatch(1, 1, 1);
                          });
        }
        {
            const rg::TextureHandle depthHandle = targets.depth[cascade];
            rg::PassUsageVisitor usages;
            usages.texture(depthHandle, rg::UsageMode::Write,
                           gfx::Stage::EarlyFragmentTests | gfx::Stage::LateFragmentTests,
                           gfx::Access::DepthStencilAttachmentRead | gfx::Access::DepthStencilAttachmentWrite,
                           gfx::ImageState::DepthAttachment, kDepthAll);
            usages.buffer(targets.commands, rg::UsageMode::Read, gfx::Stage::DrawIndirect,
                          gfx::Access::IndirectCommandRead);
            const gfx::Stage geometryStage =
                raster_ ? gfx::Stage::VertexShader : gfx::Stage::MeshShader;
            usages.buffer(targets.meshlets, rg::UsageMode::Read, geometryStage | gfx::Stage::FragmentShader, kRead);
            usages.buffer(targets.data, rg::UsageMode::Read, geometryStage, kRead);
            const uint32_t size = size_;
            const DeviceRef<GlobalData> globalsFallback = in.globals;
            graph.addPass("csm_depth_" + std::to_string(cascade), std::move(usages),
                          [this, depthHandle, cascade, size, csmAddr, globalsFallback](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                              const gfx::ImageView depthView = ctx.view(depthHandle);
                              const gfx::RenderingDesc rendering{
                                  .area = {.offset = {.x = 0, .y = 0}, .extent = {.width = size, .height = size}},
                                  .depthAttachment = gfx::RenderingAttachment{
                                      .view = depthView ? depthView : depth_[cascade].view,
                                      .layout = gfx::ImageState::DepthAttachment,
                                      .loadOp = gfx::LoadOp::Clear,
                                      .storeOp = gfx::StoreOp::Store,
                                      .clear = gfx::ClearValue::fromDepthStencil(0.0F, 0)}};
                              cmd.beginRendering(rendering);
                              const gfx::Viewport viewport{.x = 0.0F,
                                                        .y = 0.0F,
                                                        .width = static_cast<float>(size),
                                                        .height = static_cast<float>(size),
                                                        .minDepth = 0.0F,
                                                        .maxDepth = 1.0F};
                              const gfx::Rect2D scissor{.offset = {.x = 0, .y = 0}, .extent = {.width = size, .height = size}};
                              cmd.setViewport(viewport);
                              cmd.setScissor(scissor);
                              cmd.bindBindless(gfx::BindPoint::Graphics);
                              DeviceRef<GlobalData> globalsAddr = globalsFallback;
                              if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                                  globalsAddr = rt->scene.globals;
                              }
                              for (const uint32_t list : {MESHLET_LIST_OPAQUE, MESHLET_LIST_MASKED}) {
                                  const bool custom = vertexEffect_ != nullptr;
                                  const Pipeline& pipeline =
                                      raster_ ? (list == MESHLET_LIST_OPAQUE
                                                     ? (custom ? rasterOpaqueCustom_ : rasterOpaque_)
                                                     : (custom ? rasterMaskedCustom_ : rasterMasked_))
                                              : (list == MESHLET_LIST_OPAQUE ? (custom ? opaqueCustom_ : opaque_)
                                                                             : (custom ? maskedCustom_ : masked_));
                                  cmd.bindPipeline(pipeline);
                                  CsmDrawPush push{.globals = {globalsAddr},
                                                   .head = {.slot = meshletHeadSlot_, .elem = 0},
                                                   .csm = csmAddr,
                                                   .list = list,
                                                   .cascade = cascade,
                                                   .pass = 1,
                                                   .pad = 0};
                                  if (vertexEffect_ != nullptr) {
                                      push.artist_params_slot = vertexEffect_->paramSlot();
                                      push.artist_params_offset = vertexEffect_->paramOffsetFloats();
                                      push.artist_sampler_slot = vertexEffect_->artistSamplerSlot();
                                  }
                                  cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
                                  if (raster_) {
                                      cmd.drawIndirect(commands_, CullPasses::rasterCommandOffset(1, list), 1, 16);
                                  } else {
                                      cmd.drawMeshTasksIndirect(commands_, CullPasses::commandOffset(1, list), 1, sizeof(VisbufferDrawCommand));
                                  }
                              }
                              cmd.endRendering();
                          });
        }
    }
}
