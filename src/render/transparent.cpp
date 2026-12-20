#include "render/transparent.hpp"

#include "frame/view_keys.hpp"
#include "gfx/pipelines.hpp"
#include "render/shader_system.hpp"
#include "render/cull.hpp"
#include "scene/scene_collection.hpp"
#include "shared/shading.inl"
#include "shared/transmission.inl"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <print>

namespace {

constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;

auto blendFor(uint32_t mode) -> BlendDesc {
    BlendDesc b{};
    switch (mode) {
        case BLEND_MODE_ALPHA:
            b.enable = true;
            b.srcColor = gfx::BlendFactor::SrcAlpha;
            b.dstColor = gfx::BlendFactor::OneMinusSrcAlpha;
            b.srcAlpha = gfx::BlendFactor::One;
            b.dstAlpha = gfx::BlendFactor::OneMinusSrcAlpha;
            break;
        case BLEND_MODE_PREMULTIPLIED:
            b.enable = true;
            b.srcColor = gfx::BlendFactor::One;
            b.dstColor = gfx::BlendFactor::OneMinusSrcAlpha;
            b.srcAlpha = gfx::BlendFactor::One;
            b.dstAlpha = gfx::BlendFactor::OneMinusSrcAlpha;
            break;
        case BLEND_MODE_ADDITIVE:
            b.enable = true;
            b.srcColor = gfx::BlendFactor::One;
            b.dstColor = gfx::BlendFactor::One;
            b.srcAlpha = gfx::BlendFactor::One;
            b.dstAlpha = gfx::BlendFactor::One;
            break;
        case BLEND_MODE_MULTIPLY:
            b.enable = true;
            b.srcColor = gfx::BlendFactor::DstColor;
            b.dstColor = gfx::BlendFactor::Zero;
            b.srcAlpha = gfx::BlendFactor::DstAlpha;
            b.dstAlpha = gfx::BlendFactor::Zero;
            break;
        default:
            break;
    }
    return b;
}

auto colorDesc(float scale, uint32_t mips) -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::relative(scale),
        .format = gfx::Format::R16G16B16A16Sfloat,
        .mipLevels = mips,
        .arrayLayers = 1,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
    };
}

constexpr gfx::Format kGlassVelocityFormat = gfx::Format::R16G16Sfloat;
constexpr gfx::Format kGlassReactiveFormat = gfx::Format::R8Unorm;

auto mipRange(uint32_t mip0, uint32_t mip1) -> gfx::SubresourceRange {
    return {.aspect = gfx::Aspect::Color,
            .baseMipLevel = mip0,
            .mipLevelCount = mip1 - mip0,
            .baseArrayLayer = 0,
            .layerCount = 1};
}

}  // namespace

Transparent::Transparent(frame::CreateMode mode) {
    assert(mode == frame::CreateMode::Declare);
}

Transparent::Transparent(const Context& ctx, Bindless& bindless, gfx::Format hdrFormat)
    : ctx_(&ctx), bindless_(&bindless) {
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        draws_[i] = createBuffer(ctx, drawListBytes(), kDrawUsage, MemKind::HostSequential);
        registerHeapBuffer(bindless_, BufferHeapKind::TransparentDraw, draws_[i], drawsSlots_[i]);
    }
    meshShaders_ = ctx.features.meshShader;
    hdrFormat_ = hdrFormat;
    if (meshShaders_) {
        const ShaderModule module = loadShader(ctx, "forward_glass");
        for (uint32_t mode = 0; mode < glassPipelines_.size(); ++mode) {
            MeshPipelineDesc desc{
                .colorFormat = hdrFormat,
                .depthFormat = gfx::Format::D32Sfloat,
                .depthWrite = false,
                .colorAttachmentCount = 1,
            };
            desc.colorAttachments[0].blend = blendFor(mode);
            glassPipelines_[mode] = createMeshPipeline(ctx, bindless, module, "glassMesh", "glassFragment", desc);
            MeshPipelineDesc taa = desc;
            taa.colorAttachmentCount = 3;
            taa.colorAttachments[1].format = kGlassVelocityFormat;
            taa.colorAttachments[2].format = kGlassReactiveFormat;
            glassPipelinesTaa_[mode] =
                createMeshPipeline(ctx, bindless, module, "glassMesh", "glassFragmentTaa", taa);
        }
    }
    const ShaderModule transmission = loadShader(ctx, "transmission");
    copyPipeline_ = createComputePipeline(ctx, bindless, transmission, "transmissionCopy", false);
    downsamplePipeline_ = createComputePipeline(ctx, bindless, transmission, "transmissionDownsample", false);

    const SamplerDesc sci{
                                  .magFilter = gfx::Filter::Linear,
                                  .minFilter = gfx::Filter::Linear,
                                  .mipmapMode = gfx::MipmapMode::Linear,
                                  .addressU = gfx::AddressMode::ClampToEdge,
                                  .addressV = gfx::AddressMode::ClampToEdge,
                                  .addressW = gfx::AddressMode::ClampToEdge,
                                  .maxLod = 1000.0F};
    sampler_ = createSampler(ctx, sci);
    samplerSlot_ = bindless.addSampler(sampler_);
}

Transparent::~Transparent() = default;

auto Transparent::setMaterialShader(const Context& ctx, Bindless& bindless, const ShaderModule& module,
                                    const ShaderEffect* effect) -> bool {
    if (!module) {
        return false;
    }
    if (!meshShaders_) {
        artistEffect_ = effect;
        return true;
    }
    const gfx::CullMode cullMode = (effect == nullptr || effect->isTwoSided()) ? gfx::CullMode::None : gfx::CullMode::Back;
    const bool depthWrite = effect != nullptr && effect->hasRenderMode(ShaderRenderMode::DepthWrite);
    std::array<Pipeline, 6> custom{};
    std::array<Pipeline, 6> customTaa{};
    for (uint32_t mode = 0; mode < custom.size(); ++mode) {
        MeshPipelineDesc desc{
            .colorFormat = hdrFormat_,
            .depthFormat = gfx::Format::D32Sfloat,
            .depthWrite = depthWrite,
            .cullMode = cullMode,
            .colorAttachmentCount = 1,
        };
        desc.colorAttachments[0].blend = blendFor(mode);
        custom[mode] = createMeshPipeline(ctx, bindless, module, "glassMesh", "glassFragment", desc);
        if (!custom[mode]) {
            return false;
        }
        MeshPipelineDesc taa = desc;
        taa.colorAttachmentCount = 3;
        taa.colorAttachments[1].format = kGlassVelocityFormat;
        taa.colorAttachments[2].format = kGlassReactiveFormat;
        customTaa[mode] = createMeshPipeline(ctx, bindless, module, "glassMesh", "glassFragmentTaa", taa);
        if (!customTaa[mode]) {
            return false;
        }
    }
    glassPipelinesCustom_ = std::move(custom);
    glassPipelinesTaaCustom_ = std::move(customTaa);
    artistEffect_ = effect;
    return true;
}

void Transparent::clearMaterialShader() {
    glassPipelinesCustom_ = {};
    glassPipelinesTaaCustom_ = {};
    artistEffect_ = nullptr;
}

auto Transparent::drawDesc() const -> rg::BufferDesc {
    return {.size = drawListBytes(), .usage = kDrawUsage};
}

auto Transparent::drawSlot(uint32_t index) const -> frame::ResourceSlot {
    const Buffer& b = draws_[index % kFramesInFlight];
    return {.buffer = &b, .address = b.addr};
}

auto Transparent::prepare(const SceneCollection& collection, const CameraInfo& camera, uint32_t slot,
                          float lodThreshold, float viewportHeight) -> uint32_t {
    return prepare(collection.instanceSource(), camera, slot, lodThreshold, viewportHeight);
}

auto Transparent::prepare(const InstanceSource& source, const CameraInfo& camera, uint32_t slot,
                          float lodThreshold, float viewportHeight) -> uint32_t {
    if (ctx_ == nullptr) {
        return 0;
    }
    std::vector<TransparentCandidate> candidates;
    const size_t entityCount = std::min(source.entityGroups.size(), source.entityWorld.size());
    std::array<float, MAX_LODS> errors{};
    for (size_t e = 0; e < entityCount; ++e) {
        const uint32_t group = source.entityGroups[e];
        if (group >= source.lodCounts.size()) {
            continue;
        }
        const size_t base = static_cast<size_t>(group) * MAX_LODS;
        const uint32_t lodCount = std::min<uint32_t>(source.lodCounts[group], MAX_LODS);
        if (lodCount == 0 || base + lodCount > source.meshes.size()) {
            continue;
        }
        for (uint32_t l = 0; l < lodCount; ++l) {
            errors[l] = source.meshes[base + l].lod_error;
        }
        const uint32_t lod = selectLod(source.meshes[base].aabb, source.entityWorld[e], camera,
                                       std::span<const float>{errors.data(), lodCount}, lodThreshold, viewportHeight);
        const GPUMesh& mesh = source.meshes[base + lod];
        const uint materialIndex =
            (e < source.entityMaterial.size() && source.entityMaterial[e] != MESH_INSTANCE_MATERIAL_USE_MESH)
                ? source.entityMaterial[e]
                : mesh.material_index;
        if (mesh.meshlet_count == 0 || materialIndex >= source.materials.size()) {
            continue;
        }
        const GPUMaterial& material = source.materials[materialIndex];
        if (material.material_class != MATERIAL_CLASS_TRANSMISSIVE &&
            material.material_class != MATERIAL_CLASS_BLENDED) {
            continue;
        }
        const glm::mat4& world = source.entityWorld[e];
        const glm::vec3 centre{world * glm::vec4{mesh.bounding_sphere.center.x, mesh.bounding_sphere.center.y,
                                                mesh.bounding_sphere.center.z, 1.0F}};
        const float scale = e < source.entityRadiusScale.size() ? source.entityRadiusScale[e] : worldRadiusScale(world);
        candidates.push_back({.world = world,
                              .centre = centre,
                              .radius = mesh.bounding_sphere.radius * scale,
                              .meshIndex = static_cast<uint32_t>(base + lod),
                              .materialIndex = materialIndex,
                              .meshletCount = mesh.meshlet_count,
                              .blendMode = material.blend_mode,
                              .entityIndex = e < source.entityIndex.size() ? source.entityIndex[e] : static_cast<uint32_t>(e)});
    }
    const std::vector<TransparentDraw> list = buildTransparentDrawList(candidates, camera);
    const Buffer& ring = draws_[slot % kFramesInFlight];
    const size_t capacity = ring.size / sizeof(TransparentDraw);
    const size_t count = std::min(list.size(), capacity);
    auto& modes = blendModes_[slot % kFramesInFlight];
    modes.clear();
    modes.reserve(count);
    uint32_t maxMeshlets = 0;
    for (size_t i = 0; i < count; ++i) {
        modes.push_back(static_cast<uint8_t>(list[i].blend_mode));
        maxMeshlets = std::max(maxMeshlets, list[i].meshlet_count);
    }
    maxMeshlets_[slot % kFramesInFlight] = maxMeshlets;
    if (!list.empty()) {
        std::memcpy(ring.mapped, list.data(), count * sizeof(TransparentDraw));
    }
    flushBuffer(*ctx_, ring, 0, count * sizeof(TransparentDraw));
    return static_cast<uint32_t>(count);
}

void Transparent::record(rg::RenderGraph& graph, const TransparentRgInputs& in, DeviceRef<GlobalData> globals,
                         gfx::Extent2D extent) {
    const uint32_t fullGroupsX = (extent.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t fullGroupsY = (extent.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t mipLevels = transparentMipLevels(extent.width, extent.height);
    const auto mipExtent = [extent](uint32_t mip) -> gfx::Extent2D {
        return {.width = std::max(1U, extent.width >> mip), .height = std::max(1U, extent.height >> mip)};
    };
    const auto drawCountOf = [](const rg::PassContext& ctx, const TransparentRgInputs& inputs) {
        const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>();
        return rt != nullptr ? rt->transparent.drawCount : inputs.drawCount;
    };
    const auto noDraws = [drawCountOf, in](const rg::PassContext& ctx) { return drawCountOf(ctx, in) == 0; };

    const bool twoLayers = in.hasGlass && !in.rtRefraction;
    const rg::TextureHandle sceneColor = graph.createTexture(colorDesc(1.0F, mipLevels), "transmission.sceneColor");
    const rg::TextureHandle sceneColorNear =
        twoLayers ? graph.createTexture(colorDesc(1.0F, mipLevels), "transmission.sceneColorNear") : rg::TextureHandle{};

    const auto pushTransmission = [this](gfx::CommandEncoder& cmd, const rg::PassContext& ctx,
                                                     rg::TextureHandle src, rg::TextureHandle dst, uint32_t dstMip,
                                                     gfx::Extent2D srcSize, gfx::Extent2D dstSize, uint32_t mode,
                                                     uint32_t srcMip, const Pipeline& pipe, uint32_t groupsX,
                                                     uint32_t groupsY) {
        TransmissionPush push{};
        push.src_slot = ctx.sampledSlot(src);
        push.dst_slot = ctx.storageSlot(dst, dstMip);
        push.src_x = srcSize.width;
        push.src_y = srcSize.height;
        push.dst_x = dstSize.width;
        push.dst_y = dstSize.height;
        push.mode = mode;
        push.src_mip = srcMip;
        cmd.bindBindless(gfx::BindPoint::Compute);
        cmd.bindPipeline(pipe);
        cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
        cmd.dispatch(groupsX, groupsY, 1);
    };

    const auto declareChain = [&](rg::TextureHandle sceneColorTarget, bool second) {
        {
            rg::PassUsageVisitor usages;
            usages.texture(in.hdr, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                           gfx::ImageState::ShaderReadOnly, kColorAll);
            usages.texture(sceneColorTarget, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                           gfx::ImageState::General, mipRange(0, 1));
            graph.addPass(
                second ? "transmission_copy_near" : "transmission_copy", std::move(usages),
                [this, in, extent, fullGroupsX, fullGroupsY, pushTransmission, noDraws, sceneColorTarget](
                    gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                    if (noDraws(ctx)) {
                        return;
                    }
                    pushTransmission(cmd, ctx, in.hdr, sceneColorTarget, 0, extent, extent, 0, 0,
                                     copyPipeline_, fullGroupsX, fullGroupsY);
                });
        }
        for (uint32_t mip = 1; mip < mipLevels; ++mip) {
            const gfx::Extent2D srcSize = mipExtent(mip - 1);
            const gfx::Extent2D dstSize = mipExtent(mip);
            const uint32_t gx = (dstSize.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
            const uint32_t gy = (dstSize.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
            rg::PassUsageVisitor usages;
            usages.texture(sceneColorTarget, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                           gfx::ImageState::ShaderReadOnly, mipRange(mip - 1, mip));
            usages.texture(sceneColorTarget, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                           gfx::ImageState::General, mipRange(mip, mip + 1));
            char name[40];
            std::snprintf(name, sizeof(name), second ? "transmission_mip%u_near" : "transmission_mip%u", mip);
            graph.addPass(name, std::move(usages),
                          [this, sceneColorTarget, srcSize, dstSize, gx, gy, mip, pushTransmission, noDraws](
                              gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                              if (noDraws(ctx)) {
                                  return;
                              }
                              pushTransmission(cmd, ctx, sceneColorTarget, sceneColorTarget, mip, srcSize, dstSize,
                                               1, mip - 1, downsamplePipeline_, gx, gy);
                          });
        }
    };

    const auto declareGlass = [&](rg::TextureHandle chain, bool second) {
        rg::PassUsageVisitor usages;
        usages.texture(in.hdr, rg::UsageMode::ReadWrite, gfx::Stage::ColorAttachmentOutput,
                       gfx::Access::ColorAttachmentRead | gfx::Access::ColorAttachmentWrite,
                       gfx::ImageState::ColorAttachment, kColorAll);
        usages.texture(in.depth, rg::UsageMode::ReadWrite,
                       gfx::Stage::EarlyFragmentTests | gfx::Stage::LateFragmentTests,
                       gfx::Access::DepthStencilAttachmentRead | gfx::Access::DepthStencilAttachmentWrite,
                       gfx::ImageState::DepthStencilAttachment, kDepthAll);
        const auto sampled = [&](rg::TextureHandle h) {
            usages.texture(h, rg::UsageMode::Read, gfx::Stage::FragmentShader,
                           gfx::Access::ShaderSampledRead, gfx::ImageState::ShaderReadOnly, kColorAll);
        };
        sampled(chain);
        if (in.gbufDepthHalf) {
            sampled(in.gbufDepthHalf);
        }
        if (in.gbufNormalHalf) {
            sampled(in.gbufNormalHalf);
        }
        usages.buffer(in.draws, rg::UsageMode::Read, gfx::Stage::FragmentShader,
                      gfx::Access::ShaderStorageRead);
        if (in.csmData && in.csmData->id != rg::kInvalidHandle) {
            usages.buffer(*in.csmData, rg::UsageMode::Read, gfx::Stage::FragmentShader,
                          gfx::Access::ShaderStorageRead);
        }
        for (const rg::TextureHandle depth : in.csmDepth) {
            if (depth.id != rg::kInvalidHandle) {
                usages.texture(depth, rg::UsageMode::Read, gfx::Stage::FragmentShader,
                               gfx::Access::ShaderSampledRead, gfx::ImageState::ShaderReadOnly, kDepthAll);
            }
        }
        const bool taaTargets = in.taaTransparent && static_cast<bool>(in.glassVelocity) &&
                                static_cast<bool>(in.glassReactive);
        if (taaTargets) {
            constexpr gfx::Stage kColorOut = gfx::Stage::ColorAttachmentOutput;
            usages.texture(in.glassVelocity, rg::UsageMode::Write, kColorOut, gfx::Access::ColorAttachmentWrite,
                           gfx::ImageState::ColorAttachment, kColorAll);
            usages.texture(in.glassReactive, rg::UsageMode::Write, kColorOut, gfx::Access::ColorAttachmentWrite,
                           gfx::ImageState::ColorAttachment, kColorAll);
        }

        graph.addPass(second ? "transparent_glass_near" : "transparent_glass", std::move(usages),
                      [this, in, globals, extent, chain, mipLevels, noDraws, second, taaTargets](
                          gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                          if (noDraws(ctx) && !taaTargets) {
                              return;
                          }
                          const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>();
                          const uint32_t slot = rt != nullptr ? rt->frameSlot : 0U;
                          const DeviceRef<TransparentDraw> drawPtr = drawsRef(ctx.bufferObject(in.draws));
                          const uint32_t drawCount = rt != nullptr ? rt->transparent.drawCount : in.drawCount;
                          const DeviceRef<GlobalData> globalsAddress = rt != nullptr ? rt->transparent.globals : globals;
                          const GlassLayerRange range = glassLayerRange(drawCount, in.hasGlass && !in.rtRefraction,
                                                                        second);
                          if (range.empty() && !taaTargets) {
                              return;
                          }
                          const uint32_t first = range.first;
                          const uint32_t last = range.last;
                          gfx::RenderingDesc rendering;
                          rendering.area = {.offset = {.x = 0, .y = 0}, .extent = extent};
                          rendering.colorAttachments[0] = gfx::RenderingAttachment{
                              .view = ctx.view(in.hdr), .layout = gfx::ImageState::ColorAttachment};
                          rendering.colorAttachmentCount = 1;
                          if (taaTargets) {
                              rendering.colorAttachments[1] = gfx::RenderingAttachment{
                                  .view = ctx.view(in.glassVelocity),
                                  .layout = gfx::ImageState::ColorAttachment,
                                  .loadOp = second ? gfx::LoadOp::Load : gfx::LoadOp::Clear,
                                  .clear = gfx::ClearValue::fromFloat({0.0F, 0.0F, 0.0F, 0.0F})};
                              rendering.colorAttachments[2] = gfx::RenderingAttachment{
                                  .view = ctx.view(in.glassReactive),
                                  .layout = gfx::ImageState::ColorAttachment,
                                  .loadOp = second ? gfx::LoadOp::Load : gfx::LoadOp::Clear,
                                  .clear = gfx::ClearValue::fromFloat({0.0F, 0.0F, 0.0F, 0.0F})};
                              rendering.colorAttachmentCount = 3;
                          }
                          rendering.depthAttachment = gfx::RenderingAttachment{
                              .view = ctx.view(in.depth), .layout = gfx::ImageState::DepthStencilAttachment};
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
                          cmd.bindBindless(gfx::BindPoint::Graphics);
                          const uint32_t maxMeshlets = std::max(maxMeshlets_[slot % kFramesInFlight], 1U);
                          const auto& modes = blendModes_[slot % kFramesInFlight];
                          for (uint32_t i = first; i < last; ++i) {
                              TransparentPush push{};
                              push.globals = {globalsAddress};
                              push.draws = drawPtr;
                              push.draw_index = i;
                              push.scene_color_slot = ctx.sampledSlot(chain);
                              push.scene_color_mips = mipLevels;
                              push.scene_color_sampler_slot = samplerSlot_;
                              push.depth_slot = 0;
                              push.gbuf_depth_slot = in.gbufDepthHalf ? ctx.sampledSlot(in.gbufDepthHalf) : 0;
                              push.gbuf_normal_slot = in.gbufNormalHalf ? ctx.sampledSlot(in.gbufNormalHalf) : 0;
                              push.shadow_slot = in.shadowSlot;
                              push.shadow_scale = in.shadowScale;
                              push.csm = rt != nullptr && rt->csm.data ? rt->csm.data : in.csmAddress;
                              push.rt_refraction = in.rtRefraction ? 1U : 0U;
                              push.rt_reflection = in.rtReflection ? 1U : 0U;
                              push.reflection_cut = in.reflectionCut;
                              push.max_transmissive = in.maxTransmissive;
                              push.thickness_scale = in.thicknessScale;
                              push.refraction = in.refraction;
                              push.leak_tolerance = in.leakTolerance;
                              push.max_distance = in.maxDistance;
                              if (artistEffect_ != nullptr) {
                                  push.artist_params_slot = artistEffect_->paramSlot();
                                  push.artist_params_offset = artistEffect_->paramOffsetFloats();
                                  push.artist_sampler_slot = artistEffect_->artistSamplerSlot();
                              }
                              const uint32_t mode = i < modes.size() ? modes[i] : BLEND_MODE_OPAQUE;
                              const bool custom = artistEffect_ != nullptr && static_cast<bool>(glassPipelinesCustom_[0]);
                              const auto& pipelines = taaTargets
                                                          ? (custom ? glassPipelinesTaaCustom_ : glassPipelinesTaa_)
                                                          : (custom ? glassPipelinesCustom_ : glassPipelines_);
                              cmd.bindPipeline(pipelines[std::min<uint32_t>(mode, 5U)]);
                              cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
                              cmd.drawMeshTasks(maxMeshlets, 1, 1);
                          }
                          cmd.endRendering();
                      });
    };

    declareChain(sceneColor, false);
    if (meshShaders_) {
        declareGlass(sceneColor, false);
    }
    if (twoLayers) {
        declareChain(sceneColorNear, true);
        if (meshShaders_) {
            declareGlass(sceneColorNear, true);
        }
    }
}
