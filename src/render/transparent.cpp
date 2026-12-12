#include "render/transparent.hpp"

#include "frame/view_keys.hpp"
#include "gfx/pipelines.hpp"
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

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

auto blendFor(uint32_t mode) -> BlendDesc {
    BlendDesc b{};
    switch (mode) {
        case BLEND_MODE_ALPHA:
            b.enable = true;
            b.srcColor = VK_BLEND_FACTOR_SRC_ALPHA;
            b.dstColor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            b.srcAlpha = VK_BLEND_FACTOR_ONE;
            b.dstAlpha = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            break;
        case BLEND_MODE_PREMULTIPLIED:
            b.enable = true;
            b.srcColor = VK_BLEND_FACTOR_ONE;
            b.dstColor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            b.srcAlpha = VK_BLEND_FACTOR_ONE;
            b.dstAlpha = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            break;
        case BLEND_MODE_ADDITIVE:
            b.enable = true;
            b.srcColor = VK_BLEND_FACTOR_ONE;
            b.dstColor = VK_BLEND_FACTOR_ONE;
            b.srcAlpha = VK_BLEND_FACTOR_ONE;
            b.dstAlpha = VK_BLEND_FACTOR_ONE;
            break;
        case BLEND_MODE_MULTIPLY:
            b.enable = true;
            b.srcColor = VK_BLEND_FACTOR_DST_COLOR;
            b.dstColor = VK_BLEND_FACTOR_ZERO;
            b.srcAlpha = VK_BLEND_FACTOR_DST_ALPHA;
            b.dstAlpha = VK_BLEND_FACTOR_ZERO;
            break;
        default:
            break;
    }
    return b;
}

auto colorDesc(float scale, uint32_t mips) -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::relative(scale),
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .mipLevels = mips,
        .arrayLayers = 1,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
}

constexpr VkFormat kGlassVelocityFormat = VK_FORMAT_R16G16_SFLOAT;
constexpr VkFormat kGlassReactiveFormat = VK_FORMAT_R8_UNORM;

auto mipRange(uint32_t mip0, uint32_t mip1) -> VkImageSubresourceRange {
    return {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = mip0,
            .levelCount = mip1 - mip0,
            .baseArrayLayer = 0,
            .layerCount = 1};
}

}  // namespace

Transparent::Transparent(frame::CreateMode mode) {
    assert(mode == frame::CreateMode::Declare);
}

Transparent::Transparent(const Context& ctx, Bindless& bindless, VkFormat hdrFormat)
    : ctx_(&ctx), bindless_(&bindless) {
    for (Buffer& b : draws_) {
        b = createBuffer(ctx, drawListBytes(), kDrawUsage, MemKind::HostSequential);
    }
    meshShaders_ = ctx.features.meshShader;
    if (meshShaders_) {
        const vkw::ShaderModule module = loadShader(ctx, "forward_glass");
        for (uint32_t mode = 0; mode < glassPipelines_.size(); ++mode) {
            MeshPipelineDesc desc{
                .colorFormat = hdrFormat,
                .depthFormat = VK_FORMAT_D32_SFLOAT,
                .depthWrite = false,
                .colorAttachmentCount = 1,
            };
            desc.colorAttachments[0].blend = blendFor(mode);
            glassPipelines_[mode] = createMeshPipeline(ctx, bindless, module.get(), "glassMesh", "glassFragment", desc);
            MeshPipelineDesc taa = desc;
            taa.colorAttachmentCount = 3;
            taa.colorAttachments[1].format = kGlassVelocityFormat;
            taa.colorAttachments[2].format = kGlassReactiveFormat;
            glassPipelinesTaa_[mode] =
                createMeshPipeline(ctx, bindless, module.get(), "glassMesh", "glassFragmentTaa", taa);
        }
    }
    const vkw::ShaderModule transmission = loadShader(ctx, "transmission");
    copyPipeline_ = createComputePipeline(ctx, bindless, transmission.get(), "transmissionCopy", false);
    downsamplePipeline_ = createComputePipeline(ctx, bindless, transmission.get(), "transmissionDownsample", false);

    const VkSamplerCreateInfo sci{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                  .magFilter = VK_FILTER_LINEAR,
                                  .minFilter = VK_FILTER_LINEAR,
                                  .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
                                  .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .maxLod = VK_LOD_CLAMP_NONE};
    sampler_ = vkw::create<vkw::Sampler>(ctx.device.get(), sci, vkCreateSampler);
    samplerSlot_ = bindless.addSampler(sampler_.get());
}

Transparent::~Transparent() = default;

auto Transparent::drawDesc() const -> rg::BufferDesc {
    return {.size = drawListBytes(), .usage = kDrawUsage};
}

auto Transparent::drawSlot(uint32_t index) const -> frame::ResourceSlot {
    const Buffer& b = draws_[index % kFramesInFlight];
    return {.buffer = b.handle(), .address = b.addr};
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

void Transparent::record(rg::RenderGraph& graph, const TransparentRgInputs& in, VkDeviceAddress globals,
                         VkExtent2D extent) {
    const uint32_t fullGroupsX = (extent.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t fullGroupsY = (extent.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t mipLevels = transparentMipLevels(extent.width, extent.height);
    const auto mipExtent = [extent](uint32_t mip) -> VkExtent2D {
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

    const auto pushTransmission = [this](VkCommandBuffer cmd, const rg::PassContext& ctx,
                                                     rg::TextureHandle src, rg::TextureHandle dst, uint32_t dstMip,
                                                     VkExtent2D srcSize, VkExtent2D dstSize, uint32_t mode,
                                                     uint32_t srcMip, VkPipeline pipe, uint32_t groupsX,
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
        const VkDescriptorSet set = bindless_->set();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1, &set, 0,
                                nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, groupsX, groupsY, 1);
    };

    const auto declareChain = [&](rg::TextureHandle sceneColorTarget, bool second) {
        {
            rg::PassUsageVisitor usages;
            usages.texture(in.hdr, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
            usages.texture(sceneColorTarget, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, mipRange(0, 1));
            graph.addPass(
                second ? "transmission_copy_near" : "transmission_copy", std::move(usages),
                [this, in, extent, fullGroupsX, fullGroupsY, pushTransmission, noDraws, sceneColorTarget](
                    VkCommandBuffer cmd, const rg::PassContext& ctx) {
                    if (noDraws(ctx)) {
                        return;
                    }
                    pushTransmission(cmd, ctx, in.hdr, sceneColorTarget, 0, extent, extent, 0, 0,
                                     copyPipeline_.get(), fullGroupsX, fullGroupsY);
                });
        }
        for (uint32_t mip = 1; mip < mipLevels; ++mip) {
            const VkExtent2D srcSize = mipExtent(mip - 1);
            const VkExtent2D dstSize = mipExtent(mip);
            const uint32_t gx = (dstSize.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
            const uint32_t gy = (dstSize.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
            rg::PassUsageVisitor usages;
            usages.texture(sceneColorTarget, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mipRange(mip - 1, mip));
            usages.texture(sceneColorTarget, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, mipRange(mip, mip + 1));
            char name[40];
            std::snprintf(name, sizeof(name), second ? "transmission_mip%u_near" : "transmission_mip%u", mip);
            graph.addPass(name, std::move(usages),
                          [this, sceneColorTarget, srcSize, dstSize, gx, gy, mip, pushTransmission, noDraws](
                              VkCommandBuffer cmd, const rg::PassContext& ctx) {
                              if (noDraws(ctx)) {
                                  return;
                              }
                              pushTransmission(cmd, ctx, sceneColorTarget, sceneColorTarget, mip, srcSize, dstSize,
                                               1, mip - 1, downsamplePipeline_.get(), gx, gy);
                          });
        }
    };

    const auto declareGlass = [&](rg::TextureHandle chain, bool second) {
        rg::PassUsageVisitor usages;
        usages.texture(in.hdr, rg::UsageMode::ReadWrite, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kColorAll);
        usages.texture(in.depth, rg::UsageMode::ReadWrite,
                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, kDepthAll);
        const auto sampled = [&](rg::TextureHandle h) {
            usages.texture(h, rg::UsageMode::Read, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        };
        sampled(chain);
        if (in.gbufDepthHalf) {
            sampled(in.gbufDepthHalf);
        }
        if (in.gbufNormalHalf) {
            sampled(in.gbufNormalHalf);
        }
        usages.buffer(in.draws, rg::UsageMode::Read, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        if (in.csmData && in.csmData->id != rg::kInvalidHandle) {
            usages.buffer(*in.csmData, rg::UsageMode::Read, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                          VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        }
        for (const rg::TextureHandle depth : in.csmDepth) {
            if (depth.id != rg::kInvalidHandle) {
                usages.texture(depth, rg::UsageMode::Read, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                               VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDepthAll);
            }
        }
        const bool taaTargets = in.taaTransparent && static_cast<bool>(in.glassVelocity) &&
                                static_cast<bool>(in.glassReactive);
        if (taaTargets) {
            constexpr VkPipelineStageFlags2 kColorOut = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            usages.texture(in.glassVelocity, rg::UsageMode::Write, kColorOut, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kColorAll);
            usages.texture(in.glassReactive, rg::UsageMode::Write, kColorOut, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kColorAll);
        }

        graph.addPass(second ? "transparent_glass_near" : "transparent_glass", std::move(usages),
                      [this, in, globals, extent, chain, mipLevels, noDraws, second, taaTargets](
                          VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          if (noDraws(ctx) && !taaTargets) {
                              return;
                          }
                          const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>();
                          const uint32_t slot = rt != nullptr ? rt->frameSlot : 0U;
                          const VkDeviceAddress drawPtr = ctx.bufferAddress(in.draws);
                          const uint32_t drawCount = rt != nullptr ? rt->transparent.drawCount : in.drawCount;
                          const VkDeviceAddress globalsAddress = rt != nullptr ? rt->transparent.globals : globals;
                          const GlassLayerRange range = glassLayerRange(drawCount, in.hasGlass && !in.rtRefraction,
                                                                        second);
                          if (range.empty() && !taaTargets) {
                              return;
                          }
                          const uint32_t first = range.first;
                          const uint32_t last = range.last;
                          const VkImageView colorView = ctx.view(in.hdr);
                          const VkImageView depthView = ctx.view(in.depth);
                          const VkRenderingAttachmentInfo color{
                              .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                              .imageView = colorView,
                              .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                              .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                              .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                          };
                          const VkRenderingAttachmentInfo depth{
                              .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                              .imageView = depthView,
                              .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                              .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                              .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                          };
                          const VkRenderingAttachmentInfo velocityAttachment{
                              .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                              .imageView = taaTargets ? ctx.view(in.glassVelocity) : VK_NULL_HANDLE,
                              .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                              .loadOp = second ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
                              .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                              .clearValue = {.color = {.float32 = {0.0F, 0.0F, 0.0F, 0.0F}}},
                          };
                          VkRenderingAttachmentInfo reactiveAttachment = velocityAttachment;
                          reactiveAttachment.imageView = taaTargets ? ctx.view(in.glassReactive) : VK_NULL_HANDLE;
                          const std::array<VkRenderingAttachmentInfo, 3> colors{color, velocityAttachment,
                                                                               reactiveAttachment};
                          const VkRenderingInfo rendering{
                              .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                              .renderArea = {.offset = {.x = 0, .y = 0}, .extent = extent},
                              .layerCount = 1,
                              .colorAttachmentCount = taaTargets ? 3U : 1U,
                              .pColorAttachments = colors.data(),
                              .pDepthAttachment = &depth,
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
                          const VkDescriptorSet set = bindless_->set();
                          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bindless_->pipelineLayout(), 0,
                                                  1, &set, 0, nullptr);
                          const uint32_t maxMeshlets = std::max(maxMeshlets_[slot % kFramesInFlight], 1U);
                          const auto& modes = blendModes_[slot % kFramesInFlight];
                          for (uint32_t i = first; i < last; ++i) {
                              TransparentPush push{};
                              push.globals = {globalsAddress};
                              push.draws = {drawPtr};
                              push.draw_index = i;
                              push.scene_color_slot = ctx.sampledSlot(chain);
                              push.scene_color_mips = mipLevels;
                              push.scene_color_sampler_slot = samplerSlot_;
                              push.depth_slot = 0;
                              push.gbuf_depth_slot = in.gbufDepthHalf ? ctx.sampledSlot(in.gbufDepthHalf) : 0;
                              push.gbuf_normal_slot = in.gbufNormalHalf ? ctx.sampledSlot(in.gbufNormalHalf) : 0;
                              push.shadow_slot = in.shadowSlot;
                              push.shadow_scale = in.shadowScale;
                              push.csm = {rt != nullptr && rt->csm.data != 0 ? rt->csm.data : in.csmAddress};
                              push.rt_refraction = in.rtRefraction ? 1U : 0U;
                              push.rt_reflection = in.rtReflection ? 1U : 0U;
                              push.reflection_cut = in.reflectionCut;
                              push.max_transmissive = in.maxTransmissive;
                              push.thickness_scale = in.thicknessScale;
                              push.refraction = in.refraction;
                              push.leak_tolerance = in.leakTolerance;
                              push.max_distance = in.maxDistance;
                              const uint32_t mode = i < modes.size() ? modes[i] : BLEND_MODE_OPAQUE;
                              vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                (taaTargets ? glassPipelinesTaa_ : glassPipelines_)
                                                    [std::min<uint32_t>(mode, 5U)]
                                                        .get());
                              vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0,
                                                 sizeof(push), &push);
                              vkCmdDrawMeshTasksEXT(cmd, maxMeshlets, 1, 1);
                          }
                          vkCmdEndRendering(cmd);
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
