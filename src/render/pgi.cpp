#include "render/pgi.hpp"

#include "frame/frame.hpp"
#include "frame/resources.hpp"
#include "frame/scene_keys.hpp"

#include <cmath>
#include <cstring>

#include "gfx/graph_exec.hpp"
#include "gfx/pipelines.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <format>
#include <glm/gtc/packing.hpp>
#include <print>
#include <vector>

using vkw::chk;

namespace {

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkAccessFlags2 kRead = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
constexpr VkAccessFlags2 kWrite = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

}  // namespace

Pgi::Pgi(const Context& ctx, Bindless& bindless, UploadContext& /*upload*/, VkExtent2D extent,
         const pgi::Settings& settings, const std::optional<pgi::SceneBounds>& bounds)
    : ctx_(&ctx), bindless_(&bindless), settings_(settings) {
    if (const auto err = pgi::validate(settings_)) {
        std::println(stderr, "{}; using the default PGI settings", *err);
        settings_ = pgi::Settings{};
    }
    probesPerCascade_ = static_cast<uint32_t>(settings_.grid.x * settings_.grid.y * settings_.grid.z);
    plan_ = pgi::planCascades(settings_, bounds);
    probeSlots_ = probesPerCascade_ * plan_.total();
    tilesX_ = std::min(probeSlots_, 128U);
    tilesY_ = (probeSlots_ + tilesX_ - 1U) / tilesX_;

    const uint32_t irrTile = PGI_IRR_RES + 2U;
    const uint32_t visTile = PGI_VIS_RES + 2U;
    constexpr VkImageUsageFlags kUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    irradiance = createImage(ctx, {.format = kPgiIrradianceFormat,
                                   .extent = {.width = tilesX_ * irrTile, .height = tilesY_ * irrTile, .depth = 1},
                                   .usage = kUsage});
    visibility = createImage(ctx, {.format = kPgiVisibilityFormat,
                                   .extent = {.width = tilesX_ * visTile, .height = tilesY_ * visTile, .depth = 1},
                                   .usage = kUsage});
    irrSampled_ = bindless.addSampled(irradiance.view.get()).value_or(0);
    visSampled_ = bindless.addSampled(visibility.view.get()).value_or(0);
    irrStorage_ = bindless.addStorage(irradiance.view.get()).value_or(0);
    visStorage_ = bindless.addStorage(visibility.view.get()).value_or(0);

    const VkSamplerCreateInfo sci{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                  .magFilter = VK_FILTER_LINEAR,
                                  .minFilter = VK_FILTER_LINEAR,
                                  .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                  .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .maxLod = 0.0F};
    sampler_ = vkw::create<vkw::Sampler>(ctx.device.get(), sci, vkCreateSampler);
    samplerSlot_ = bindless.addSampler(sampler_.get());

    probes_ = createBuffer(ctx, VkDeviceSize{probeSlots_} * sizeof(PgiProbeState), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           MemKind::Device);
    trace_ = createBuffer(ctx, VkDeviceSize{probeSlots_} * raysPerProbe() * sizeof(float4),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device);
    for (Buffer& b : data_) {
        b = createBuffer(ctx, sizeof(PgiData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::HostSequential);
    }

    const vkw::ShaderModule traceModule = loadShader(ctx, "pgi_trace");
    tracePipeline_ = createComputePipeline(ctx, bindless, traceModule.get(), "pgiTrace", false);
    const vkw::ShaderModule updateModule = loadShader(ctx, "pgi_update");
    updatePipeline_ = createComputePipeline(ctx, bindless, updateModule.get(), "pgiUpdate", false);
    const vkw::ShaderModule debugModule = loadShader(ctx, "pgi_debug");
    debugPipeline_ = createComputePipeline(ctx, bindless, debugModule.get(), "pgiDebugProbes", false);
    const vkw::ShaderModule evalModule = loadShader(ctx, "pgi_eval_screen");
    evalPipeline_ = createComputePipeline(ctx, bindless, evalModule.get(), "pgiEvalScreen", false);
    createScreenImage(extent);

    const double atlasMb = (static_cast<double>(irradiance.desc.extent.width) * irradiance.desc.extent.height * 8.0 +
                            static_cast<double>(visibility.desc.extent.width) * visibility.desc.extent.height * 4.0) /
                           (1024.0 * 1024.0);
    std::println(
        "pgi: {} cascades of {}x{}x{} probes ({} camera following, spacing {} m, doubling{}), {} probes, {} rays each, "
        "1/{} updated per frame, atlases {:.1f} MB "
        "(irradiance {}x{}, visibility {}x{}), trace buffer {:.1f} MB",
        plan_.total(), settings_.grid.x, settings_.grid.y, settings_.grid.z, plan_.followCount, settings_.spacing0,
        plan_.world ? std::format("; + the static world cascade, spacing {:.2f} m, window base ({}, {}, {})",
                                  plan_.worldSpacing, plan_.worldBase.x, plan_.worldBase.y, plan_.worldBase.z)
                    : std::string{},
        probeSlots_, raysPerProbe(), pgi::updatePeriod(settings_.updateFraction), atlasMb, irradiance.desc.extent.width,
        irradiance.desc.extent.height, visibility.desc.extent.width, visibility.desc.extent.height,
        static_cast<double>(trace_.size) / (1024.0 * 1024.0));
}

Pgi::Pgi(frame::CreateMode mode, VkExtent2D extent, const pgi::Settings& settings,
         const std::optional<pgi::SceneBounds>& bounds)
    : ctx_(nullptr), bindless_(nullptr), settings_(settings) {
    assert(mode == frame::CreateMode::Declare);
    if (const auto err = pgi::validate(settings_)) {
        settings_ = pgi::Settings{};
    }
    probesPerCascade_ = static_cast<uint32_t>(settings_.grid.x * settings_.grid.y * settings_.grid.z);
    plan_ = pgi::planCascades(settings_, bounds);
    probeSlots_ = probesPerCascade_ * plan_.total();
    tilesX_ = std::min(probeSlots_, 128U);
    tilesY_ = (probeSlots_ + tilesX_ - 1U) / tilesX_;
    const uint32_t irrTile = PGI_IRR_RES + 2U;
    const uint32_t visTile = PGI_VIS_RES + 2U;
    constexpr VkImageUsageFlags kUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    irradiance.desc = {.format = kPgiIrradianceFormat,
                       .extent = {.width = tilesX_ * irrTile, .height = tilesY_ * irrTile, .depth = 1},
                       .usage = kUsage};
    visibility.desc = {.format = kPgiVisibilityFormat,
                       .extent = {.width = tilesX_ * visTile, .height = tilesY_ * visTile, .depth = 1},
                       .usage = kUsage};
    const VkExtent2D half{.width = std::max(1U, (extent.width + 1U) / 2U),
                          .height = std::max(1U, (extent.height + 1U) / 2U)};
    giHalf.desc = {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                   .extent = {.width = half.width, .height = half.height, .depth = 1},
                   .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
}

void Pgi::createScreenImage(VkExtent2D extent) {
    const VkExtent2D half{.width = std::max(1U, (extent.width + 1U) / 2U),
                          .height = std::max(1U, (extent.height + 1U) / 2U)};
    giHalf = createImage(
        *ctx_, {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                .extent = {.width = half.width, .height = half.height, .depth = 1},
                .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
    giSampled_ = bindless_->addSampled(giHalf.view.get()).value_or(0);
    giStorage_ = bindless_->addStorage(giHalf.view.get()).value_or(0);
}

void Pgi::releaseScreenImage() {
    bindless_->removeStorage(giStorage_);
    bindless_->remove(giSampled_);
    giStorage_ = 0;
    giSampled_ = 0;
}

void Pgi::resize(VkExtent2D extent) {
    releaseScreenImage();
    createScreenImage(extent);
}

Pgi::~Pgi() {
    if (bindless_ == nullptr) {  // declare mode owns no slots
        return;
    }
    releaseScreenImage();
    bindless_->removeStorage(irrStorage_);
    bindless_->removeStorage(visStorage_);
    bindless_->remove(irrSampled_);
    bindless_->remove(visSampled_);
}

auto Pgi::prepare(uint32_t ringSlot, const glm::vec3& camera) -> VkDeviceAddress {
    PgiData d{};
    d.probes = {probes_.addr};
    d.trace = {trace_.addr};
    d.grid_dim = settings_.grid;
    d.cascade_count = plan_.total();
    d.trace_res = settings_.traceRes;
    d.rays = raysPerProbe();
    d.update_period = pgi::updatePeriod(settings_.updateFraction);
    d.warm_updates = settings_.warmUpdates;
    d.tiles_x = tilesX_;
    d.tiles_y = tilesY_;
    d.probes_per_cascade = probesPerCascade_;
    d.irr_slot = irrSampled_;
    d.vis_slot = visSampled_;
    d.sampler_slot = samplerSlot_;
    d.irr_storage = irrStorage_;
    d.vis_storage = visStorage_;
    d.flags = (settings_.multiBounce ? PGI_FLAG_MULTIBOUNCE : 0U) | (frozen_ ? PGI_FLAG_FREEZE : 0U) |
              (settings_.relocate ? PGI_FLAG_RELOCATE : 0U) | (plan_.world ? PGI_FLAG_WORLD : 0U);
    d.hysteresis = settings_.hysteresis;
    d.vis_hysteresis = settings_.visHysteresis;
    d.normal_bias = settings_.normalBias;
    d.view_bias = settings_.viewBias;
    d.max_radiance = settings_.maxRadiance;
    d.gi_half_slot = giSampled_;
    d.gi_half_storage = giStorage_;
    d.ambient_fill = settings_.ambientFill;
    d.cascade_blend = PGI_CASCADE_BLEND;
    d.camera = camera;
    d.reloc_max = settings_.relocMax;
    d.reloc_min_front = settings_.relocMinFront;
    d.off_above = settings_.offAbove;
    d.on_below = settings_.onBelow;
    const pgi::Grid grid{.dim = settings_.grid, .cascades = plan_.followCount, .spacing0 = settings_.spacing0};
    for (uint32_t c = 0; c < plan_.followCount; ++c) {
        const float s = pgi::cascadeSpacing(grid, c);
        d.cascades[c] = {.base = pgi::windowBase(camera, s, settings_.grid),
                         .spacing = s,
                         .inv_spacing = 1.0F / s,
                         .max_dist = 2.0F * s};
    }
    if (plan_.world) {
        // The static scene cascade: its window never moves (no window step, no edge quantisation).
        const float s = plan_.worldSpacing;
        d.cascades[plan_.followCount] = {
            .base = plan_.worldBase, .spacing = s, .inv_spacing = 1.0F / s, .max_dist = 2.0F * s};
    }
    const Buffer& b = data_[ringSlot % kFramesInFlight];
    std::memcpy(b.mapped, &d, sizeof(d));
    flushBuffer(*ctx_, b, 0, sizeof(d));
    return b.addr;
}

void Pgi::record(rg::RenderGraph& graph, const PgiRgInputs& in, VkDeviceAddress globals) {
    constexpr VkPipelineStageFlags2 kTransfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    if (!cleared_) {
        cleared_ = true;
        rg::PassUsageVisitor usages;
        usages.texture(in.targets.irradiance, rg::UsageMode::Write, kTransfer, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, kColorAll);
        usages.texture(in.targets.visibility, rg::UsageMode::Write, kTransfer, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, kColorAll);
        usages.buffer(in.targets.probes, rg::UsageMode::Write, kTransfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        graph.addPass("pgi_clear", std::move(usages), [this](VkCommandBuffer cmd, const rg::PassContext&) {
            const VkClearColorValue zero{};
            const VkImageSubresourceRange range{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1};
            vkCmdClearColorImage(cmd, irradiance.handle(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
            vkCmdClearColorImage(cmd, visibility.handle(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
            vkCmdFillBuffer(cmd, probes_.handle(), 0, VK_WHOLE_SIZE, 0);
        });
    }

    const PgiPush basePush{.globals = {globals}};
    const auto dispatch = [this, basePush](VkCommandBuffer cmd, const rg::PassContext& ctx, VkPipeline pipeline) {
        PgiPush push = basePush;
        const frame::FrameRuntime* rt0 = ctx.frame<frame::FrameRuntime>();
            const frame::FrameRuntime* rt = rt0;
            if (rt != nullptr) {
            push.globals = {rt->pgi.globals};
        }
        const VkDescriptorSet set = bindless_->set();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1, &set, 0,
                                nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, probeSlots_, 1, 1);
    };

    {
        rg::PassUsageVisitor usages;
        usages.buffer(in.tlas, rg::UsageMode::Read, kCompute, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        usages.buffer(in.targets.probes, rg::UsageMode::Read, kCompute, kRead);
        usages.buffer(in.targets.trace, rg::UsageMode::Write, kCompute, kWrite);
        usages.texture(in.targets.irradiance, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        usages.texture(in.targets.visibility, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        graph.addPass("pgi_trace", std::move(usages),
                      [dispatch, pipe = tracePipeline_.get()](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          dispatch(cmd, ctx, pipe);
                      });
    }
    {
        rg::PassUsageVisitor usages;
        usages.buffer(in.targets.trace, rg::UsageMode::Read, kCompute, kRead);
        usages.buffer(in.targets.probes, rg::UsageMode::ReadWrite, kCompute, kRead | kWrite);
        usages.texture(in.targets.irradiance, rg::UsageMode::ReadWrite, kCompute, kRead | kWrite,
                       VK_IMAGE_LAYOUT_GENERAL, kColorAll);
        usages.texture(in.targets.visibility, rg::UsageMode::ReadWrite, kCompute, kRead | kWrite,
                       VK_IMAGE_LAYOUT_GENERAL, kColorAll);
        graph.addPass("pgi_update", std::move(usages),
                      [dispatch, pipe = updatePipeline_.get()](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          dispatch(cmd, ctx, pipe);
                      });
    }
    {
        const uint32_t groupsX = (giHalf.desc.extent.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
        const uint32_t groupsY = (giHalf.desc.extent.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
        rg::PassUsageVisitor usages;
        usages.buffer(in.targets.probes, rg::UsageMode::Read, kCompute, kRead);
        usages.texture(in.targets.irradiance, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        usages.texture(in.targets.visibility, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        usages.texture(in.gbufDepth, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        usages.texture(in.gbufNormal, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        usages.texture(in.targets.giHalf, rg::UsageMode::Write, kCompute, kWrite, VK_IMAGE_LAYOUT_GENERAL, kColorAll);
        graph.addPass("pgi_eval_screen", std::move(usages),
                      [this, basePush, groupsX, groupsY, depth = in.gbufDepth,
                       normal = in.gbufNormal](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          PgiPush pc = basePush;
                          const frame::FrameRuntime* rt0 = ctx.frame<frame::FrameRuntime>();
            const frame::FrameRuntime* rt = rt0;
            if (rt != nullptr) {
                              pc.globals = {rt->pgi.globals};
                          }
                          pc.gbuf_depth_slot = ctx.sampledSlot(depth);
                          pc.gbuf_normal_slot = ctx.sampledSlot(normal);
                          const VkDescriptorSet set = bindless_->set();
                          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1,
                                                  &set, 0, nullptr);
                          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, evalPipeline_.get());
                          vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(pc),
                                             &pc);
                          vkCmdDispatch(cmd, groupsX, groupsY, 1);
                      });
    }
}

void Pgi::recordDebugProbes(rg::RenderGraph& graph, VkDeviceAddress globals, rg::TextureHandle ldr, uint32_t ldrSlot,
                            rg::TextureHandle depth, rg::TextureHandle irradianceHandle, rg::BufferHandle probes,
                            uint32_t cascade) {
    const PgiDebugPush push{.globals = {globals}, .depth_slot = 0, .ldr_slot = ldrSlot, .cascade = cascade};
    const uint32_t groups = (probesPerCascade_ + PGI_GROUP_SIZE - 1U) / PGI_GROUP_SIZE;
    rg::PassUsageVisitor usages;
    usages.buffer(probes, rg::UsageMode::Read, kCompute, kRead);
    usages.texture(irradianceHandle, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    usages.texture(depth, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDepthAll);
    usages.texture(ldr, rg::UsageMode::ReadWrite, kCompute, kRead | kWrite, VK_IMAGE_LAYOUT_GENERAL, kColorAll);
    graph.addPass("pgi_debug_probes", std::move(usages),
                  [this, push, groups, depth](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                      PgiDebugPush pc = push;
                      pc.depth_slot = ctx.sampledSlot(depth);
                      const VkDescriptorSet set = bindless_->set();
                      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1,
                                              &set, 0, nullptr);
                      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, debugPipeline_.get());
                      vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
                      vkCmdDispatch(cmd, groups, 1, 1);
                  });
}

void Pgi::dumpStats(UploadContext& upload, const glm::vec3& focus, float radius, bool dumpRays,
                    const frame::FrameResources& resources) {
    const VkDeviceSize irrBytes = VkDeviceSize{irradiance.desc.extent.width} * irradiance.desc.extent.height * 8U;
    const Buffer irrBuf = createBuffer(*ctx_, irrBytes, 0, MemKind::Readback);
    const Buffer stateBuf = createBuffer(*ctx_, probes_.size, 0, MemKind::Readback);
    const Buffer traceBuf = createBuffer(*ctx_, trace_.size, 0, MemKind::Readback);
    rg::RenderGraph graph;
    graph.setReferenceExtent({irradiance.desc.extent.width, irradiance.desc.extent.height});
    rg::TextureDesc irrDesc;
    irrDesc.size = rg::SizeSpec::absolute(irradiance.desc.extent.width, irradiance.desc.extent.height);
    irrDesc.format = irradiance.desc.format;
    irrDesc.mipLevels = irradiance.desc.mips;
    irrDesc.arrayLayers = irradiance.desc.layers;
    irrDesc.samples = irradiance.desc.samples;
    irrDesc.usage = irradiance.desc.usage;
    irrDesc.aspect = aspectOf(irradiance.desc.format);
    irrDesc.flags = irradiance.desc.flags;
    irrDesc.tiling = irradiance.desc.tiling;
    const rg::TextureHandle irrHandle = graph.importTexture(irradiance.handle(), irrDesc,
                                                            {.view = irradiance.view.get()},
                                                            resources.state(frame::scene_keys::kPgiIrradiance),
                                                            "pgi_dump.irradiance");
    const rg::BufferHandle probesHandle = graph.importBuffer(
        probes_.handle(), {.size = probes_.size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
        resources.state(frame::scene_keys::kPgiProbes), "pgi_dump.probes");
    const rg::BufferHandle traceHandle = graph.importBuffer(
        trace_.handle(), {.size = trace_.size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
        resources.state(frame::scene_keys::kPgiTrace), "pgi_dump.trace");
    constexpr VkPipelineStageFlags2 kCopy = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    rg::PassUsageVisitor usages;
    usages.texture(irrHandle, rg::UsageMode::Read, kCopy, VK_ACCESS_2_TRANSFER_READ_BIT,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, kColorAll);
    usages.buffer(probesHandle, rg::UsageMode::Read, kCopy, VK_ACCESS_2_TRANSFER_READ_BIT);
    usages.buffer(traceHandle, rg::UsageMode::Read, kCopy, VK_ACCESS_2_TRANSFER_READ_BIT);
    graph.addPass(
        "pgi_dump", std::move(usages),
        [&](VkCommandBuffer cmd, const rg::PassContext&) {
            const VkBufferImageCopy region{
                .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
                .imageExtent = irradiance.desc.extent};
            vkCmdCopyImageToBuffer(cmd, irradiance.handle(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, irrBuf.handle(), 1,
                                   &region);
            const VkBufferCopy copy{.size = probes_.size};
            vkCmdCopyBuffer(cmd, probes_.handle(), stateBuf.handle(), 1, &copy);
            const VkBufferCopy copyTrace{.size = trace_.size};
            vkCmdCopyBuffer(cmd, trace_.handle(), traceBuf.handle(), 1, &copyTrace);
            const VkMemoryBarrier2 b{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                     .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                     .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                     .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                                     .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
            const VkDependencyInfo dep{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &b};
            vkCmdPipelineBarrier2(cmd, &dep);
        },
        {.sideEffect = true});
    auto compiled = graph.compile();
    if (!compiled) {
        std::println(stderr, "pgi: dump graph failed to compile: {}", compiled.error());
        std::exit(1);
    }
    rg::GraphExecutor executor(*ctx_, *bindless_);
    upload.immediateSubmit([&](VkCommandBuffer cmd) { executor.execute(*compiled, cmd, 0, 0); });
    invalidateBuffer(*ctx_, irrBuf);
    invalidateBuffer(*ctx_, stateBuf);
    invalidateBuffer(*ctx_, traceBuf);
    const auto* trace = static_cast<const float4*>(traceBuf.mapped);
    const uint32_t rays = raysPerProbe();
    const auto* states = static_cast<const PgiProbeState*>(stateBuf.mapped);
    const auto* texels = static_cast<const uint16_t*>(irrBuf.mapped);
    const uint32_t irrTile = PGI_IRR_RES + 2U;
    const pgi::Grid grid{.dim = settings_.grid, .cascades = plan_.followCount, .spacing0 = settings_.spacing0};
    const auto luma = [&](uint32_t slot) {
        // Mean over the interior texels of the probe's tile.
        const uint32_t tx = (slot % tilesX_) * irrTile;
        const uint32_t ty = (slot / tilesX_) * irrTile;
        double sum = 0.0;
        for (uint32_t y = 1; y <= PGI_IRR_RES; ++y) {
            for (uint32_t x = 1; x <= PGI_IRR_RES; ++x) {
                const size_t i = ((static_cast<size_t>(ty + y) * irradiance.desc.extent.width) + tx + x) * 4;
                sum += (0.2126 * static_cast<double>(glm::unpackHalf1x16(texels[i]))) +
                       (0.7152 * static_cast<double>(glm::unpackHalf1x16(texels[i + 1]))) +
                       (0.0722 * static_cast<double>(glm::unpackHalf1x16(texels[i + 2])));
            }
        }
        return sum / (PGI_IRR_RES * PGI_IRR_RES);
    };
    for (uint32_t c = 0; c < plan_.total(); ++c) {
        uint32_t usable = 0;
        uint32_t inside = 0;
        uint32_t stale = 0;
        uint32_t relocated = 0;
        uint32_t nearFront = 0;  // usable probes whose nearest front hit is below 0.1 spacing (hugging a wall)
        std::array<uint32_t, 5> badHist{};  // smoothed bad fraction of the non stale probes: 0 | (0, 0.05] | (0.05,
                                            // 0.15] | (0.15, 0.25] | > 0.25
        double lumSum = 0.0;
        double lumMax = 0.0;
        for (uint32_t i = 0; i < probesPerCascade_; ++i) {
            const uint32_t slot = (c * probesPerCascade_) + i;
            const PgiProbeState& st = states[slot];
            if ((st.info & PGI_AGE_MASK) == 0U) {
                ++stale;
            } else {
                const size_t bucket =
                    st.bad <= 0.0F ? 0U : (st.bad <= 0.05F ? 1U : (st.bad <= 0.15F ? 2U : (st.bad <= 0.25F ? 3U : 4U)));
                ++badHist[bucket];
                if (glm::dot(st.offset, st.offset) > 1e-8F) {
                    ++relocated;
                }
                if ((st.info & PGI_INFO_INSIDE) != 0U) {
                    ++inside;
                } else {
                    ++usable;
                    if (((st.info >> PGI_INFO_FRONT_SHIFT) & PGI_INFO_FRONT_MASK) < 7U) {  // 0.05 * 128
                        ++nearFront;
                    }
                    const double l = luma(slot);
                    lumSum += l;
                    lumMax = std::max(lumMax, l);
                }
            }
        }
        std::println(
            "pgi-dump: cascade {}: {} probes: {} usable, {} inside geometry, {} never updated; usable mean luminance "
            "{:.4f}, max {:.4f}",
            c, probesPerCascade_, usable, inside, stale, usable > 0 ? lumSum / usable : 0.0, lumMax);
        std::println(
            "pgi-dump: cascade {}: relocated {}, usable probes hugging a wall (nearest front hit < 0.05 spacing) {}; "
            "bad fraction histogram 0: {}, <=5%: {}, <=15%: {}, <=25%: {}, >25%: {}",
            c, relocated, nearFront, badHist[0], badHist[1], badHist[2], badHist[3], badHist[4]);
    }
    if (radius > 0.0F) {
        const float s = pgi::cascadeSpacing(grid, 0);
        const glm::ivec3 base = pgi::windowBase(focus, s, settings_.grid);
        for (int z = 0; z < settings_.grid.z; ++z) {
            for (int y = 0; y < settings_.grid.y; ++y) {
                for (int x = 0; x < settings_.grid.x; ++x) {
                    const glm::ivec3 lattice = base + glm::ivec3{x, y, z};
                    const glm::ivec3 stable = pgi::stableIndex(lattice, settings_.grid);
                    const uint32_t slot = static_cast<uint32_t>(
                        stable.x + (settings_.grid.x * (stable.y + (settings_.grid.y * stable.z))));
                    const PgiProbeState& st = states[slot];
                    const glm::vec3 pos = ((glm::vec3(lattice) + PGI_LATTICE_OFFSET) * s) +
                                          (st.lattice == lattice ? st.offset : glm::vec3{0.0F});
                    if (glm::length(pos - focus) > radius) {
                        continue;
                    }
                    const bool ok = st.lattice == lattice;
                    std::array<uint32_t, 4> count{};  // near hit (< 2 spacings), far hit, miss, back face
                    std::array<double, 4> lum{};
                    for (uint32_t r = 0; r < rays; ++r) {
                        const float4 t = trace[(static_cast<size_t>(slot) * rays) + r];
                        const size_t k = t.w < 0.0F ? 3U : (t.w >= 9999.0F ? 2U : (t.w >= 2.0F * s ? 1U : 0U));
                        ++count[k];
                        lum[k] += static_cast<double>((0.2126F * t.x) + (0.7152F * t.y) + (0.0722F * t.z));
                    }
                    const auto mean = [&](size_t k) { return count[k] > 0 ? lum[k] / count[k] : 0.0; };
                    if (dumpRays && glm::length(pos - focus) < 1.2F) {
                        for (uint32_t r = 0; r < rays; ++r) {
                            const float4 t = trace[(static_cast<size_t>(slot) * rays) + r];
                            const glm::vec3 dir =
                                pgi::octDecode((glm::vec2{static_cast<float>(r % settings_.traceRes),
                                                          static_cast<float>(r / settings_.traceRes)} +
                                                0.5F) /
                                               static_cast<float>(settings_.traceRes));
                            std::println(
                                "pgi-dump-ray: probe ({:.2f}, {:.2f}, {:.2f}) ray {} dir ({:+.2f}, {:+.2f}, {:+.2f}) "
                                "dist {:.2f} radiance ({:.4f}, {:.4f}, {:.4f})",
                                pos.x, pos.y, pos.z, r, dir.x, dir.y, dir.z, t.w, t.x, t.y, t.z);
                        }
                    }
                    std::println(
                        "pgi-dump:   probe ({:.2f}, {:.2f}, {:.2f}) offset ({:+.2f}, {:+.2f}, {:+.2f}) moves {} bad "
                        "{:.2f} front {:.2f}s {} age {} irradiance luminance {:.4f}; last trace: near hits {} (lum "
                        "{:.4f}), far hits {} (lum {:.4f}), misses {} (lum {:.4f}), back faces {}",
                        pos.x, pos.y, pos.z, ok ? st.offset.x : 0.0F, ok ? st.offset.y : 0.0F, ok ? st.offset.z : 0.0F,
                        st.info >> PGI_INFO_MOVES_SHIFT, st.bad,
                        static_cast<double>((st.info >> PGI_INFO_FRONT_SHIFT) & PGI_INFO_FRONT_MASK) / 128.0,
                        !ok ? "STALE" : ((st.info & PGI_INFO_INSIDE) != 0U ? "OFF" : "usable"), st.info & PGI_AGE_MASK,
                        luma(slot), count[0], mean(0), count[1], mean(1), count[2], mean(2), count[3]);
                }
            }
        }
    }
}
