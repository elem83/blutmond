#include "render/transmittance.hpp"

#include "gfx/pipelines.hpp"
#include "shared/shading.inl"

#include <algorithm>
#include <cassert>
#include <utility>

namespace {

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

auto imageDesc(VkExtent2D extent) -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::Absolute(extent.width, extent.height),
        .format = kTransmittanceFormat,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    };
}

}  // namespace

Transmittance::Transmittance(frame::CreateMode mode) {
    assert(mode == frame::CreateMode::Declare);
}

Transmittance::Transmittance(const Context& ctx, Bindless& bindless) : bindless_(&bindless) {
    const vkw::ShaderModule module = loadShader(ctx, "shadow_transmittance");
    tracePipeline_ = createComputePipeline(ctx, bindless, module.get(), "transmittanceTrace", false);
    filterPipeline_ = createComputePipeline(ctx, bindless, module.get(), "transmittanceFilter", false);
}

Transmittance::~Transmittance() = default;

auto Transmittance::record(rg::RenderGraph& graph, const TransmittanceRgInputs& in, VkDeviceAddress globals,
                           VkExtent2D extent, uint32_t scale, uint32_t rays, uint32_t maxGlassLayers)
    -> rg::TextureHandle {
    const VkExtent2D size = transmittanceExtent(extent, scale);
    const uint32_t groupsX = (size.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (size.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;

    const rg::TextureHandle raw = graph.createTexture(imageDesc(size), "shadow.transmittance_raw");
    const rg::TextureHandle filtered = graph.createTexture(imageDesc(size), "shadow.transmittance");

    const auto pushFor = [in, globals, scale, rays, maxGlassLayers](const rg::PassContext& ctx, rg::TextureHandle dst,
                                                                    rg::TextureHandle src) {
        TransmittancePush push{};
        push.globals = {globals};
        push.head = {ctx.bufferAddress(in.meshlets)};
        push.visbuffer_slot = ctx.sampledSlot(in.visbuffer);
        push.depth_slot = ctx.sampledSlot(in.depth);
        push.in_slot = src.id != 0 ? ctx.sampledSlot(src) : 0U;
        push.out_slot = ctx.storageSlot(dst);
        push.scale = scale;
        push.rays = std::max(rays, 1U);
        push.max_glass_layers = maxGlassLayers;
        return push;
    };
    const auto dispatch = [this](VkCommandBuffer cmd, vkw::Pipeline& pipeline, const TransmittancePush& push,
                                 uint32_t gx, uint32_t gy) {
        const VkDescriptorSet set = bindless_->set();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1, &set, 0,
                                nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.get());
        vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, gx, gy, 1);
    };

    {
        rg::PassUsageVisitor usages;
        usages.texture(in.visbuffer, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        usages.buffer(in.meshlets, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        usages.texture(raw, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, kColorAll);
        graph.addPass("transmittance_trace", std::move(usages),
                      [this, in, raw, groupsX, groupsY, pushFor, dispatch](VkCommandBuffer cmd,
                                                                           const rg::PassContext& ctx) {
                          dispatch(cmd, tracePipeline_, pushFor(ctx, raw, {}), groupsX, groupsY);
                      });
    }
    {
        rg::PassUsageVisitor usages;
        usages.texture(raw, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        usages.texture(in.depth, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        usages.texture(filtered, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, kColorAll);
        graph.addPass("transmittance_filter", std::move(usages),
                      [this, in, raw, filtered, groupsX, groupsY, pushFor, dispatch](
                          VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          dispatch(cmd, filterPipeline_, pushFor(ctx, filtered, raw), groupsX, groupsY);
                      });
    }

    use_ = {.valid = true, .image = filtered, .sampledSlot = 0, .scale = scale};
    return filtered;
}
