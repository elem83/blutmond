#include "render/taa.hpp"

#include "frame/view_keys.hpp"

#include <cassert>

Taa::Taa(frame::CreateMode mode, VkExtent2D extent) : ctx_(nullptr), bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
    for (uint32_t i = 0; i < 2; ++i) {
        images_[i].desc = {.format = kTaaHistoryFormat,
                           .extent = {.width = extent.width, .height = extent.height, .depth = 1},
                           .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    }
}

Taa::Taa(const Context& ctx, Bindless& bindless, VkExtent2D extent) : ctx_(&ctx), bindless_(&bindless) {
    const vkw::ShaderModule module = loadShader(ctx, "taa");
    pipeline_ = createComputePipeline(ctx, bindless, module.get(), "taaResolve", false);
    // Linear, clamp to edge: the Catmull-Rom history taps are bilinear fetches.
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
    createImages(extent);
}

Taa::~Taa() {
    if (bindless_ != nullptr) {  // declare mode owns no slots
        releaseSlots();
    }
}

void Taa::createImages(VkExtent2D extent) {
    for (uint32_t i = 0; i < 2; ++i) {
        images_[i] = createImage(*ctx_, {.format = kTaaHistoryFormat,
                                         .extent = {.width = extent.width, .height = extent.height, .depth = 1},
                                         .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
        storage_[i] = bindless_->addStorage(images_[i].view.get()).value_or(0);
        sampled_[i] = bindless_->addSampled(images_[i].view.get()).value_or(0);
    }
}

void Taa::releaseSlots() {
    for (uint32_t i = 0; i < 2; ++i) {
        bindless_->removeStorage(storage_[i]);
        bindless_->remove(sampled_[i]);
        storage_[i] = 0;
        sampled_[i] = 0;
    }
}

void Taa::resize(VkExtent2D extent) {
    releaseSlots();
    createImages(extent);
}

auto Taa::historyDesc() const -> rg::TextureDesc {
    rg::TextureDesc desc;
    desc.format = kTaaHistoryFormat;
    desc.size = rg::SizeSpec::absolute(images_[0].desc.extent.width, images_[0].desc.extent.height);
    desc.usage = images_[0].desc.usage;
    return desc;
}

auto Taa::resourceSlot(const uint32_t index) const -> frame::ResourceSlot {
    const uint32_t i = index % 2U;
    return {.image = images_[i].handle(),
            .view = images_[i].view.get(),
            .sampledSlot = sampled_[i],
            .storageSlot = storage_[i]};
}

void Taa::record(rg::RenderGraph& graph, rg::TextureHandle hdr, rg::TextureHandle velocity, rg::TextureHandle depth,
                 const frame::HistoryFrame history, VkDeviceAddress globals,
                 rg::TextureHandle glassVelocity, rg::TextureHandle glassReactive) {
    const VkExtent2D extent = graph.referenceExtent();
    const uint32_t groupsX = (extent.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (extent.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;

    constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    rg::PassUsageVisitor usages;
    usages.texture(hdr, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    usages.texture(velocity, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    usages.texture(depth, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDepthAll);
    const bool transparentInputs = static_cast<bool>(glassVelocity) && static_cast<bool>(glassReactive);
    if (transparentInputs) {
        usages.texture(glassVelocity, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
        usages.texture(glassReactive, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    }
    usages.texture(history.read, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    usages.texture(history.write, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_IMAGE_LAYOUT_GENERAL, kColorAll);
    graph.addPass(
        "taa_resolve", std::move(usages),
        [this, hdr, velocity, depth, history, globals, groupsX, groupsY, glassVelocity, glassReactive,
         transparentInputs](VkCommandBuffer cmd, const rg::PassContext& ctx) {
            TaaPush push{};
            push.globals = {globals};
            push.hdr_slot = ctx.sampledSlot(hdr);
            push.velocity_slot = ctx.sampledSlot(velocity);
            push.depth_slot = ctx.sampledSlot(depth);
            push.history_slot = ctx.sampledSlot(history.read);
            push.out_slot = ctx.storageSlot(history.write);
            push.sampler_slot = samplerSlot_;
            push.flags = 0;
            if (transparentInputs) {
                push.velocity_transparent_slot = ctx.sampledSlot(glassVelocity);
                push.reactive_slot = ctx.sampledSlot(glassReactive);
                push.flags |= TAA_FLAG_TRANSPARENT;
            }
            if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                push.globals = {rt->taa.globals};
                if (rt->viewResources != nullptr &&
                    rt->viewResources->historyValid(frame::view_keys::kTaaHistory)) {
                    push.flags |= TAA_FLAG_HISTORY_VALID;
                }
            }
            const VkDescriptorSet set = bindless_->set();
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1, &set, 0,
                                    nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.get());
            vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            vkCmdDispatch(cmd, groupsX, groupsY, 1);
        });
}
