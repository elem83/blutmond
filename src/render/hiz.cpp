#include "render/hiz.hpp"

#include <cassert>
#include <print>

using vkw::chk;

auto Hiz::imageDesc(VkExtent2D renderExtent) -> ImageDesc {
    const uint2 size{hizDimension(renderExtent.width), hizDimension(renderExtent.height)};
    return {.format = kHizFormat,
            .extent = {.width = size.x, .height = size.y, .depth = 1},
            .mips = hizMipCount(size),
            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT};
}

Hiz::Hiz(frame::CreateMode mode, VkExtent2D renderExtent) : ctx_(nullptr), bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
    hiz.desc = imageDesc(renderExtent);
}

Hiz::Hiz(const Context& ctx, Bindless& bindless, VkExtent2D renderExtent)
    : ctx_(&ctx),
      bindless_(&bindless),
      counter_(createBuffer(ctx, (1 + (VkDeviceSize{HIZ_TILE} * HIZ_TILE)) * sizeof(uint32_t),
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device)) {
    const vkw::ShaderModule module = loadShader(ctx, "gen_hiz");
    pipeline_ = createComputePipeline(ctx, bindless, module.get(), "genHiz", false);
    create(renderExtent);
}

Hiz::~Hiz() {
    if (bindless_ != nullptr) {  // declare mode owns no slots
        release();
    }
}

void Hiz::create(VkExtent2D renderExtent) {
    const uint2 size{hizDimension(renderExtent.width), hizDimension(renderExtent.height)};
    if (renderExtent.width > 2U * HIZ_MAX_DIMENSION || renderExtent.height > 2U * HIZ_MAX_DIMENSION) {
        std::println(
            stderr, "hiz: render size {}x{} exceeds {}; the pyramid is capped at {}x{} (texels cover more pixels)",
            renderExtent.width, renderExtent.height, 2U * HIZ_MAX_DIMENSION, HIZ_MAX_DIMENSION, HIZ_MAX_DIMENSION);
    }
    const uint32_t mips = hizMipCount(size);
    hiz = createImage(*ctx_, imageDesc(renderExtent));
    mipViews_.clear();
    storageIdx.clear();
    for (uint32_t m = 0; m < mips; ++m) {
        const VkImageViewCreateInfo ci{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = hiz.handle(),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = kHizFormat,
            .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                 .baseMipLevel = m,
                                 .levelCount = 1,
                                 .baseArrayLayer = 0,
                                 .layerCount = 1},
        };
        mipViews_.push_back(vkw::create<vkw::ImageView>(ctx_->device.get(), ci, vkCreateImageView));
        storageIdx.push_back(bindless_->addStorage(mipViews_.back().get()).value_or(0));
    }
    sampledSlot_ = bindless_->addSampled(hiz.view.get()).value_or(0);
}

void Hiz::release() {
    for (const uint32_t slot : storageIdx) {
        bindless_->removeStorage(slot);
    }
    storageIdx.clear();
    bindless_->remove(sampledSlot_);
    sampledSlot_ = 0;
}

void Hiz::resize(VkExtent2D renderExtent) {
    release();
    create(renderExtent);
}

void Hiz::record(rg::RenderGraph& graph, rg::TextureHandle hizHandle, rg::BufferHandle counterHandle,
                 rg::TextureHandle depth, VkExtent2D depthExtent, std::string_view label) {
    const std::string name{label};
    {
        rg::PassUsageVisitor usages;
        usages.buffer(counterHandle, rg::UsageMode::Write, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                      VK_ACCESS_2_TRANSFER_WRITE_BIT);
        graph.addPass(name + "_clear", std::move(usages),
                      [counterHandle](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          vkCmdFillBuffer(cmd, ctx.bufferHandle(counterHandle), 0, 4, 0);
                      });
    }

    // The counter address and the depth slot are resolved from this frame's imported handles.
    GenHizPush push{};
    push.counter = {counter_.addr};
    push.depth_slot = 0;
    push.mip_count = mipCount();
    push.hiz_size = size();
    push.src_size = {depthExtent.width, depthExtent.height};
    const uint2 groups{(size().x + HIZ_TILE - 1U) / HIZ_TILE, (size().y + HIZ_TILE - 1U) / HIZ_TILE};
    push.group_count = groups.x * groups.y;
    for (uint32_t m = 0; m < mipCount() && m < HIZ_MAX_MIPS; ++m) {
        if (m < storageIdx.size()) {
            push.mip_slot[m] = storageIdx[m];
        }
    }

    constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    rg::PassUsageVisitor usages;
    usages.texture(depth, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDepthAll);
    usages.texture(hizHandle, rg::UsageMode::ReadWrite, kCompute,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_IMAGE_LAYOUT_GENERAL,
                   {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = mipCount(),
                    .baseArrayLayer = 0,
                    .layerCount = 1});
    usages.buffer(counterHandle, rg::UsageMode::ReadWrite, kCompute,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    graph.addPass(name, std::move(usages),
                  [this, push, groups, counterHandle, depth](VkCommandBuffer cmd, const rg::PassContext& ctx) {
        GenHizPush pc = push;
        pc.counter = {ctx.bufferAddress(counterHandle)};
        pc.depth_slot = ctx.sampledSlot(depth);
        const VkDescriptorSet set = bindless_->set();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1, &set, 0,
                                nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.get());
        vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, groups.x, groups.y, 1);
    });
}
