#include "render/tonemap.hpp"

#include <cassert>

namespace {

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
// The bloom chain is read as the single mip/layer the composite samples.
constexpr VkImageSubresourceRange kBloomMip0{.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                             .baseMipLevel = 0,
                                             .levelCount = 1,
                                             .baseArrayLayer = 0,
                                             .layerCount = 1};

struct TonemapParams {
    rg::TexRead hdr;
    rg::TexWrite ldr;
    std::optional<rg::TexRead> velocity;
    std::optional<rg::TexRead> bloom;
    std::optional<rg::BufRead> exposure;

    void visit(rg::PassUsageVisitor& visitor) const {
        hdr.visit(visitor);
        ldr.visit(visitor);
        if (velocity) {
            velocity->visit(visitor);
        }
        if (bloom) {
            bloom->visit(visitor);
        }
        if (exposure) {
            exposure->visit(visitor);
        }
    }
};

}  // namespace

Tonemap::Tonemap(frame::CreateMode mode, VkExtent2D ldrExtent)
    : bindless_(nullptr), ldr_(nullptr), declareExtent_(ldrExtent) {
    assert(mode == frame::CreateMode::Declare);
}

Tonemap::Tonemap(const Context& ctx, Bindless& bindless, const ScreenImage& ldr) : bindless_(&bindless), ldr_(&ldr) {
    const vkw::ShaderModule module = loadShader(ctx, "tonemap");
    pipeline_ = createComputePipeline(ctx, bindless, module.get(), "tonemap", false);
    createSlot();
}

Tonemap::~Tonemap() {
    if (bindless_ != nullptr) {  // declare mode owns no slot
        releaseSlot();
    }
}

void Tonemap::createSlot() {
    ldrSlot_ = bindless_->addStorage(ldr_->view()).value_or(0);
}

void Tonemap::releaseSlot() {
    bindless_->removeStorage(ldrSlot_);
    ldrSlot_ = 0;
}

void Tonemap::resize(VkExtent2D /*extent*/) {
    releaseSlot();
    createSlot();
}

void Tonemap::record(rg::RenderGraph& graph, rg::TextureHandle ldr, rg::TextureHandle hdr, VkDeviceAddress globals,
                     std::optional<rg::BufferHandle> exposureState, const TonemapRgAux& aux) {
    const bool bloomOn = aux.bloom && aux.bloomStrength > 0.0F;
    const VkExtent2D size = ldr_ != nullptr ? ldr_->extent() : declareExtent_;
    const uint32_t groupsX = (size.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (size.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;

    // Stage-less presets: the compute pass kind fills the stage as well as access/layout.
    TonemapParams params{
        .hdr = rg::sampled(hdr),
        .ldr = rg::storageWrite(ldr),
    };
    if (aux.velocity) {
        params.velocity = rg::sampled(*aux.velocity);
    }
    if (bloomOn) {
        params.bloom = rg::TexRead{.handle = *aux.bloom,
                                   .stage = kCompute,
                                   .access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                   .layout = VK_IMAGE_LAYOUT_GENERAL,
                                   .range = kBloomMip0};
    }
    if (exposureState) {
        params.exposure = rg::BufRead{
            .handle = *exposureState, .stage = kCompute, .access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
    }
    graph.addPass<TonemapParams>(
        "tonemap", rg::PassKind::Compute, std::move(params),
        [this, globals, aux, bloomOn, groupsX, groupsY](rg::PassContext& ctx, const TonemapParams& p) {
            TonemapPush push{};
            push.globals = {globals};
            if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                push.globals = {rt->tonemap.globals};
            }
            push.hdr_slot = ctx.sampledSlot(p.hdr.handle);
            push.velocity_slot = p.velocity ? ctx.sampledSlot(p.velocity->handle) : 0;
            push.ldr_slot = ctx.storageSlot(p.ldr.handle);
            if (bloomOn) {
                push.bloom_slot = ctx.sampledSlot(p.bloom->handle);
                push.bloom_sampler_slot = aux.bloomSamplerSlot;
                push.bloom_strength = aux.bloomStrength;
            }
            const VkCommandBuffer cmd = ctx.cmd();
            const VkDescriptorSet set = bindless_->set();
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1, &set, 0,
                                    nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.get());
            vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            vkCmdDispatch(cmd, groupsX, groupsY, 1);
        });
}
