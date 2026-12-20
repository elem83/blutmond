#include "render/tonemap.hpp"

#include <cassert>

namespace {

constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
// The bloom chain is read as the single mip/layer the composite samples.
constexpr gfx::SubresourceRange kBloomMip0{.aspect = gfx::Aspect::Color,
                                             .baseMipLevel = 0,
                                             .mipLevelCount = 1,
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

Tonemap::Tonemap(frame::CreateMode mode, gfx::Extent2D ldrExtent)
    : bindless_(nullptr), ldr_(nullptr), declareExtent_(ldrExtent) {
    assert(mode == frame::CreateMode::Declare);
}

Tonemap::Tonemap(const Context& ctx, Bindless& bindless, const ScreenImage& ldr) : bindless_(&bindless), ldr_(&ldr) {
    const ShaderModule module = loadShader(ctx, "tonemap");
    pipeline_ = createComputePipeline(ctx, bindless, module, "tonemap", false);
    createSlot();
}

Tonemap::~Tonemap() {
    if (bindless_ != nullptr) {  // declare mode owns no slot
        releaseSlot();
    }
}

void Tonemap::createSlot() {
    ldrSlot_ = bindless_->addStorage(ldr_->view()).value_or(0);
    ldrSampledSlot_ = bindless_->addSampled(ldr_->view()).value_or(0);
}

void Tonemap::releaseSlot() {
    bindless_->removeStorage(ldrSlot_);
    bindless_->remove(ldrSampledSlot_);
    ldrSlot_ = 0;
    ldrSampledSlot_ = 0;
}

void Tonemap::resize(gfx::Extent2D /*extent*/) {
    releaseSlot();
    createSlot();
}

void Tonemap::record(rg::RenderGraph& graph, rg::TextureHandle ldr, rg::TextureHandle hdr, DeviceRef<GlobalData> globals,
                     std::optional<rg::BufferHandle> exposureState, const TonemapRgAux& aux) {
    const bool bloomOn = aux.bloom && aux.bloomStrength > 0.0F;
    const gfx::Extent2D size = ldr_ != nullptr ? ldr_->extent() : declareExtent_;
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
                                   .access = gfx::Access::ShaderSampledRead,
                                   .layout = gfx::ImageState::General,
                                   .range = kBloomMip0};
    }
    if (exposureState) {
        params.exposure = rg::BufRead{
            .handle = *exposureState, .stage = kCompute, .access = gfx::Access::ShaderStorageRead};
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
            gfx::CommandEncoder& cmd = ctx.cmd();
            cmd.bindBindless(gfx::BindPoint::Compute);
            cmd.bindPipeline(pipeline_);
            cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
            cmd.dispatch(groupsX, groupsY, 1);
        });
}
