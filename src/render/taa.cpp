#include "render/taa.hpp"

#include "frame/view_keys.hpp"

#include <cassert>

Taa::Taa(frame::CreateMode mode, gfx::Extent2D extent) : ctx_(nullptr), bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
    for (uint32_t i = 0; i < 2; ++i) {
        images_[i].desc = {.format = kTaaHistoryFormat,
                           .extent = {.width = extent.width, .height = extent.height, .depth = 1},
                           .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled |
                                    gfx::ImageUsage::TransferSrc};
    }
}

Taa::Taa(const Context& ctx, Bindless& bindless, gfx::Extent2D extent) : ctx_(&ctx), bindless_(&bindless) {
    const ShaderModule module = loadShader(ctx, "taa");
    pipeline_ = createComputePipeline(ctx, bindless, module, "taaResolve", false);
    // Linear, clamp to edge: the Catmull-Rom history taps are bilinear fetches.
    const SamplerDesc sci{
                                  .magFilter = gfx::Filter::Linear,
                                  .minFilter = gfx::Filter::Linear,
                                  .mipmapMode = gfx::MipmapMode::Nearest,
                                  .addressU = gfx::AddressMode::ClampToEdge,
                                  .addressV = gfx::AddressMode::ClampToEdge,
                                  .addressW = gfx::AddressMode::ClampToEdge,
                                  .maxLod = 0.0F};
    sampler_ = createSampler(ctx, sci);
    samplerSlot_ = bindless.addSampler(sampler_);
    createImages(extent);
}

Taa::~Taa() {
    if (bindless_ != nullptr) {  // declare mode owns no slots
        releaseSlots();
    }
}

void Taa::createImages(gfx::Extent2D extent) {
    for (uint32_t i = 0; i < 2; ++i) {
        images_[i] = createImage(*ctx_, {.format = kTaaHistoryFormat,
                                         .extent = {.width = extent.width, .height = extent.height, .depth = 1},
                                         .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled |
                                                  gfx::ImageUsage::TransferSrc});
        storage_[i] = bindless_->addStorage(images_[i].view).value_or(0);
        sampled_[i] = bindless_->addSampled(images_[i].view).value_or(0);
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

void Taa::resize(gfx::Extent2D extent) {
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
    return {.image = &images_[i],
            .view = images_[i].view,
            .sampledSlot = sampled_[i],
            .storageSlot = storage_[i]};
}

void Taa::record(rg::RenderGraph& graph, rg::TextureHandle hdr, rg::TextureHandle velocity, rg::TextureHandle depth,
                 const frame::HistoryFrame history, DeviceRef<GlobalData> globals,
                 rg::TextureHandle glassVelocity, rg::TextureHandle glassReactive) {
    const gfx::Extent2D extent = graph.referenceExtent();
    const uint32_t groupsX = (extent.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (extent.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;

    constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
    rg::PassUsageVisitor usages;
    usages.texture(hdr, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                   gfx::ImageState::ShaderReadOnly, kColorAll);
    usages.texture(velocity, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                   gfx::ImageState::ShaderReadOnly, kColorAll);
    usages.texture(depth, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                   gfx::ImageState::ShaderReadOnly, kDepthAll);
    const bool transparentInputs = static_cast<bool>(glassVelocity) && static_cast<bool>(glassReactive);
    if (transparentInputs) {
        usages.texture(glassVelocity, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kColorAll);
        usages.texture(glassReactive, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kColorAll);
    }
    usages.texture(history.read, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                   gfx::ImageState::ShaderReadOnly, kColorAll);
    usages.texture(history.write, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                   gfx::ImageState::General, kColorAll);
    graph.addPass(
        "taa_resolve", std::move(usages),
        [this, hdr, velocity, depth, history, globals, groupsX, groupsY, glassVelocity, glassReactive,
         transparentInputs](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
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
            cmd.bindBindless(gfx::BindPoint::Compute);
            cmd.bindPipeline(pipeline_);
            cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
            cmd.dispatch(groupsX, groupsY, 1);
        });
}
