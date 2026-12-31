#include "render/hiz.hpp"

#include <algorithm>
#include <cassert>
#include <print>

using vkw::chk;

auto Hiz::imageDesc(gfx::Extent2D renderExtent) -> ImageDesc {
    const uint2 size{hizDimension(renderExtent.width), hizDimension(renderExtent.height)};
    return {.format = kHizFormat,
            .extent = {.width = size.x, .height = size.y, .depth = 1},
            .mips = hizMipCount(size),
            .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc |
                     gfx::ImageUsage::TransferDst};
}

Hiz::Hiz(frame::CreateMode mode, gfx::Extent2D renderExtent) : ctx_(nullptr), bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
    hiz.desc = imageDesc(renderExtent);
}

Hiz::Hiz(const Context& ctx, Bindless& bindless, gfx::Extent2D renderExtent)
    : ctx_(&ctx),
      bindless_(&bindless),
      counter_(createBuffer(ctx, (1 + (gfx::DeviceSize{HIZ_TILE} * HIZ_TILE)) * sizeof(uint32_t),
                            gfx::BufferUsage::Storage, MemKind::Device)) {
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, counter_, counterSlot_);
    const ShaderModule module = loadShader(ctx, "gen_hiz");
    pipeline_ = createComputePipeline(ctx, bindless, module, "genHiz", false);
    tailPipeline_ = createComputePipeline(ctx, bindless, module, "genHizTail", false);
    create(renderExtent);
}

Hiz::~Hiz() {
    if (bindless_ != nullptr) {  // declare mode owns no slots
        release();
    }
}

void Hiz::create(gfx::Extent2D renderExtent) {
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
        mipViews_.push_back(createImageViewRange(*ctx_, hiz, hiz.desc, m, 1));
        storageIdx.push_back(bindless_->addStorage(mipViews_.back()).value_or(0));
    }
    sampledSlot_ = bindless_->addSampled(hiz.view).value_or(0);
}

void Hiz::release() {
    for (const uint32_t slot : storageIdx) {
        bindless_->removeStorage(slot);
    }
    storageIdx.clear();
    bindless_->remove(sampledSlot_);
    sampledSlot_ = 0;
}

void Hiz::resize(gfx::Extent2D renderExtent) {
    release();
    create(renderExtent);
}

void Hiz::record(rg::RenderGraph& graph, rg::TextureHandle hizHandle, rg::BufferHandle counterHandle,
                 rg::TextureHandle depth, gfx::Extent2D depthExtent, std::string_view label) {
    (void)counterHandle;
    const std::string name{label};

    GenHizPush push{};
    push.counter = {.slot = counterSlot_, .elem = 0};
    push.depth_slot = 0;
    push.mip_count = mipCount();
    push.hiz_size = size();
    push.src_size = {depthExtent.width, depthExtent.height};
    const uint2 groups{(size().x + 15U) / 16U, (size().y + 15U) / 16U};
    push.group_count = groups.x * groups.y;
    for (uint32_t m = 0; m < mipCount() && m < HIZ_MAX_MIPS; ++m) {
        if (m < storageIdx.size()) {
            push.mip_slot[m] = storageIdx[m];
        }
    }

    constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
    {
        rg::PassUsageVisitor usages;
        usages.texture(depth, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kDepthAll);
        usages.texture(hizHandle, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                       gfx::ImageState::General,
                       {.aspect = gfx::Aspect::Color,
                        .baseMipLevel = 0,
                        .mipLevelCount = std::min(5U, mipCount()),
                        .baseArrayLayer = 0,
                        .layerCount = 1});
        graph.addPass(name, std::move(usages),
                      [this, push, groups, depth](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                          GenHizPush pc = push;
                          pc.depth_slot = ctx.sampledSlot(depth);
                          cmd.bindBindless(gfx::BindPoint::Compute);
                          cmd.bindPipeline(pipeline_);
                          cmd.pushConstants({reinterpret_cast<const std::byte*>(&pc), sizeof(pc)});
                          cmd.dispatch(groups.x, groups.y, 1);
                      });
    }
    if (mipCount() > 5U) {
        rg::PassUsageVisitor usages;
        usages.texture(hizHandle, rg::UsageMode::ReadWrite, kCompute,
                       gfx::Access::ShaderStorageRead | gfx::Access::ShaderStorageWrite,
                       gfx::ImageState::General,
                       {.aspect = gfx::Aspect::Color,
                        .baseMipLevel = 4,
                        .mipLevelCount = mipCount() - 4U,
                        .baseArrayLayer = 0,
                        .layerCount = 1});
        graph.addPass(name + "_tail", std::move(usages),
                      [this, push](gfx::CommandEncoder& cmd, const rg::PassContext&) {
                          GenHizPush pc = push;
                          cmd.bindBindless(gfx::BindPoint::Compute);
                          cmd.bindPipeline(tailPipeline_);
                          cmd.pushConstants({reinterpret_cast<const std::byte*>(&pc), sizeof(pc)});
                          cmd.dispatch(1, 1, 1);
                      });
    }
}
