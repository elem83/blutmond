#include "render/bloom.hpp"


#include <algorithm>
#include <cassert>
#include <string>

using vkw::chk;

Bloom::Bloom(frame::CreateMode mode, gfx::Extent2D renderExtent) : bindless_(nullptr), renderExtent_(renderExtent) {
    assert(mode == frame::CreateMode::Declare);
}

Bloom::Bloom(const Context& ctx, Bindless& bindless, gfx::Extent2D renderExtent) : bindless_(&bindless) {
    const ShaderModule module = loadShader(ctx, "bloom");
    downPipeline_ = createComputePipeline(ctx, bindless, module, "bloomDown", false);
    upPipeline_ = createComputePipeline(ctx, bindless, module, "bloomUp", false);
    const SamplerDesc sci{
                                  .magFilter = gfx::Filter::Linear,
                                  .minFilter = gfx::Filter::Linear,
                                  .mipmapMode = gfx::MipmapMode::Nearest,
                                  .addressU = gfx::AddressMode::ClampToEdge,
                                  .addressV = gfx::AddressMode::ClampToEdge,
                                  .addressW = gfx::AddressMode::ClampToEdge,
                                  .maxLod = static_cast<float>(kBloomMaxMips)};
    sampler_ = createSampler(ctx, sci);
    samplerSlot_ = bindless.addSampler(sampler_);
    renderExtent_ = renderExtent;
}

Bloom::~Bloom() = default;

void Bloom::resize(gfx::Extent2D renderExtent) {
    renderExtent_ = renderExtent;
}

auto Bloom::chainDesc() const -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::relative(0.5F, 0.5F),
        .format = kBloomFormat,
        .mipLevels = mipCount(),
        .arrayLayers = 1,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
    };
}

void Bloom::record(rg::RenderGraph& graph, rg::TextureHandle chainHandle, rg::TextureHandle hdr,
                   DeviceRef<GlobalData> globals, std::optional<rg::BufferHandle> exposureState, bool karis) {
    constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
    const uint32_t levels = mipCount();
    const auto mipRange = [](uint32_t mip) {
        return gfx::SubresourceRange{.aspect = gfx::Aspect::Color,
                                       .baseMipLevel = mip,
                                       .mipLevelCount = 1,
                                       .baseArrayLayer = 0,
                                       .layerCount = 1};
    };
    const auto sampledGeneral = [&](rg::PassUsageVisitor& u, uint32_t mip) {
        u.texture(chainHandle, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                  gfx::ImageState::General, mipRange(mip));
    };
    const auto storageWrite = [&](rg::PassUsageVisitor& u, uint32_t mip) {
        u.texture(chainHandle, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                  gfx::ImageState::General, mipRange(mip));
    };
    // The chain is a transient: its bindless slots are resolved by the executor at record time.
    const auto addPass = [&](std::string name, const Pipeline& pipeline, const BloomPush& push,
                             rg::PassUsageVisitor usages, bool readsExposure, bool useHdrSrc, uint32_t dstMip,
                             bool srcIsChain) {
        if (readsExposure && exposureState) {
            usages.buffer(*exposureState, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
        }
        const gfx::Extent2D dst = {push.dst_size.x, push.dst_size.y};
        const uint32_t groupsX = (dst.width + BLOOM_GROUP_SIZE - 1U) / BLOOM_GROUP_SIZE;
        const uint32_t groupsY = (dst.height + BLOOM_GROUP_SIZE - 1U) / BLOOM_GROUP_SIZE;
        const Pipeline* pipelinePtr = &pipeline;
        graph.addPass(std::move(name), std::move(usages),
                      [this, pipelinePtr, push, groupsX, groupsY, hdr, useHdrSrc, chainHandle, dstMip,
                       srcIsChain](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                          BloomPush p = push;
                          const frame::FrameRuntime* rt0 = ctx.frame<frame::FrameRuntime>();
                          const frame::FrameRuntime* rt = rt0;
                          if (rt != nullptr) {
                              p.globals = {rt->bloom.globals};
                              if (rt->bloom.samplerSlot != 0) {
                                  p.sampler_slot = rt->bloom.samplerSlot;
                              }
                          }
                          p.dst_slot = ctx.storageSlot(chainHandle, dstMip);
                          if (useHdrSrc) {
                              p.src_slot = ctx.sampledSlot(hdr);
                              const gfx::Extent2D src = ctx.extent(hdr);
                              p.src_size = {src.width, src.height};
                          } else if (srcIsChain) {
                              p.src_slot = ctx.sampledSlot(chainHandle);
                          }
                          cmd.bindBindless(gfx::BindPoint::Compute);
                          cmd.bindPipeline(*pipelinePtr);
                          cmd.pushConstants({reinterpret_cast<const std::byte*>(&p), sizeof(p)});
                          cmd.dispatch(groupsX, groupsY, 1);
                      });
    };

    for (uint32_t m = 0; m < levels; ++m) {
        BloomPush push{};
        push.globals = {globals};
        push.src_mip = m == 0 ? 0U : m - 1U;
        push.sampler_slot = samplerSlot_;
        push.dst_size = {mipExtent(m).width, mipExtent(m).height};
        rg::PassUsageVisitor usages;
        bool useHdrSrc = false;
        if (m == 0) {
            useHdrSrc = true;
            push.src_slot = 0;
            push.flags = karis ? BLOOM_FLAG_KARIS : 0U;
            usages.texture(hdr, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                           gfx::ImageState::ShaderReadOnly, kColorAll);
        } else {
            push.src_size = {mipExtent(m - 1).width, mipExtent(m - 1).height};
            sampledGeneral(usages, m - 1);
        }
        storageWrite(usages, m);
        addPass("bloom_down" + std::to_string(m), downPipeline_, push, std::move(usages), m == 0 && karis, useHdrSrc, m,
                m != 0);
    }
    for (uint32_t m = levels - 1; m-- > 0;) {
        BloomPush push{};
        push.src_mip = m + 1U;
        push.src_size = {mipExtent(m + 1).width, mipExtent(m + 1).height};
        push.dst_size = {mipExtent(m).width, mipExtent(m).height};
        push.sampler_slot = samplerSlot_;
        push.blend = bloomUpsampleBlend(m, levels);
        rg::PassUsageVisitor usages;
        sampledGeneral(usages, m + 1);
        usages.texture(chainHandle, rg::UsageMode::ReadWrite, kCompute,
                       gfx::Access::ShaderStorageRead | gfx::Access::ShaderStorageWrite,
                       gfx::ImageState::General, mipRange(m));
        addPass("bloom_up" + std::to_string(m), upPipeline_, push, std::move(usages), false, false, m, true);
    }
}
