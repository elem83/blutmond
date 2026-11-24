#include "render/gtao.hpp"

#include "gfx/pipelines.hpp"
#include "shared/shading.inl"

#include <algorithm>
#include <cassert>
#include <string>

namespace {

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

}  // namespace

Gtao::Gtao(const Context& ctx, Bindless& bindless, VkExtent2D extent, uint32_t scale)
    : bindless_(&bindless), scale_(std::clamp(scale, 1U, 2U)) {
    const vkw::ShaderModule module = loadShader(ctx, "gtao");
    prefilter_ = createComputePipeline(ctx, bindless, module.get(), "gtaoPrefilter", false);
    main_ = createComputePipeline(ctx, bindless, module.get(), "gtaoMain", false);
    denoise_ = createComputePipeline(ctx, bindless, module.get(), "gtaoDenoise", false);
    renderExtent_ = extent;
    const VkExtent2D working = workingExtent();
    mipCount_ = std::min(kGtaoDepthMipLevels, mipCount({.width = working.width, .height = working.height, .depth = 1}));
}

Gtao::Gtao(frame::CreateMode mode, VkExtent2D extent, uint32_t scale)
    : bindless_(nullptr), scale_(std::clamp(scale, 1U, 2U)) {
    assert(mode == frame::CreateMode::Declare);
    renderExtent_ = extent;
    const VkExtent2D working = workingExtent();
    mipCount_ = std::min(kGtaoDepthMipLevels, mipCount({.width = working.width, .height = working.height, .depth = 1}));
}

Gtao::~Gtao() = default;

void Gtao::resize(VkExtent2D extent) {
    renderExtent_ = extent;
    const VkExtent2D working = workingExtent();
    mipCount_ = std::min(kGtaoDepthMipLevels, mipCount({.width = working.width, .height = working.height, .depth = 1}));
}

auto Gtao::depthDesc() const -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::divided(scale_),
        .format = kGtaoDepthFormat,
        .mipLevels = mipCount_,
        .arrayLayers = 1,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
}

auto Gtao::termDesc() const -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::divided(scale_),
        .format = kGtaoTermFormat,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
}

auto Gtao::edgesDesc() const -> rg::TextureDesc {
    return termDesc();
}

auto Gtao::record(rg::RenderGraph& graph, const GtaoRgInputs& in, VkDeviceAddress globals,
                  const GtaoSettings& settings, const std::function<void(uint32_t)>& stageDone) -> rg::TextureHandle {
    const VkExtent2D size = workingExtent();
    const GtaoQuality quality = gtaoQuality(settings.quality);
    const uint32_t denoisePasses = std::min(settings.denoise, kGtaoMaxDenoise);

    GtaoPush base{};
    base.globals = {globals};
    base.normal_slot = 0;           // the transient geometric normals: resolved per pass from ctx
    base.mip_count = mipCount_;
    base.scale = scale_;
    base.size = {size.width, size.height};
    base.slices = quality.slices;
    base.steps = quality.steps;
    base.radius = std::max(settings.radius, 1.0e-3F);
    base.falloff = std::clamp(settings.falloff, 0.01F, 1.0F);
    base.final_power = settings.finalPower;
    base.thin_occluder = std::clamp(settings.thinOccluder, 0.0F, 0.7F);
    const uint32_t groups16X = (size.width + 15U) / 16U;
    const uint32_t groups16Y = (size.height + 15U) / 16U;
    const uint32_t groupsX = (size.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (size.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;

    const rg::TextureHandle depth = in.depth;
    const auto runtimeBase = [base, depth](const rg::PassContext& ctx) {
        GtaoPush push = base;
        push.depth_slot = ctx.sampledSlot(depth);
        if (const frame::FrameRuntime* runtime = ctx.frame<frame::FrameRuntime>(); runtime != nullptr) {
            push.globals = {runtime->gtao.globals};
            if (runtime->gtao.extent.width != 0) {
                push.size = {runtime->gtao.extent.width, runtime->gtao.extent.height};
            }
            push.scale = runtime->gtao.scale;
            push.radius = std::max(runtime->gtao.radius, 1.0e-3F);
            push.falloff = std::clamp(runtime->gtao.falloff, 0.01F, 1.0F);
            push.final_power = runtime->gtao.finalPower;
            push.thin_occluder = std::clamp(runtime->gtao.thinOccluder, 0.0F, 0.7F);
        }
        return push;
    };

    const auto addDispatch = [&](const char* name, rg::PassUsageVisitor usages, vkw::Pipeline& pipeline,
                                 const std::function<GtaoPush(const rg::PassContext&)>& makePush, uint32_t dispatchX,
                                 uint32_t dispatchY) {
        graph.addPass(name, std::move(usages),
                      [this, pipe = pipeline.get(), dispatchX, dispatchY, makePush](VkCommandBuffer cmd,
                                                                                   const rg::PassContext& ctx) {
                          const GtaoPush push = makePush(ctx);
                          const VkDescriptorSet set = bindless_->set();
                          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0,
                                                  1, &set, 0, nullptr);
                          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                          vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push),
                                             &push);
                          vkCmdDispatch(cmd, dispatchX, dispatchY, 1);
                      });
    };
    const auto sampled = [&](rg::PassUsageVisitor& usages, rg::TextureHandle handle,
                             VkImageSubresourceRange range) {
        usages.texture(handle, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
    };
    const auto storage = [&](rg::PassUsageVisitor& usages, rg::TextureHandle handle) {
        usages.texture(handle, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, kColorAll);
    };

    // 1. prefilter: depth -> mips 0..4
    {
        rg::PassUsageVisitor usages;
        sampled(usages, in.depth, kDepthAll);
        storage(usages, in.targets.depth);
        const rg::TextureHandle chain = in.targets.depth;
        const uint32_t mips = mipCount_;
        addDispatch(
            "gtao_prefilter", std::move(usages), prefilter_,
            [runtimeBase, chain, mips](const rg::PassContext& ctx) {
                GtaoPush push = runtimeBase(ctx);
                for (uint32_t m = 0; m < mips; ++m) {
                    push.mip_slot[m] = ctx.storageSlot(chain, m);
                }
                return push;
            },
            groups16X, groups16Y);
    }
    if (stageDone) {
        stageDone(0);
    }
    // 2. main: -> term[0], edges
    {
        const rg::TextureHandle chain = in.targets.depth;
        const rg::TextureHandle term = in.targets.term0;
        const rg::TextureHandle edges = in.targets.edges;
        rg::PassUsageVisitor usages;
        sampled(usages, in.targets.depth, kColorAll);
        sampled(usages, in.normal, kColorAll);
        storage(usages, in.targets.term0);
        storage(usages, in.targets.edges);
        addDispatch(
            "gtao_main", std::move(usages), main_,
            [runtimeBase, chain, term, edges, normal = in.normal](const rg::PassContext& ctx) {
                GtaoPush push = runtimeBase(ctx);
                push.normal_slot = ctx.sampledSlot(normal);
                push.src_slot = ctx.sampledSlot(chain);
                push.out_slot = ctx.storageSlot(term);
                push.out_edges_slot = ctx.storageSlot(edges);
                return push;
            },
            groupsX, groupsY);
    }
    if (stageDone) {
        stageDone(1);
    }
    const std::array<rg::TextureHandle, 2> handles{in.targets.term0, in.targets.term1};
    const uint32_t passes = std::max(denoisePasses, 1U);
    uint32_t src = 0;
    for (uint32_t i = 0; i < passes; ++i) {
        const bool last = i + 1 == passes;
        const uint32_t dst = src ^ 1U;
        const float beta = denoisePasses == 0 ? 1.0e4F : kGtaoDenoiseBlurBeta;
        const float denoiseBeta = last ? beta : beta / 5.0F;  // XeGTAO: the intermediate passes blur 5x less
        rg::PassUsageVisitor usages;
        sampled(usages, handles[src], kColorAll);
        sampled(usages, in.targets.edges, kColorAll);
        storage(usages, handles[dst]);
        // rg pass names must be unique.
        const std::string name = "gtao_denoise" + std::to_string(i);
        addDispatch(
            name.c_str(), std::move(usages), denoise_,
            [runtimeBase, src, dst, denoiseBeta, last, handles, edges = in.targets.edges](
                const rg::PassContext& ctx) {
                GtaoPush push = runtimeBase(ctx);
                push.src_slot = ctx.sampledSlot(handles[src]);
                push.edges_slot = ctx.sampledSlot(edges);
                push.out_slot = ctx.storageSlot(handles[dst]);
                push.final_apply = last ? 1U : 0U;
                push.denoise_beta = denoiseBeta;
                return push;
            },
            groupsX, groupsY);
        src = dst;
    }
    if (stageDone) {
        stageDone(2);
    }
    use_ = {.valid = true, .scale = scale_};
    return handles[src];
}
