#include "render/shading.hpp"

#include <cassert>
#include <cstdlib>

#include <array>
#include <print>

namespace {

auto optimalFeatures(const Context& ctx, VkFormat format) -> VkFormatFeatureFlags {
    VkFormatProperties2 props{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
    vkGetPhysicalDeviceFormatProperties2(ctx.phys, format, &props);
    return props.formatProperties.optimalTilingFeatures;
}

}  // namespace

Shading::Shading(const Context& ctx, Bindless& bindless, VkExtent2D /*extent*/, const bool transmittanceShadows)
    : bindless_(&bindless), transmittance_(transmittanceShadows) {
    const bool forceFallback = std::getenv("BLUTMOND_HDR_FALLBACK") != nullptr;
    const auto format = pickHdrFormat(forceFallback ? 0U : optimalFeatures(ctx, kHdrPreferredFormat),
                                      optimalFeatures(ctx, kHdrFallbackFormat));
    if (!format) {
        std::println(stderr,
                     "fatal: HDR target format: neither B10G11R11_UFLOAT nor R16G16B16A16_SFLOAT supports "
                     "STORAGE_IMAGE | SAMPLED_IMAGE "
                     "(optimalTilingFeatures) on this device");
        std::exit(1);
    }
    format_ = *format;
    if (format_ != kHdrPreferredFormat) {
        std::println(
            "HDR target: B10G11R11_UFLOAT cannot be a storage + sampled image on this device, using "
            "R16G16B16A16_SFLOAT");
    }
    const vkw::ShaderModule module = loadShader(ctx, "shade_opaque");
    pipeline_ = createComputePipeline(ctx, bindless, module.get(), hdrShaderEntry(format_, transmittance_), false);
}

Shading::~Shading() = default;

void Shading::resize(VkExtent2D /*extent*/) {
}

auto Shading::hdrDesc() const -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::relative(1.0F, 1.0F),
        .format = format_,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    };
}

Shading::Shading(frame::CreateMode mode, VkExtent2D /*extent*/) : bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
}

void Shading::record(rg::RenderGraph& graph, rg::TextureHandle hdrHandle, VkDeviceAddress globals,
                     const ShadingRgInputs& in, VkExtent2D hdrExtent) {
    constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    rg::PassUsageVisitor usages;
    const auto sampled = [&](rg::TextureHandle image) {
        usages.texture(image, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColorAll);
    };
    sampled(in.visbuffer);
    usages.buffer(in.meshlets, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    if (in.tlas) {
        usages.buffer(*in.tlas, rg::UsageMode::Read, kCompute, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    }
    if (in.lights) {
        usages.buffer(*in.lights, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }
    if (in.shadow) {
        sampled(*in.shadow);
    }
    if (in.reflection) {
        sampled(*in.reflection);
    }
    if (in.transmittance) {
        sampled(*in.transmittance);
    }
    if (in.ao) {
        sampled(*in.ao);
        if (in.depthHalf) {
            sampled(*in.depthHalf);
        }
        if (in.normalHalf) {
            sampled(*in.normalHalf);
        }
    }
    if (in.pgiIrradiance) {
        sampled(*in.pgiIrradiance);
        if (in.pgiVisibility) {
            sampled(*in.pgiVisibility);
        }
        if (in.pgiGiHalf) {
            sampled(*in.pgiGiHalf);
        }
        if (in.pgiProbes) {
            usages.buffer(*in.pgiProbes, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        }
    }
    if (in.csmData) {
        usages.buffer(*in.csmData, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }
    for (const rg::TextureHandle depth : in.csmDepth) {
        if (depth.id != rg::kInvalidHandle) {
            sampled(depth);
        }
    }
    usages.texture(hdrHandle, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_IMAGE_LAYOUT_GENERAL, kColorAll);

    graph.addPass(
        "shade_opaque", std::move(usages),
        [this, hdrHandle, globals, in, hdrExtent](VkCommandBuffer cmd, const rg::PassContext& ctx) {
            const frame::FrameRuntime* runtime = ctx.frame<frame::FrameRuntime>();
            const VkDeviceAddress globalsAddress = runtime != nullptr ? runtime->shading.globals : globals;
            const VkExtent2D extent =
                runtime != nullptr && runtime->shading.extent.width != 0 ? runtime->shading.extent : hdrExtent;
            const uint32_t groupsX = (extent.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
            const uint32_t groupsY = (extent.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
            ShadePush push{};
            push.globals = {globalsAddress};
            push.head = {ctx.bufferAddress(in.meshlets)};
            push.visbuffer_slot = ctx.sampledSlot(in.visbuffer);
            push.hdr_slot = ctx.storageSlot(hdrHandle);
            push.shadow_slot = in.shadow ? in.shadowSlot : 0U;
            push.shadow_scale = in.shadow ? (runtime != nullptr ? runtime->shading.shadowScale : in.shadowScale) : 1U;
            push.ao_slot = in.ao ? ctx.sampledSlot(*in.ao) : 0U;
            push.ao_scale = in.ao ? (runtime != nullptr ? runtime->shading.aoScale : in.aoScale) : 1U;
            push.reflection_slot = in.reflection ? ctx.sampledSlot(*in.reflection) : 0U;
            push.transmittance_slot = in.transmittance ? ctx.sampledSlot(*in.transmittance) : 0U;
            push.transmittance_scale = in.transmittance ? in.transmittanceScale : 1U;
            push.transmittance_layers = in.transmittanceLayers;
            push.gbuf_depth_slot = in.depthHalf ? ctx.sampledSlot(*in.depthHalf) : 0U;
            push.gbuf_normal_slot = in.normalHalf ? ctx.sampledSlot(*in.normalHalf) : 0U;
            VkDeviceAddress csmAddress = in.csmAddress;
            if (runtime != nullptr && runtime->csm.data != 0) {
                csmAddress = runtime->csm.data;
            }
            push.csm = {csmAddress};
            const VkDescriptorSet set = bindless_->set();
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1, &set, 0,
                                    nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.get());
            vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            vkCmdDispatch(cmd, groupsX, groupsY, 1);
        });
}
