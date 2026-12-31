#include "render/shading.hpp"

#include "render/shader_system.hpp"

#include <cassert>
#include <cstdlib>

#include <array>
#include <cstring>
#include <print>

namespace {

}  // namespace

Shading::Shading(const Context& ctx, Bindless& bindless, gfx::Extent2D /*extent*/, const bool transmittanceShadows)
    : bindless_(&bindless), transmittance_(transmittanceShadows) {
    const bool forceFallback = std::getenv("BLUTMOND_HDR_FALLBACK") != nullptr;
    const auto format = pickHdrFormat(!forceFallback && formatSupportsStorageSampled(ctx, kHdrPreferredFormat),
                                      formatSupportsStorageSampled(ctx, kHdrFallbackFormat));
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
    const ShaderModule module = loadShader(ctx, "shade_opaque");
    pipeline_ = createComputePipeline(ctx, bindless, module, hdrShaderEntry(format_, transmittance_), false);
}

void Shading::setMaterialShader(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                                const ShaderEffect* effect) {
    if (!module) {
        return;
    }
    Pipeline pipeline = createComputePipeline(ctx, bindless, module, hdrShaderEntry(format_, transmittance_), false);
    if (pipeline) {
        customPipeline_ = std::move(pipeline);
        materialEffect_ = effect;
    }
}

void Shading::clearMaterialShader() {
    customPipeline_ = {};
    materialEffect_ = nullptr;
}

Shading::~Shading() = default;

void Shading::resize(gfx::Extent2D /*extent*/) {
}

auto Shading::hdrDesc() const -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::relative(1.0F, 1.0F),
        .format = format_,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc |
                 gfx::ImageUsage::ColorAttachment,
    };
}

Shading::Shading(frame::CreateMode mode, gfx::Extent2D /*extent*/) : bindless_(nullptr) {
    assert(mode == frame::CreateMode::Declare);
}

void Shading::record(rg::RenderGraph& graph, rg::TextureHandle hdrHandle, DeviceRef<GlobalData> globals,
                     const ShadingRgInputs& in, gfx::Extent2D hdrExtent) {
    constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
    rg::PassUsageVisitor usages;
    const auto sampled = [&](rg::TextureHandle image) {
        usages.texture(image, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kColorAll);
    };
    sampled(in.visbuffer);
    usages.buffer(in.meshlets, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
    if (in.tlas) {
        usages.buffer(*in.tlas, rg::UsageMode::Read, kCompute, gfx::Access::AccelerationStructureRead);
    }
    if (in.lights) {
        usages.buffer(*in.lights, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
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
            usages.buffer(*in.pgiProbes, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
        }
    }
    if (in.csmData) {
        usages.buffer(*in.csmData, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
    }
    if (in.depth) {
        usages.texture(*in.depth, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kDepthAll);
    }
    for (const rg::TextureHandle depth : in.csmDepth) {
        if (depth.id != rg::kInvalidHandle) {
            sampled(depth);
        }
    }
    usages.texture(hdrHandle, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                   gfx::ImageState::General, kColorAll);

    graph.addPass(
        "shade_opaque", std::move(usages),
        [this, hdrHandle, globals, in, hdrExtent](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
            const frame::FrameRuntime* runtime = ctx.frame<frame::FrameRuntime>();
            const DeviceRef<GlobalData> globalsAddress = runtime != nullptr ? runtime->shading.globals : globals;
            const gfx::Extent2D extent =
                runtime != nullptr && runtime->shading.extent.width != 0 ? runtime->shading.extent : hdrExtent;
            const uint32_t groupsX = (extent.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
            const uint32_t groupsY = (extent.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
            ShadePush push{};
            push.globals = {globalsAddress};
            push.head = in.meshletHead;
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
            push.depth_slot = in.depth ? ctx.sampledSlot(*in.depth) : 0U;
            DeviceRef<CsmData> csmAddress = in.csmAddress;
            if (runtime != nullptr && runtime->csm.data) {
                csmAddress = runtime->csm.data;
            }
            push.csm = csmAddress;
            if (materialEffect_ != nullptr) {
                push.artist_params_slot = materialEffect_->paramSlot();
                push.artist_params_offset = materialEffect_->paramOffsetFloats();
                push.artist_sampler_slot = materialEffect_->artistSamplerSlot();
            }
            cmd.bindBindless(gfx::BindPoint::Compute);
            cmd.bindPipeline(materialEffect_ != nullptr && customPipeline_ ? customPipeline_ : pipeline_);
            cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
            cmd.dispatch(groupsX, groupsY, 1);
        });
}
