#include "render/volumetrics.hpp"
#include "render/brixelizer.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>

#include "shared/shading.inl"

namespace {

auto sanitizedGrid(const glm::uvec3& grid) -> glm::uvec3 {
    return {std::max(grid.x, 16U), std::max(grid.y, 16U), std::max(grid.z, 16U)};
}

}

Volumetrics::Volumetrics(frame::CreateMode mode, const volumetric::Settings& settings, const gfx::Format hdrFormat)
    : grid_(sanitizedGrid(settings.grid)), hdrFormat_(hdrFormat) {
    assert(mode == frame::CreateMode::Declare);
}

Volumetrics::Volumetrics(const Context& ctx, Bindless& bindless, const volumetric::Settings& settings,
                         const gfx::Format hdrFormat)
    : ctx_(&ctx),
      bindless_(&bindless),
      grid_(sanitizedGrid(settings.grid)),
      hdrFormat_(hdrFormat),
      hasRayQuery_(ctx.features.rayQuery) {
    const ImageDesc desc{
        .format = kVolumetricFormat,
        .extent = {.width = grid_.x, .height = grid_.y, .depth = grid_.z},
        .mips = 1,
        .layers = 1,
        .samples = 1,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled,
        .viewType = gfx::ViewType::View3D,
    };

    for (uint32_t i = 0; i < 2; ++i) {
        scatter_[i] = createImage(ctx, desc);
        scatterSampledSlots_[i] = bindless.addSampled(scatter_[i].view).value_or(0U);
        scatterStorageSlots_[i] = bindless.addStorage(scatter_[i].view).value_or(0U);
    }

    integrated_ = createImage(ctx, desc);
    integratedSampledSlot_ = bindless.addSampled(integrated_.view).value_or(0U);
    integratedStorageSlot_ = bindless.addStorage(integrated_.view).value_or(0U);

    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        dataBuffers_[i] = createBuffer(ctx, sizeof(VolumetricData), gfx::BufferUsage::Storage, MemKind::HostSequential);
        registerHeapBuffer(bindless_, BufferHeapKind::VolumetricData, dataBuffers_[i], dataSlots_[i]);
        volumeBuffers_[i] =
            createBuffer(ctx, sizeof(FogVolume) * MAX_FOG_VOLUMES, gfx::BufferUsage::Storage, MemKind::HostSequential);
        registerHeapBuffer(bindless_, BufferHeapKind::FogVolume, volumeBuffers_[i], volumeSlots_[i]);
    }

    const SamplerDesc sci{
        .magFilter = gfx::Filter::Linear,
        .minFilter = gfx::Filter::Linear,
        .mipmapMode = gfx::MipmapMode::Nearest,
        .addressU = gfx::AddressMode::ClampToEdge,
        .addressV = gfx::AddressMode::ClampToEdge,
        .addressW = gfx::AddressMode::ClampToEdge,
        .maxLod = 1.0F,
    };
    sampler_ = createSampler(ctx, sci);
    samplerSlot_ = bindless.addSampler(sampler_);

    const ShaderModule injectMod = loadShader(ctx, "volumetric_inject");
    injectPipeline_ = createComputePipeline(ctx, bindless, injectMod, "volumetricInject", false);
    const ShaderModule integrateMod = loadShader(ctx, "volumetric_integrate");
    integratePipeline_ = createComputePipeline(ctx, bindless, integrateMod, "volumetricIntegrate", false);
    const ShaderModule applyMod = loadShader(ctx, "volumetric_apply");
    applyPipeline_ = createComputePipeline(ctx, bindless, applyMod, "volumetricApply", false);
    applyPipelineF16_ = createComputePipeline(ctx, bindless, applyMod, "volumetricApplyRgba16f", false);
}

Volumetrics::~Volumetrics() = default;

void Volumetrics::resize(gfx::Extent2D) {
}

void Volumetrics::resetHistory() {
    historyValid_ = false;
}

auto Volumetrics::scatterDesc() const -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::absolute(grid_.x, grid_.y),
        .format = kVolumetricFormat,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled,
    };
}

auto Volumetrics::integratedDesc() const -> rg::TextureDesc {
    return scatterDesc();
}

auto Volumetrics::prepare(const uint32_t ringSlot, const uint64_t frameIndex, const float nearZ,
                          const bool useRtShadows, const bool useHiz, const DeviceRef<CsmData> csm,
                          const volumetric::Settings& settings,
                          const std::span<const FogVolume> volumes) -> DeviceRef<VolumetricData> {
    const uint32_t slot = ringSlot % kFramesInFlight;
    const uint32_t volCount = static_cast<uint32_t>(std::min(volumes.size(), static_cast<size_t>(MAX_FOG_VOLUMES)));
    const uint32_t seq = static_cast<uint32_t>((frameIndex % 64U) + 1U);

    VolumetricData d{};
    d.grid_size = grid_;
    d.near_z = std::max(nearZ, 1.0e-3F);
    d.far_z = std::max(settings.range, d.near_z + 1.0F);
    d.global_density = std::max(settings.density, 0.0F);
    d.height_falloff = std::max(settings.heightFalloff, 0.0F);
    d.base_height = settings.baseHeight;
    d.global_color = settings.color;
    d.anisotropy = std::clamp(settings.anisotropy, -0.95F, 0.95F);
    d.ambient_scale = std::max(settings.ambientScale, 0.0F);
    d.sun_scale = std::max(settings.sunScale, 0.0F);
    d.temporal_blend = std::clamp(settings.temporalBlend, 0.01F, 1.0F);
    d.history_valid = historyValid_ ? 1U : 0U;
    d.volumes = {.slot = volumeSlots_[slot], .elem = 0};
    d.volume_count = volCount;
    d.use_rt_shadows = ((useRtShadows && hasRayQuery_) ? 1U : 0U) | (useHiz ? 2U : 0U);
    d.csm = csm;
    d.punctual_shadow_rays = settings.punctualShadows ? 1U : 0U;
    d.max_extinction = std::max(settings.maxExtinction, 0.01F);
    d.jitter = {volumetric::halton(seq, 2U) - 0.5F, volumetric::halton(seq, 3U) - 0.5F};
    d.z_jitter = volumetric::halton(seq, 5U);
    d.dither_strength = std::max(settings.ditherStrength, 0.0F);

    if (ctx_ != nullptr) {
        if (volCount > 0U) {
            std::memcpy(volumeBuffers_[slot].mapped, volumes.data(), sizeof(FogVolume) * volCount);
            flushBuffer(*ctx_, volumeBuffers_[slot], 0, sizeof(FogVolume) * volCount);
        }
        std::memcpy(dataBuffers_[slot].mapped, &d, sizeof(d));
        flushBuffer(*ctx_, dataBuffers_[slot], 0, sizeof(d));
    }

    historyValid_ = true;
    return {.slot = dataSlots_[slot], .elem = 0};
}

void Volumetrics::record(rg::RenderGraph& graph, const rg::TextureHandle scatterHist,
                         const rg::TextureHandle scatterWrite, const rg::TextureHandle integrated,
                         const VolumetricRgInputs& in, const DeviceRef<GlobalData> globals,
                         const DeviceRef<VolumetricData> data, const uint32_t histParity,
                         const gfx::Extent2D renderExtent) {
    constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
    const uint32_t gx = (grid_.x + VOLUMETRIC_GROUP_X - 1U) / VOLUMETRIC_GROUP_X;
    const uint32_t gy = (grid_.y + VOLUMETRIC_GROUP_Y - 1U) / VOLUMETRIC_GROUP_Y;
    const uint32_t gz = (grid_.z + VOLUMETRIC_GROUP_Z - 1U) / VOLUMETRIC_GROUP_Z;
    const uint32_t writeParity = (histParity ^ 1U) & 1U;

    {
        rg::PassUsageVisitor u;
        u.texture(scatterHist, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                  gfx::ImageState::ShaderReadOnly, kColorAll);
        u.texture(scatterWrite, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                  gfx::ImageState::General, kColorAll);
        u.texture(in.depth, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                  gfx::ImageState::ShaderReadOnly, kDepthAll);
        if (in.hiz) {
            u.texture(*in.hiz, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                      gfx::ImageState::ShaderReadOnly, kColorAll);
        }
        if (in.lights) {
            u.buffer(*in.lights, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
        }
        if (in.tlas) {
            u.buffer(*in.tlas, rg::UsageMode::Read, kCompute, gfx::Access::AccelerationStructureRead);
        }
        if (in.csmData) {
            u.buffer(*in.csmData, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
        }
        for (const rg::TextureHandle d : in.csmDepth) {
            if (d.id != rg::kInvalidHandle) {
                u.texture(d, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                          gfx::ImageState::ShaderReadOnly, kDepthAll);
            }
        }
        graph.addPass(
            "volumetric_inject", std::move(u),
            [this, globals, data, histParity, writeParity, gx, gy, gz, in](gfx::CommandEncoder& cmd,
                                                                           const rg::PassContext& ctx) {
                const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>();
                VolumetricInjectPush p{};
                p.globals = rt != nullptr ? rt->volumetrics.globals : globals;
                p.data = rt != nullptr ? rt->volumetrics.data : data;
                p.scatter_write_slot = scatterStorageSlots_[writeParity];
                p.scatter_hist_slot = scatterSampledSlots_[histParity & 1U];
                p.sampler_slot = samplerSlot_;
                p.depth_slot = ctx.sampledSlot(in.depth);
                if (in.brixelizer != nullptr && in.brixelizer->available()) {
                    const BrixPgiTracePush bp = in.brixelizer->tracePush(p.globals);
                    p.brix_context_info_slot = bp.context_info_slot;
                    p.brix_brick_aabbs_slot = bp.brick_aabbs_slot;
                    p.brix_sdf_atlas_slot = bp.sdf_atlas_slot;
                    p.brix_sdf_sampler_slot = bp.sdf_sampler_slot;
                    p.brix_cascade_count = bp.cascade_count;
                    for (uint32_t i = 0; i < 4U; ++i) {
                        p.brix_cascades[i] = bp.cascades[i];
                    }
                }
                cmd.bindBindless(gfx::BindPoint::Compute);
                cmd.bindPipeline(injectPipeline_);
                cmd.pushConstants({reinterpret_cast<const std::byte*>(&p), sizeof(p)});
                cmd.dispatch(gx, gy, gz);
            });
    }

    {
        rg::PassUsageVisitor u;
        u.texture(scatterWrite, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                  gfx::ImageState::ShaderReadOnly, kColorAll);
        u.texture(integrated, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                  gfx::ImageState::General, kColorAll);
        graph.addPass(
            "volumetric_integrate", std::move(u),
            [this, globals, data, writeParity, gx, gy](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>();
                VolumetricIntegratePush p{};
                p.globals = rt != nullptr ? rt->volumetrics.globals : globals;
                p.data = rt != nullptr ? rt->volumetrics.data : data;
                p.scatter_read_slot = scatterSampledSlots_[writeParity];
                p.integrated_write_slot = integratedStorageSlot_;
                cmd.bindBindless(gfx::BindPoint::Compute);
                cmd.bindPipeline(integratePipeline_);
                cmd.pushConstants({reinterpret_cast<const std::byte*>(&p), sizeof(p)});
                cmd.dispatch(gx, gy, 1);
            });
    }

    {
        rg::PassUsageVisitor u;
        u.texture(integrated, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                  gfx::ImageState::ShaderReadOnly, kColorAll);
        u.texture(in.depth, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                  gfx::ImageState::ShaderReadOnly, kDepthAll);
        u.texture(in.hdr, rg::UsageMode::ReadWrite, kCompute,
                  gfx::Access::ShaderStorageRead | gfx::Access::ShaderStorageWrite, gfx::ImageState::General,
                  kColorAll);
        graph.addPass(
            "volumetric_apply", std::move(u),
            [this, globals, data, in, renderExtent](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>();
                const gfx::Image& hdrImg = ctx.image(in.hdr);
                const gfx::Extent2D ext = ctx.extent(in.hdr);
                const uint32_t ax = (ext.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
                const uint32_t ay = (ext.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
                VolumetricApplyPush p{};
                p.globals = rt != nullptr ? rt->volumetrics.globals : globals;
                p.data = rt != nullptr ? rt->volumetrics.data : data;
                p.integrated_read_slot = integratedSampledSlot_;
                p.depth_slot = ctx.sampledSlot(in.depth);
                p.hdr_slot = ctx.storageSlot(in.hdr);
                p.sampler_slot = samplerSlot_;
                cmd.bindBindless(gfx::BindPoint::Compute);
                cmd.bindPipeline(hdrImg.desc.format == kHdrPreferredFormat ? applyPipeline_ : applyPipelineF16_);
                cmd.pushConstants({reinterpret_cast<const std::byte*>(&p), sizeof(p)});
                cmd.dispatch(ax, ay, 1);
            });
    }
}
