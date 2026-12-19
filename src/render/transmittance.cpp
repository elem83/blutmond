#include "render/transmittance.hpp"

#include "gfx/pipelines.hpp"
#include "render/shader_system.hpp"
#include "shared/shading.inl"

#include <algorithm>
#include <cassert>
#include <utility>

namespace {

constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;

auto imageDesc(gfx::Extent2D extent) -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::Absolute(extent.width, extent.height),
        .format = kTransmittanceFormat,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled,
    };
}

}  // namespace

Transmittance::Transmittance(frame::CreateMode mode) {
    assert(mode == frame::CreateMode::Declare);
}

Transmittance::Transmittance(const Context& ctx, Bindless& bindless) : bindless_(&bindless) {
    const ShaderModule module = loadShader(ctx, "shadow_transmittance");
    tracePipeline_ = createComputePipeline(ctx, bindless, module, "transmittanceTrace", false);
    filterPipeline_ = createComputePipeline(ctx, bindless, module, "transmittanceFilter", false);
}

Transmittance::~Transmittance() = default;

auto Transmittance::setMaterialShader(const Context& ctx, Bindless& bindless, const ShaderModule& module,
                                      const ShaderEffect* effect) -> bool {
    if (!module) {
        return false;
    }
    Pipeline pipeline = createComputePipeline(ctx, bindless, module, "transmittanceTrace", false);
    if (!pipeline) {
        return false;
    }
    traceCustom_ = std::move(pipeline);
    artistEffect_ = effect;
    return true;
}

void Transmittance::clearMaterialShader() {
    traceCustom_ = {};
    artistEffect_ = nullptr;
}

auto Transmittance::record(rg::RenderGraph& graph, const TransmittanceRgInputs& in, DeviceRef<GlobalData> globals,
                           gfx::Extent2D extent, uint32_t scale, uint32_t rays, uint32_t maxGlassLayers)
    -> rg::TextureHandle {
    const gfx::Extent2D size = transmittanceExtent(extent, scale);
    const uint32_t groupsX = (size.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (size.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;

    const rg::TextureHandle raw = graph.createTexture(imageDesc(size), "shadow.transmittance_raw");
    const rg::TextureHandle filtered = graph.createTexture(imageDesc(size), "shadow.transmittance");

    const auto pushFor = [this, in, globals, scale, rays, maxGlassLayers](const rg::PassContext& ctx,
                                                                          rg::TextureHandle dst, rg::TextureHandle src) {
        TransmittancePush push{};
        push.globals = {globals};
        push.head = in.meshletHead;
        push.visbuffer_slot = ctx.sampledSlot(in.visbuffer);
        push.depth_slot = ctx.sampledSlot(in.depth);
        push.in_slot = src.id != 0 ? ctx.sampledSlot(src) : 0U;
        push.out_slot = ctx.storageSlot(dst);
        push.scale = scale;
        push.rays = std::max(rays, 1U);
        push.max_glass_layers = maxGlassLayers;
        if (artistEffect_ != nullptr) {
            push.artist_params_slot = artistEffect_->paramSlot();
            push.artist_params_offset = artistEffect_->paramOffsetFloats();
            push.artist_sampler_slot = artistEffect_->artistSamplerSlot();
        }
        return push;
    };
    const auto dispatch = [this](gfx::CommandEncoder& cmd, Pipeline& pipeline, const TransmittancePush& push,
                                 uint32_t gx, uint32_t gy) {
        cmd.bindBindless(gfx::BindPoint::Compute);
        cmd.bindPipeline(pipeline);
        cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
        cmd.dispatch(gx, gy, 1);
    };

    {
        rg::PassUsageVisitor usages;
        usages.texture(in.visbuffer, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kColorAll);
        usages.buffer(in.meshlets, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
        usages.texture(raw, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                       gfx::ImageState::General, kColorAll);
        graph.addPass("transmittance_trace", std::move(usages),
                      [this, in, raw, groupsX, groupsY, pushFor, dispatch](gfx::CommandEncoder& cmd,
                                                                           const rg::PassContext& ctx) {
                          dispatch(cmd, artistEffect_ != nullptr ? traceCustom_ : tracePipeline_, pushFor(ctx, raw, {}),
                                   groupsX, groupsY);
                      });
    }
    {
        rg::PassUsageVisitor usages;
        usages.texture(raw, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kColorAll);
        usages.texture(in.depth, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kColorAll);
        usages.texture(filtered, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                       gfx::ImageState::General, kColorAll);
        graph.addPass("transmittance_filter", std::move(usages),
                      [this, in, raw, filtered, groupsX, groupsY, pushFor, dispatch](
                          gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                          dispatch(cmd, filterPipeline_, pushFor(ctx, filtered, raw), groupsX, groupsY);
                      });
    }

    use_ = {.valid = true, .image = filtered, .sampledSlot = 0, .scale = scale};
    return filtered;
}
