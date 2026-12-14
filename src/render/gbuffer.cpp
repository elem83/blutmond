#include "render/gbuffer.hpp"


#include <cassert>

Gbuffer::Gbuffer(frame::CreateMode mode, gfx::Extent2D extent) : ctx_(nullptr), bindless_(nullptr), extent_(extent) {
    assert(mode == frame::CreateMode::Declare);
}

Gbuffer::Gbuffer(const Context& ctx, Bindless& bindless, gfx::Extent2D extent)
    : ctx_(&ctx), bindless_(&bindless), extent_(extent) {
    const ShaderModule module = loadShader(ctx, "gen_gbuffer");
    pipeline_ = createComputePipeline(ctx, bindless, module, "genGbuffer", false);
    surfacePipeline_ = createComputePipeline(ctx, bindless, module, "genGbufferSurface", false);
}

Gbuffer::~Gbuffer() = default;

void Gbuffer::resize(gfx::Extent2D extent) {
    extent_ = extent;
}

namespace {
constexpr gfx::ImageUsage kGbufferUsage =
    gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc;

auto fullDesc(gfx::Format format) -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::relative(1.0F, 1.0F),
        .format = format,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = kGbufferUsage,
    };
}
}  // namespace

auto Gbuffer::targetDesc(Slot s) const -> rg::TextureDesc {
    const auto format = [s]() -> gfx::Format {
        switch (s) {
            case kDepthHalf:
                return kDepthHalfFormat;
            case kNormalRoughHalf:
                return kNormalRoughHalfFormat;
            case kAlbedoMetalHalf:
                return kAlbedoMetalHalfFormat;
            default:
                return kNormalsFullFormat;
        }
    };
    return rg::TextureDesc{
        .size = s == kNormalsFull ? rg::SizeSpec::relative(1.0F, 1.0F) : rg::SizeSpec::relative(0.5F, 0.5F),
        .format = format(),
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = kGbufferUsage,
    };
}

auto Gbuffer::geomNormalFullDesc() const -> rg::TextureDesc {
    return fullDesc(kNormalsFullFormat);
}

auto Gbuffer::velocityDesc() const -> rg::TextureDesc {
    return fullDesc(kVelocityFormat);
}

void Gbuffer::record(rg::RenderGraph& graph, const GbufferRgInputs& in, DeviceRef<GlobalData> globals,
                     DeviceRef<MeshletInstancesHead> meshletInstancesHead) {
    GenGbufferPush push{};
    push.globals = {globals};
    push.head = {meshletInstancesHead};
    // Every target is a transient, so all the slots this pass writes are resolved at record time.
    const rg::TextureHandle visbuffer = in.visbuffer;
    const rg::TextureHandle depth = in.depth;
    const rg::TextureHandle normalsFull = in.targets.normalsFull;
    const rg::TextureHandle geomNormalFull = in.targets.geomNormalFull;
    const rg::TextureHandle velocity = in.targets.velocity;
    const rg::TextureHandle depthHalf = in.targets.depthHalf;
    const rg::TextureHandle normalRoughHalf = in.targets.normalRoughHalf;
    const rg::TextureHandle albedoMetalHalf = in.targets.albedoMetalHalf;
    const gfx::Extent2D size = extent_;
    const uint32_t groupsX = (size.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (size.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const gfx::Extent2D half = halfExtent(size);
    const uint32_t halfGroupsX = (half.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t halfGroupsY = (half.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;

    constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
    const auto sampledRead = [](rg::PassUsageVisitor& u, rg::TextureHandle h, gfx::SubresourceRange range) {
        u.texture(h, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                  gfx::ImageState::ShaderReadOnly, range);
    };
    const auto storageWrite = [](rg::PassUsageVisitor& u, rg::TextureHandle h) {
        u.texture(h, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite, gfx::ImageState::General,
                  kColorAll);
    };
    const auto dispatch = [this](const Pipeline& pipeline, uint32_t gx, uint32_t gy, gfx::CommandEncoder& cmd,
                                 const GenGbufferPush& pc) {
        cmd.bindBindless(gfx::BindPoint::Compute);
        cmd.bindPipeline(pipeline);
        cmd.pushConstants({reinterpret_cast<const std::byte*>(&pc), sizeof(pc)});
        cmd.dispatch(gx, gy, 1);
    };

    {
        rg::PassUsageVisitor u;
        sampledRead(u, in.visbuffer, kColorAll);
        u.buffer(in.meshlets, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
        storageWrite(u, normalsFull);
        storageWrite(u, geomNormalFull);
        storageWrite(u, velocity);
        graph.addPass("gen_gbuffer", std::move(u),
                      [dispatch, push, groupsX, groupsY, pipeline = pipeline_, visbuffer, normalsFull,
                       geomNormalFull, velocity, depth](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                          GenGbufferPush pc = push;
                          pc.depth_slot = ctx.sampledSlot(depth);
                          const frame::FrameRuntime* rt0 = ctx.frame<frame::FrameRuntime>();
                              const frame::FrameRuntime* rt = rt0;
                              if (rt != nullptr) {
                              pc.globals = {rt->scene.globals};
                              if (rt->scene.meshletInstancesHead) {
                                  pc.head = {rt->scene.meshletInstancesHead};
                              }
                          }
                          pc.visbuffer_slot = ctx.sampledSlot(visbuffer);
                          pc.normals_full_slot = ctx.storageSlot(normalsFull);
                          pc.geom_normal_full_slot = ctx.storageSlot(geomNormalFull);
                          pc.velocity_slot = ctx.storageSlot(velocity);
                          dispatch(pipeline, groupsX, groupsY, cmd, pc);
                      });
    }
    {
        rg::PassUsageVisitor u;
        sampledRead(u, in.visbuffer, kColorAll);
        sampledRead(u, in.depth, kDepthAll);
        u.buffer(in.meshlets, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
        storageWrite(u, depthHalf);
        storageWrite(u, normalRoughHalf);
        storageWrite(u, albedoMetalHalf);
        graph.addPass(
            "gen_gbuffer_surface", std::move(u),
            [dispatch, push, halfGroupsX, halfGroupsY, pipeline = surfacePipeline_, visbuffer, depthHalf,
             normalRoughHalf, albedoMetalHalf, depth](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                GenGbufferPush pc = push;
                pc.depth_slot = ctx.sampledSlot(depth);
                const frame::FrameRuntime* rt0 = ctx.frame<frame::FrameRuntime>();
                              const frame::FrameRuntime* rt = rt0;
                              if (rt != nullptr) {
                    pc.globals = {rt->scene.globals};
                    if (rt->scene.meshletInstancesHead) {
                        pc.head = {rt->scene.meshletInstancesHead};
                    }
                }
                pc.visbuffer_slot = ctx.sampledSlot(visbuffer);
                pc.depth_half_slot = ctx.storageSlot(depthHalf);
                pc.normal_rough_half_slot = ctx.storageSlot(normalRoughHalf);
                pc.albedo_metal_half_slot = ctx.storageSlot(albedoMetalHalf);
                dispatch(pipeline, halfGroupsX, halfGroupsY, cmd, pc);
            });
    }
}
