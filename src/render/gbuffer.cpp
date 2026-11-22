#include "render/gbuffer.hpp"


#include <cassert>

Gbuffer::Gbuffer(frame::CreateMode mode, VkExtent2D extent) : ctx_(nullptr), bindless_(nullptr), extent_(extent) {
    assert(mode == frame::CreateMode::Declare);
}

Gbuffer::Gbuffer(const Context& ctx, Bindless& bindless, VkExtent2D extent)
    : ctx_(&ctx), bindless_(&bindless), extent_(extent) {
    const vkw::ShaderModule module = loadShader(ctx, "gen_gbuffer");
    pipeline_ = createComputePipeline(ctx, bindless, module.get(), "genGbuffer", false);
    surfacePipeline_ = createComputePipeline(ctx, bindless, module.get(), "genGbufferSurface", false);
}

Gbuffer::~Gbuffer() = default;

void Gbuffer::resize(VkExtent2D extent) {
    extent_ = extent;
}

namespace {
constexpr VkImageUsageFlags kGbufferUsage =
    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

auto fullDesc(VkFormat format) -> rg::TextureDesc {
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
    const auto format = [s]() -> VkFormat {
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

void Gbuffer::record(rg::RenderGraph& graph, const GbufferRgInputs& in, VkDeviceAddress globals,
                     VkDeviceAddress meshletInstancesHead) {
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
    const VkExtent2D size = extent_;
    const uint32_t groupsX = (size.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t groupsY = (size.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const VkExtent2D half = halfExtent(size);
    const uint32_t halfGroupsX = (half.width + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;
    const uint32_t halfGroupsY = (half.height + SCREEN_GROUP_SIZE - 1U) / SCREEN_GROUP_SIZE;

    constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const auto sampledRead = [](rg::PassUsageVisitor& u, rg::TextureHandle h, VkImageSubresourceRange range) {
        u.texture(h, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
    };
    const auto storageWrite = [](rg::PassUsageVisitor& u, rg::TextureHandle h) {
        u.texture(h, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
                  kColorAll);
    };
    const auto dispatch = [this](VkPipeline pipeline, uint32_t gx, uint32_t gy, VkCommandBuffer cmd,
                                 const GenGbufferPush& pc) {
        const VkDescriptorSet set = bindless_->set();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless_->pipelineLayout(), 0, 1, &set, 0,
                                nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1);
    };

    {
        rg::PassUsageVisitor u;
        sampledRead(u, in.visbuffer, kColorAll);
        u.buffer(in.meshlets, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        storageWrite(u, normalsFull);
        storageWrite(u, geomNormalFull);
        storageWrite(u, velocity);
        graph.addPass("gen_gbuffer", std::move(u),
                      [dispatch, push, groupsX, groupsY, pipeline = pipeline_.get(), visbuffer, normalsFull,
                       geomNormalFull, velocity, depth](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          GenGbufferPush pc = push;
                          pc.depth_slot = ctx.sampledSlot(depth);
                          const frame::FrameRuntime* rt0 = ctx.frame<frame::FrameRuntime>();
                              const frame::FrameRuntime* rt = rt0;
                              if (rt != nullptr) {
                              pc.globals = {rt->scene.globals};
                              if (rt->scene.meshletInstancesHead != 0) {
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
        u.buffer(in.meshlets, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        storageWrite(u, depthHalf);
        storageWrite(u, normalRoughHalf);
        storageWrite(u, albedoMetalHalf);
        graph.addPass(
            "gen_gbuffer_surface", std::move(u),
            [dispatch, push, halfGroupsX, halfGroupsY, pipeline = surfacePipeline_.get(), visbuffer, depthHalf,
             normalRoughHalf, albedoMetalHalf, depth](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                GenGbufferPush pc = push;
                pc.depth_slot = ctx.sampledSlot(depth);
                const frame::FrameRuntime* rt0 = ctx.frame<frame::FrameRuntime>();
                              const frame::FrameRuntime* rt = rt0;
                              if (rt != nullptr) {
                    pc.globals = {rt->scene.globals};
                    if (rt->scene.meshletInstancesHead != 0) {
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
