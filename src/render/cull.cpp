#include "render/cull.hpp"

#include <cmath>
#include <cstddef>

#include "render/cull_math.hpp"

#include <algorithm>
#include <cassert>
#include <print>

auto worldRadiusScale(const glm::mat4& world) -> float {
    return spectralNorm(glm::mat3{world}) * 1.001F;
}

auto maxMeshletsPerMesh(std::span<const MeshInstance> instances, std::span<const GPUMesh> meshes) -> uint32_t {
    uint32_t maxCount = 0;
    for (const MeshInstance& inst : instances) {
        if (inst.mesh_index < meshes.size()) {
            maxCount = std::max(maxCount, meshes[inst.mesh_index].meshlet_count);
        }
    }
    return maxCount;
}

auto selectLod(const Aabb& aabb, const glm::mat4& world, const CameraInfo& camera, std::span<const float> lodErrors,
               float pixelErrorThreshold, float viewportHeight) -> uint {
    if (lodErrors.size() <= 1) {
        return 0;
    }
    const glm::vec3 lo = aabb.min;
    const glm::vec3 hi = aabb.max;
    const glm::vec3 centre = glm::vec3{world * glm::vec4{(lo + hi) * 0.5F, 1.0F}};
    const float scale = std::max(
        {glm::length(glm::vec3{world[0]}), glm::length(glm::vec3{world[1]}), glm::length(glm::vec3{world[2]})});
    const float radius = 0.5F * glm::length(hi - lo) * spectralNorm(glm::mat3{world});
    const float distance = std::max(glm::length(camera.position - centre) - radius, camera.near_plane);
    const float pixelsPerUnit = 0.5F * viewportHeight * std::abs(camera.proj[1][1]) / distance;

    uint best = 0;
    for (size_t l = 1; l < lodErrors.size(); ++l) {
        if (lodErrors[l] * scale * pixelsPerUnit > pixelErrorThreshold) {
            break;
        }
        best = static_cast<uint>(l);
    }
    return best;
}

auto selectLod(const Aabb& aabb, const glm::mat4& world, const CameraInfo& camera, float lodError, uint lodCount,
               float pixelErrorThreshold, float viewportHeight) -> uint {
    const uint count = std::min(lodCount, MAX_LODS);
    std::array<float, MAX_LODS> errors{};
    float e = lodError;
    for (uint l = 1; l < count; ++l) {
        errors[l] = e;
        e *= 2.0F;
    }
    return selectLod(aabb, world, camera, std::span<const float>{errors.data(), count}, pixelErrorThreshold,
                     viewportHeight);
}

auto buildMeshInstances(const InstanceSource& source, const CameraInfo& camera, float pixelErrorThreshold,
                        float viewportHeight) -> std::vector<MeshInstance> {
    std::vector<MeshInstance> out;
    const size_t entityCount = std::min(source.entityGroups.size(), source.entityWorld.size());
    out.reserve(entityCount);
    std::array<float, MAX_LODS> errors{};
    for (size_t e = 0; e < entityCount; ++e) {
        const uint32_t group = source.entityGroups[e];
        if (group >= source.lodCounts.size()) {
            continue;
        }
        const size_t base = static_cast<size_t>(group) * MAX_LODS;
        const uint lodCount = std::min<uint>(source.lodCounts[group], MAX_LODS);
        if (lodCount == 0 || base + lodCount > source.meshes.size()) {
            continue;
        }
        for (uint l = 0; l < lodCount; ++l) {
            errors[l] = source.meshes[base + l].lod_error;
        }
        const uint lod =
            selectLod(source.meshes[base].aabb, source.entityWorld[e], camera,
                      std::span<const float>{errors.data(), lodCount}, pixelErrorThreshold, viewportHeight);
        const GPUMesh& mesh = source.meshes[base + lod];
        if (mesh.meshlet_count == 0) {
            continue;
        }
        const uint materialIndex =
            (e < source.entityMaterial.size() && source.entityMaterial[e] != MESH_INSTANCE_MATERIAL_USE_MESH)
                ? source.entityMaterial[e]
                : mesh.material_index;
        const bool masked = materialIndex < source.materials.size() &&
                            (source.materials[materialIndex].flags & MATERIAL_FLAG_ALPHA_DISCARD) != 0;
        const bool transparent = materialIndex < source.materials.size() &&
                                 (source.materials[materialIndex].material_class == MATERIAL_CLASS_TRANSMISSIVE ||
                                  source.materials[materialIndex].material_class == MATERIAL_CLASS_BLENDED);
        out.push_back({.entity_index = e < source.entityIndex.size() ? source.entityIndex[e]
                                                                    : static_cast<uint>(e),
                       .mesh_index = static_cast<uint>(base + lod),
                       .in_mesh_group_index = lod,
                       .flags = (masked ? MESH_INSTANCE_FLAG_ALPHA_MASKED : 0U) |
                                (transparent ? MESH_INSTANCE_FLAG_TRANSPARENT : 0U),
                       .radius_scale = e < source.entityRadiusScale.size() ? source.entityRadiusScale[e]
                                                                           : worldRadiusScale(source.entityWorld[e])});
    }
    return out;
}

namespace {

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags2 kTransfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
constexpr VkAccessFlags2 kStorageRead = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
constexpr VkAccessFlags2 kStorageReadWrite = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
constexpr VkBufferUsageFlags kStorageIndirect =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

constexpr uint64_t kBitsAvailable = static_cast<uint64_t>(FIRST_PASS_BITFIELD_WORDS) * 32U;

void bindBindless(VkCommandBuffer cmd, const Bindless& bindless) {
    const VkDescriptorSet set = bindless.set();
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless.pipelineLayout(), 0, 1, &set, 0, nullptr);
}

template <typename T>
void pushAndDispatch(VkCommandBuffer cmd, const Bindless& bindless, VkPipeline pipeline, const T& push,
                     uint32_t groupsX) {
    bindBindless(cmd, bindless);  // the HiZ is read through the bindless set
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdPushConstants(cmd, bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(T), &push);
    vkCmdDispatch(cmd, groupsX, 1, 1);
}

}  // namespace

CullPasses::CullPasses(frame::CreateMode mode, uint32_t maxMeshInstances)
    : bindless_(nullptr), maxMeshInstances_(std::max(1U, maxMeshInstances)) {
    assert(mode == frame::CreateMode::Declare);
}

CullPasses::CullPasses(const Context& ctx, Bindless& bindless, uint32_t maxMeshInstances)
    : bindless_(&bindless),
      maxMeshInstances_(std::max(1U, maxMeshInstances)),
      work_(createBuffer(ctx, kWorkHeadBytes + (VkDeviceSize{maxMeshInstances_} * sizeof(uint2)), kStorageIndirect,
                         MemKind::Device)),
      meshlets_(createBuffer(ctx, listOffset(2), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device)),
      bits_(createBuffer(ctx, VkDeviceSize{FIRST_PASS_BITFIELD_WORDS} * sizeof(uint32_t),
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device)),
      commands_(createBuffer(ctx, kCommandBytes, kStorageIndirect, MemKind::Device)),
      stats_(createBuffer(ctx, sizeof(Readback), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device)) {
    const vkw::ShaderModule meshesModule = loadShader(ctx, "cull_meshes");
    const vkw::ShaderModule meshletsModule = loadShader(ctx, "cull_meshlets");
    const vkw::ShaderModule commandsModule = loadShader(ctx, "write_commands");
    cullMeshes_ = createComputePipeline(ctx, bindless, meshesModule.get(), "cullMeshes", false);
    cullMeshlets_ = createComputePipeline(ctx, bindless, meshletsModule.get(), "cullMeshlets", true);
    writeCommands_ = createComputePipeline(ctx, bindless, commandsModule.get(), "writeCommands", false);
}

void CullPasses::record(rg::RenderGraph& graph, const CullRgBuffers& buffers, const CullRgInputs& in, int pass) {
    if (pass != 1 && pass != 2) {
        std::println(stderr, "CullPasses::record: pass must be 1 or 2 (got {})", pass);
        return;
    }
    const bool useHiz = (in.settings & CULL_SETTING_HIZ) != 0 && in.hiz.has_value();
    const uint32_t settings = useHiz ? in.settings : (in.settings & ~CULL_SETTING_HIZ);  // no pyramid: no HiZ test
    settings_ = settings;
    const uint32_t count = std::min(in.meshInstanceCount, maxMeshInstances_);
    if (count != in.meshInstanceCount && !loggedTruncation_) {
        loggedTruncation_ = true;
        std::println(stderr,
                     "CullPasses: {} mesh instances exceed the work expansion capacity {}; truncated (logged once)",
                     in.meshInstanceCount, maxMeshInstances_);
    }
    const uint32_t capacity =
        in.capacity == 0 ? MESHLET_INSTANCE_CAPACITY : std::min(in.capacity, MESHLET_INSTANCE_CAPACITY);
    const uint32_t stride = std::max(1U, in.maxMeshletsPerMesh);
    const uint64_t bitsNeeded = static_cast<uint64_t>(count) * stride;
    const bool tracked = bitsNeeded <= kBitsAvailable;
    if (!tracked) {
        if (!loggedUntracked_) {
            loggedUntracked_ = true;
            std::println(stderr,
                         "CullPasses: {} instances x {} meshlets need {} first-pass bits (> {}): two-pass tracking "
                         "disabled (logged once)",
                         count, stride, bitsNeeded, kBitsAvailable);
        }
        if (pass == 2) {
            return;  // would draw everything twice
        }
    }
    const uint32_t clearBytes = tracked ? static_cast<uint32_t>(((bitsNeeded + 31U) / 32U) * 4U) : 0U;

    const VkDeviceAddress workAddr = work_.addr;
    const VkDeviceAddress meshletsAddr = meshlets_.addr;
    const VkDeviceAddress bitsAddr = bits_.addr;
    const VkDeviceAddress commandsAddr = commands_.addr;

    {
        rg::PassUsageVisitor usages;
        usages.buffer(buffers.work, rg::UsageMode::Write, kTransfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        if (pass == 1) {
            usages.buffer(buffers.stats, rg::UsageMode::Write, kTransfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            usages.buffer(buffers.meshlets, rg::UsageMode::Write, kTransfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            if (clearBytes != 0) {
                usages.buffer(buffers.bits, rg::UsageMode::Write, kTransfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            }
        }
        graph.addPass(pass == 1 ? "cull_init" : "cull_init_pass2", std::move(usages),
                      [this, pass, workAddr, meshletsAddr, clearBytes](VkCommandBuffer cmd, const rg::PassContext&) {
                          const WorkExpansionHead work{
                              .thread_count = 0, .arg_count = 0, .dispatchX = 0, .dispatchY = 1, .dispatchZ = 1, .lock = 0, .args = {workAddr + kWorkHeadBytes}};
                          vkCmdUpdateBuffer(cmd, work_.handle(), 0, sizeof(work), &work);
                          if (pass == 1) {
                              vkCmdFillBuffer(cmd, stats_.handle(), 0, sizeof(Readback), 0);
                              const MeshletInstancesHead head{
                                  .count = 0,
                                  .overflow = 0,
                                  .list_count = {0, 0},
                                  .instances = {meshletsAddr + kInstancesOffset},
                                  .lists = {DevicePtr<uint>{meshletsAddr + listOffset(0)},
                                            DevicePtr<uint>{meshletsAddr + listOffset(1)}},
                                  .pass_begin = {0, 0}};
                              vkCmdUpdateBuffer(cmd, meshlets_.handle(), 0, sizeof(head), &head);
                              if (clearBytes != 0) {
                                  vkCmdFillBuffer(cmd, bits_.handle(), 0, clearBytes, 0);
                              }
                          }
                      });
    }

    const uint32_t meshGroups = (count + CULL_MESHES_GROUP_SIZE - 1) / CULL_MESHES_GROUP_SIZE;
    const CullMeshesPush meshesPush{.globals = {in.globals},
                                    .mesh_instances = {in.meshInstances},
                                    .work = {workAddr},
                                    .meshlet_head = {meshletsAddr},
                                    .settings = settings,
                                    .pass = static_cast<uint>(pass),
                                    .args_capacity = maxMeshInstances_,
                                    .pad = 0};
    {
        rg::PassUsageVisitor usages;
        usages.buffer(buffers.work, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        usages.buffer(buffers.meshlets, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);  // overflow flags
        usages.buffer(buffers.stats, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        if (useHiz) {
            usages.texture(*in.hiz, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                            .baseMipLevel = 0,
                            .levelCount = in.hizMips,
                            .baseArrayLayer = 0,
                            .layerCount = 1});
        }
        for (const rg::BufferHandle handle : in.readBuffers) {
            usages.buffer(handle, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        }
        graph.addPass(pass == 1 ? "cull_meshes" : "cull_meshes_pass2", std::move(usages),
                      [this, meshesPush, meshGroups](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          CullMeshesPush pc = meshesPush;
                          uint32_t groups = meshGroups;
                          if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                              pc.globals = {rt->scene.globals};
                              pc.mesh_instances = {rt->scene.meshInstances};
                              pc.settings = rt->scene.cullSettings;
                              groups = (rt->scene.meshInstanceCount + CULL_MESHES_GROUP_SIZE - 1) / CULL_MESHES_GROUP_SIZE;
                          }
                          pushAndDispatch(cmd, *bindless_, cullMeshes_.get(), pc, groups);
                      });
    }

    const CullMeshletsPush meshletsPush{
        .globals = {in.globals},
        .mesh_instances = {in.meshInstances},
        .work = {workAddr},
        .meshlet_head = {meshletsAddr},
        .first_pass_bits = {bitsAddr},
        .settings = settings,
        .pass = static_cast<uint>(pass),
        .capacity = capacity,
        .args_capacity = maxMeshInstances_,
        .key_stride = stride,
        .key_bits = tracked ? static_cast<uint>(bitsNeeded) : 0U};  // only the cleared part
    {
        rg::PassUsageVisitor usages;
        usages.buffer(buffers.work, rg::UsageMode::Read, kCompute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                      kStorageRead | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        usages.buffer(buffers.meshlets, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        usages.buffer(buffers.bits, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        usages.buffer(buffers.stats, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        if (useHiz) {
            usages.texture(*in.hiz, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                            .baseMipLevel = 0,
                            .levelCount = in.hizMips,
                            .baseArrayLayer = 0,
                            .layerCount = 1});
        }
        for (const rg::BufferHandle handle : in.readBuffers) {
            usages.buffer(handle, rg::UsageMode::Read, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        }
        graph.addPass(pass == 1 ? "cull_meshlets" : "cull_meshlets_pass2", std::move(usages),
                      [this, meshletsPush, pass](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          CullMeshletsPush pc = meshletsPush;
                          if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                              pc.globals = {rt->scene.globals};
                              pc.mesh_instances = {rt->scene.meshInstances};
                              pc.instance_materials = {rt->scene.instanceMaterials};
                              pc.settings = rt->scene.cullSettings;
                              const uint32_t strideNow = std::max(1U, rt->scene.maxMeshletsPerMesh);
                              const uint64_t bitsNow = static_cast<uint64_t>(rt->scene.meshInstanceCount) * strideNow;
                              pc.key_stride = strideNow;
                              if (bitsNow > kBitsAvailable) {
                                  if (pass == 2) {
                                      return;
                                  }
                                  pc.key_bits = 0;
                              } else {
                                  pc.key_bits = static_cast<uint32_t>(bitsNow);
                              }
                          }
                          bindBindless(cmd, *bindless_);
                          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cullMeshlets_.get());
                          vkCmdPushConstants(cmd, bindless_->pipelineLayout(), VK_SHADER_STAGE_ALL, 0,
                                             sizeof(pc), &pc);
                          vkCmdDispatchIndirect(cmd, work_.handle(), offsetof(WorkExpansionHead, dispatchX));
                      });
    }

    const WriteCommandsPush commandsPush{.head = {meshletsAddr},
                                         .commands = {commandsAddr},
                                         .capacity = capacity,
                                         .pass = static_cast<uint>(pass),
                                         .raster_commands = {commandsAddr + VISBUFFER_RASTER_COMMAND_OFFSET}};
    {
        rg::PassUsageVisitor usages;
        usages.buffer(buffers.meshlets, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        usages.buffer(buffers.commands, rg::UsageMode::Write, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        graph.addPass(pass == 1 ? "write_commands" : "write_commands_pass2", std::move(usages),
                      [this, commandsPush](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                          WriteCommandsPush pc = commandsPush;
                          if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr &&
                              rt->scene.drawCapacity != 0) {
                              pc.capacity = std::min(rt->scene.drawCapacity, MESHLET_INSTANCE_CAPACITY);
                          }
                          pushAndDispatch(cmd, *bindless_, writeCommands_.get(), pc, 1);
                      });
    }
}
