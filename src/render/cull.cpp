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

void buildMeshInstances(const InstanceSource& source, const CameraInfo& camera, const float pixelErrorThreshold,
                        const float viewportHeight, std::vector<MeshInstance>& out) {
    out.clear();
    const size_t entityCount = std::min(source.entityGroups.size(), source.entityWorld.size());
    if (out.capacity() < entityCount) {
        out.reserve(entityCount);
    }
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
}

namespace {

constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
constexpr gfx::Stage kTransfer = gfx::Stage::AllTransfer;
constexpr gfx::Access kStorageRead = gfx::Access::ShaderStorageRead;
constexpr gfx::Access kStorageReadWrite = gfx::Access::ShaderStorageRead | gfx::Access::ShaderStorageWrite;
constexpr gfx::BufferUsage kStorageIndirect =
    gfx::BufferUsage::Storage | gfx::BufferUsage::Indirect;

constexpr uint64_t kBitsAvailable = static_cast<uint64_t>(FIRST_PASS_BITFIELD_WORDS) * 32U;

void bindBindless(gfx::CommandEncoder& cmd, const Bindless& bindless) {
    cmd.bindBindless(gfx::BindPoint::Compute);
}

template <typename T>
void pushAndDispatch(gfx::CommandEncoder& cmd, const Bindless& bindless, const Pipeline& pipeline, const T& push,
                     uint32_t groupsX) {
    bindBindless(cmd, bindless);  // the HiZ is read through the bindless set
    cmd.bindPipeline(pipeline);
    cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(T)});
    cmd.dispatch(groupsX, 1, 1);
}

}  // namespace

CullPasses::CullPasses(frame::CreateMode mode, uint32_t maxMeshInstances)
    : bindless_(nullptr), maxMeshInstances_(std::max(1U, maxMeshInstances)) {
    assert(mode == frame::CreateMode::Declare);
}

CullPasses::CullPasses(const Context& ctx, Bindless& bindless, uint32_t maxMeshInstances)
    : bindless_(&bindless),
      maxMeshInstances_(std::max(1U, maxMeshInstances)),
      work_(createBuffer(ctx, workBufferSize(maxMeshInstances_), kStorageIndirect,
                         MemKind::Device)),
      meshlets_(createBuffer(ctx, listOffset(2), gfx::BufferUsage::Storage, MemKind::Device)),
      bits_(createBuffer(ctx, gfx::DeviceSize{FIRST_PASS_BITFIELD_WORDS} * sizeof(uint32_t),
                         gfx::BufferUsage::Storage, MemKind::Device)),
      commands_(createBuffer(ctx, kCommandBytes, kStorageIndirect, MemKind::Device)),
      stats_(createBuffer(ctx, sizeof(Readback), gfx::BufferUsage::Storage, MemKind::Device)) {
    statsSlot_ = bindless.addHeapBuffer(BufferHeapKind::Readback, stats_).value_or(0xFFFFFFFFU);
    registerHeapBuffer(bindless_, BufferHeapKind::WorkExpansionHead, work_, workHeadSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint2, work_, workUint2Slot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, work_, workUintSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::MeshletInstancesHead, meshlets_, meshletHeadSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::MeshletInstance, meshlets_, meshletInstanceSlot_, kInstancesOffset);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, meshlets_, meshletsUintSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, bits_, bitsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::VisbufferDrawCommand, commands_, commandsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, commands_, commandsUintSlot_);
    const ShaderModule meshesModule = loadShader(ctx, "cull_meshes");
    const ShaderModule meshletsModule = loadShader(ctx, "cull_meshlets");
    const ShaderModule commandsModule = loadShader(ctx, "write_commands");
    cullMeshes_ = createComputePipeline(ctx, bindless, meshesModule, "cullMeshes", false);
    cullMeshlets_ = createComputePipeline(ctx, bindless, meshletsModule, "cullMeshlets", true);
    writeCommands_ = createComputePipeline(ctx, bindless, commandsModule, "writeCommands", false);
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

    {
        rg::PassUsageVisitor usages;
        usages.buffer(buffers.work, rg::UsageMode::Write, kTransfer, gfx::Access::TransferWrite);
        if (pass == 1) {
            usages.buffer(buffers.stats, rg::UsageMode::Write, kTransfer, gfx::Access::TransferWrite);
            usages.buffer(buffers.meshlets, rg::UsageMode::Write, kTransfer, gfx::Access::TransferWrite);
            if (clearBytes != 0) {
                usages.buffer(buffers.bits, rg::UsageMode::Write, kTransfer, gfx::Access::TransferWrite);
            }
        }
        graph.addPass(pass == 1 ? "cull_init" : "cull_init_pass2", std::move(usages),
                      [this, pass, clearBytes](gfx::CommandEncoder& cmd, const rg::PassContext&) {
                          const WorkExpansionHead work{
                              .thread_count = 0, .arg_count = 0, .dispatchX = 0, .dispatchY = 1, .dispatchZ = 1, .pad = 0, .args = {.slot = workUint2Slot_, .elem = static_cast<uint32_t>(kWorkHeadBytes / sizeof(uint2))}, .owners = {.slot = workUintSlot_, .elem = static_cast<uint32_t>((kWorkHeadBytes + gfx::DeviceSize{maxMeshInstances_} * sizeof(uint2)) / sizeof(uint32_t))}};
                          cmd.updateBuffer(work_, 0, {reinterpret_cast<const std::byte*>(&work), sizeof(work)});
                          if (pass == 1) {
                              cmd.fillBuffer(stats_, 0, sizeof(Readback), 0);
                              const MeshletInstancesHead head{
                                  .count = 0,
                                  .overflow = 0,
                                  .list_count = {0, 0},
                                  .instances = {.slot = meshletInstanceSlot_, .elem = 0},
                                  .lists = {{.slot = meshletsUintSlot_, .elem = static_cast<uint32_t>(listOffset(0) / sizeof(uint32_t))},
                                            {.slot = meshletsUintSlot_, .elem = static_cast<uint32_t>(listOffset(1) / sizeof(uint32_t))}},
                                  .pass_begin = {0, 0}};
                              cmd.updateBuffer(meshlets_, 0, {reinterpret_cast<const std::byte*>(&head), sizeof(head)});
                              if (clearBytes != 0) {
                                  cmd.fillBuffer(bits_, 0, clearBytes, 0);
                              }
                          }
                      });
    }

    const uint32_t meshGroups = (count + CULL_MESHES_GROUP_SIZE - 1) / CULL_MESHES_GROUP_SIZE;
    const CullMeshesPush meshesPush{.globals = {in.globals},
                                    .mesh_instances = {in.meshInstances},
                                    .work = workRef(),
                                    .meshlet_head = meshletInstancesHead(),
                                    .settings = settings,
                                    .pass = static_cast<uint>(pass),
                                    .args_capacity = maxMeshInstances_,
                                    .owners_capacity = kOwnersCapacity};
    {
        rg::PassUsageVisitor usages;
        usages.buffer(buffers.work, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        usages.buffer(buffers.meshlets, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);  // overflow flags
        usages.buffer(buffers.stats, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        if (useHiz) {
            usages.texture(*in.hiz, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                           gfx::ImageState::ShaderReadOnly,
                           {.aspect = gfx::Aspect::Color,
                            .baseMipLevel = 0,
                            .mipLevelCount = in.hizMips,
                            .baseArrayLayer = 0,
                            .layerCount = 1});
        }
        for (const rg::BufferHandle handle : in.readBuffers) {
            usages.buffer(handle, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
        }
        graph.addPass(pass == 1 ? "cull_meshes" : "cull_meshes_pass2", std::move(usages),
                      [this, meshesPush, meshGroups](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                          CullMeshesPush pc = meshesPush;
                          uint32_t groups = meshGroups;
                          if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                              pc.globals = {rt->scene.globals};
                              pc.mesh_instances = {rt->scene.meshInstances};
                              pc.settings = rt->scene.cullSettings;
                              groups = (rt->scene.meshInstanceCount + CULL_MESHES_GROUP_SIZE - 1) / CULL_MESHES_GROUP_SIZE;
                          }
                          pushAndDispatch(cmd, *bindless_, cullMeshes_, pc, groups);
                      });
    }

    const CullMeshletsPush meshletsPush{
        .globals = {in.globals},
        .mesh_instances = {in.meshInstances},
        .work = workRef(),
        .meshlet_head = meshletInstancesHead(),
        .first_pass_bits = bitsRef(),
        .settings = settings,
        .pass = static_cast<uint>(pass),
        .capacity = capacity,
        .args_capacity = maxMeshInstances_,
        .key_stride = stride,
        .key_bits = tracked ? static_cast<uint>(bitsNeeded) : 0U};  // only the cleared part
    {
        rg::PassUsageVisitor usages;
        usages.buffer(buffers.work, rg::UsageMode::Read, kCompute | gfx::Stage::DrawIndirect,
                      kStorageRead | gfx::Access::IndirectCommandRead);
        usages.buffer(buffers.meshlets, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        usages.buffer(buffers.bits, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        usages.buffer(buffers.stats, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        if (useHiz) {
            usages.texture(*in.hiz, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                           gfx::ImageState::ShaderReadOnly,
                           {.aspect = gfx::Aspect::Color,
                            .baseMipLevel = 0,
                            .mipLevelCount = in.hizMips,
                            .baseArrayLayer = 0,
                            .layerCount = 1});
        }
        for (const rg::BufferHandle handle : in.readBuffers) {
            usages.buffer(handle, rg::UsageMode::Read, kCompute, gfx::Access::ShaderStorageRead);
        }
        graph.addPass(pass == 1 ? "cull_meshlets" : "cull_meshlets_pass2", std::move(usages),
                      [this, meshletsPush, pass](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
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
                          cmd.bindPipeline(cullMeshlets_);
                          cmd.pushConstants({reinterpret_cast<const std::byte*>(&pc), sizeof(pc)});
                          cmd.dispatchIndirect(work_, offsetof(WorkExpansionHead, dispatchX));
                      });
    }

    const WriteCommandsPush commandsPush{.head = meshletInstancesHead(),
                                         .commands = commandsRef(),
                                         .capacity = capacity,
                                         .pass = static_cast<uint>(pass),
                                         .raster_commands = rasterCommandsRef()};
    {
        rg::PassUsageVisitor usages;
        usages.buffer(buffers.meshlets, rg::UsageMode::ReadWrite, kCompute, kStorageReadWrite);
        usages.buffer(buffers.commands, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite);
        graph.addPass(pass == 1 ? "write_commands" : "write_commands_pass2", std::move(usages),
                      [this, commandsPush](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                          WriteCommandsPush pc = commandsPush;
                          if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr &&
                              rt->scene.drawCapacity != 0) {
                              pc.capacity = std::min(rt->scene.drawCapacity, MESHLET_INSTANCE_CAPACITY);
                          }
                          pushAndDispatch(cmd, *bindless_, writeCommands_, pc, 1);
                      });
    }
}
