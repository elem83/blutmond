// TLAS of the ray tracing scene (see rt_scene.hpp).
//
// Instance layout (custom index = mesh index, mask 0xFF) and build parameters (PREFER_FAST_TRACE, no update) follow
// Scene::build_tlas_from_mesh_instances of Timberdoodle (src/scene/scene.cpp), Copyright 2023 Patrick Ahrens, Matej
// Sakmary, licensed under the Apache License 2.0 (https://github.com/Timberdoodle-Engine/Timberdoodle, LICENSE).
// Modified: Vulkan instead of Daxa, one instance per entity with a static TLAS rebuilt in place only when markDirty()
// was called, built through the frame graph.
#include <chrono>
#include <cstring>

#include "gfx/graph_exec.hpp"
#include "scene/rt_scene.hpp"
#include "scene/scene_collection.hpp"

#include <algorithm>
#include <print>

using vkw::chk;

namespace {

constexpr uint64_t kStorageAlignment = 256;

constexpr uint32_t kMaskOpaque = 0x01;
constexpr uint32_t kMaskTransmissive = 0x02;

auto groupIsTransmissive(const InstanceSource& src, uint32_t group) -> bool {
    const GPUMesh mesh = src.meshes[static_cast<size_t>(group) * MAX_LODS];
    const GPUMaterial material = src.materials[mesh.material_index];
    return material.transmission > 0.0F || material.volume_thickness > 0.0F;
}

auto instanceMask(const InstanceSource& src, uint32_t group) -> uint32_t {
    return groupIsTransmissive(src, group) ? (kMaskOpaque | kMaskTransmissive) : kMaskOpaque;
}

auto tlasGeometry(VkDeviceAddress instances) -> VkAccelerationStructureGeometryKHR {
    return {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
            .geometry = {.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                                       .arrayOfPointers = VK_FALSE,
                                       .data = {.deviceAddress = instances}}}};
}

}  // namespace

void RtScene::fillInstances(std::span<VkAccelerationStructureInstanceKHR> out, size_t& count) const {
    const InstanceSource src = scene_->instanceSource();
    count = 0;
    for (size_t e = 0; e < src.entityGroups.size(); ++e) {
        const uint32_t group = src.entityGroups[e];
        if (group >= blasAddress_.size() || blasAddress_[group] == 0) {
            continue;  // the group has no BLAS (empty / dropped)
        }
        if (count < out.size()) {
            VkAccelerationStructureInstanceKHR inst{};
            inst.transform = toVkTransform(toTransform3x4(src.entityWorld[e]));
            inst.instanceCustomIndex =
                (group * MAX_LODS) & 0xFFFFFFU;  // 24 bits: MAX_MESHES = 160000 fits; a GPUMesh index
            inst.mask = instanceMask(src, group);
            inst.instanceShaderBindingTableRecordOffset = 0;
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = blasAddress_[group];
            out[count] = inst;
        }
        ++count;
    }
}

void RtScene::fillInstances(const SceneCollection& collection, std::span<VkAccelerationStructureInstanceKHR> out,
                            size_t& count) const {
    const InstanceSource src = collection.instanceSource();
    count = 0;
    for (size_t e = 0; e < src.entityGroups.size(); ++e) {
        const uint32_t group = src.entityGroups[e];
        if (group >= blasAddress_.size() || blasAddress_[group] == 0) {
            continue;  // the group has no BLAS (empty / dropped)
        }
        if (count < out.size()) {
            VkAccelerationStructureInstanceKHR inst{};
            inst.transform = toVkTransform(toTransform3x4(src.entityWorld[e]));
            inst.instanceCustomIndex = (group * MAX_LODS) & 0xFFFFFFU;  // a combined GPUMesh index
            inst.mask = instanceMask(src, group);
            inst.instanceShaderBindingTableRecordOffset = 0;
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = blasAddress_[group];
            out[count] = inst;
        }
        ++count;
    }
}

namespace {
void fillRtInstancesFrom(const InstanceSource& src, std::span<RtInstance> out, size_t& count,
                         std::span<const VkDeviceAddress> blasAddress) {
    count = 0;
    for (size_t e = 0; e < src.entityGroups.size(); ++e) {
        const uint32_t group = src.entityGroups[e];
        if (group >= blasAddress.size() || blasAddress[group] == 0) {
            continue;
        }
        if (count < out.size()) {
            out[count] = {.mesh_index = (group * MAX_LODS) & 0xFFFFFFU, .entity_index = static_cast<uint32_t>(e)};
        }
        ++count;
    }
}
}  // namespace

void RtScene::fillRtInstances(std::span<RtInstance> out, size_t& count) const {
    fillRtInstancesFrom(scene_->instanceSource(), out, count, blasAddress_);
}

void RtScene::fillRtInstances(const SceneCollection& collection, std::span<RtInstance> out, size_t& count) const {
    fillRtInstancesFrom(collection.instanceSource(), out, count, blasAddress_);
}

void RtScene::buildTlas() {
    const auto start = std::chrono::steady_clock::now();
    if (scene_ == nullptr && collection_ == nullptr) {
        std::println(stderr, "RtScene::buildTlas: buildBlas() first");
        return;
    }
    size_t instanceCount = 0;
    if (scene_) {
        fillInstances({}, instanceCount);  // count only
    } else if (collection_) {
        fillInstances(*collection_, {}, instanceCount);  // count only
    }
    if (instanceCount == 0) {
        return;  // nothing to trace against: no TLAS, shaders keep enable_shadows = 0
    }
    tlasInstanceCount_ = static_cast<uint32_t>(instanceCount);
    const VkDevice device = ctx_->device.get();
    for (Buffer& b : instanceBuffers_) {
        b = createBuffer(*ctx_, instanceCount * sizeof(VkAccelerationStructureInstanceKHR),
                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, MemKind::HostSequential);
    }
    std::vector<RtInstance> rtInstances(instanceCount);
    size_t rtCount = 0;
    if (scene_) {
        fillRtInstances(rtInstances, rtCount);
    } else if (collection_) {
        fillRtInstances(*collection_, rtInstances, rtCount);
    }
    if (rtCount != instanceCount) {
        std::println(stderr, "rt: TLAS instance table count mismatch ({} != {})", rtCount, instanceCount);
        instanceCount = std::min(instanceCount, rtCount);
    }
    for (Buffer& b : rtInstanceBuffers_) {
        b = createBuffer(*ctx_, instanceCount * sizeof(RtInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         MemKind::HostSequential);
        std::memcpy(b.mapped, rtInstances.data(), rtInstances.size() * sizeof(RtInstance));
        flushBuffer(*ctx_, b);
    }

    const VkAccelerationStructureGeometryKHR geometry = tlasGeometry(instanceBuffers_[0].addr);
    const VkAccelerationStructureBuildGeometryInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1,
        .pGeometries = &geometry};
    const uint32_t primitives = tlasInstanceCount_;
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType =
                                                       VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &primitives,
                                            &sizes);

    const uint64_t storage = alignUp(sizes.accelerationStructureSize, kStorageAlignment);
    tlasBuffer_ = createBuffer(*ctx_, storage, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, MemKind::Device);
    const VkAccelerationStructureCreateInfoKHR ci{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                                                  .buffer = tlasBuffer_.handle(),
                                                  .offset = 0,
                                                  .size = sizes.accelerationStructureSize,
                                                  .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR};
    tlas_ = vkw::create<vkw::AccelerationStructure>(device, ci, vkCreateAccelerationStructureKHR);
    const uint64_t scratchAlign = std::max<uint64_t>(1, ctx_->asProps.minAccelerationStructureScratchOffsetAlignment);
    tlasScratch_ =
        createBuffer(*ctx_, sizes.buildScratchSize + scratchAlign, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device);
    tlasScratchAddress_ = alignUp(tlasScratch_.addr, scratchAlign);
    tlasState_ = {};
    scratchState_ = {};
    stats_.tlasInstances = tlasInstanceCount_;
    stats_.tlasBytes = storage;
    stats_.tlasScratchBytes = sizes.buildScratchSize;

    // Initial build through a private rg graph (blocking), then publish the descriptor.
    rg::RenderGraph graph;
    graph.setReferenceExtent({1, 1});
    const rg::BufferHandle tlasTarget = graph.importBuffer(
        tlasBuffer_.handle(),
        {.size = tlasBuffer_.size, .usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR}, tlasState_,
        "init.tlas");
    const rg::BufferHandle scratchTarget = graph.importBuffer(
        tlasScratch_.handle(), {.size = tlasScratch_.size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
        scratchState_, "init.scratch");
    dirty_ = true;
    recordTlasBuild(graph, {.tlas = tlasTarget, .scratch = scratchTarget}, 0);
    auto compiled = graph.compile();
    if (!compiled) {
        std::println(stderr, "rt: initial TLAS graph failed to compile: {}", compiled.error());
        std::exit(1);
    }
    rg::GraphExecutor executor(*ctx_, *bindless_);
    upload_->immediateSubmit([&](VkCommandBuffer cmd) { executor.execute(*compiled, cmd, 0, 0); });
    commitTlas(compiled->finalStates(), tlasTarget);
    commitScratch(compiled->finalStates(), scratchTarget);
    bindless_->setTlas(tlas_.get());
    stats_.tlasSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::println("rt: TLAS with {} instances, {:.2f} MB (+{:.2f} MB scratch), initial build {:.3f} s",
                 tlasInstanceCount_, static_cast<double>(storage) / (1024.0 * 1024.0),
                 static_cast<double>(sizes.buildScratchSize) / (1024.0 * 1024.0), stats_.tlasSeconds);
}

auto RtScene::recordTlasBuild(rg::RenderGraph& graph, const RtRgTlasTargets& targets, uint32_t frameIndex) -> bool {
    if (!tlas_ || !dirty_) {
        return false;
    }
    dirty_ = false;
    const Buffer& instanceBuffer = instanceBuffers_[frameIndex % kFramesInFlight];
    size_t count = 0;
    std::vector<VkAccelerationStructureInstanceKHR> instances(tlasInstanceCount_);
    if (scene_) {
        fillInstances(instances, count);
    } else if (collection_) {
        fillInstances(*collection_, instances, count);
    }
    if (count != tlasInstanceCount_) {
        std::println(stderr, "RtScene: the instance count changed ({} -> {}); the TLAS cannot be rebuilt in place",
                     tlasInstanceCount_, count);
        return false;
    }
    std::memcpy(instanceBuffer.mapped, instances.data(), instances.size() * sizeof(VkAccelerationStructureInstanceKHR));
    flushBuffer(*ctx_, instanceBuffer);

    constexpr VkPipelineStageFlags2 kBuild = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    rg::PassUsageVisitor usages;
    usages.buffer(targets.tlas, rg::UsageMode::Write, kBuild, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    usages.buffer(targets.scratch, rg::UsageMode::ReadWrite, kBuild,
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    graph.addPass(
        "build_tlas", std::move(usages),
        [this, instanceAddress = instanceBuffer.addr, primitives = tlasInstanceCount_](VkCommandBuffer cmd,
                                                                                       const rg::PassContext&) {
            const VkAccelerationStructureGeometryKHR geometry = tlasGeometry(instanceAddress);
            VkAccelerationStructureBuildGeometryInfoKHR info{
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
                .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                .dstAccelerationStructure = tlas_.get(),
                .geometryCount = 1,
                .pGeometries = &geometry};
            info.scratchData.deviceAddress = tlasScratchAddress_;
            const VkAccelerationStructureBuildRangeInfoKHR range{.primitiveCount = primitives};
            const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
            vkCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &pRange);
        },
        {.sideEffect = true});
    return true;
}

void RtScene::commitTlas(const rg::FinalStates& states, rg::BufferHandle tlas) {
    if (const ResourceState* state = rg::findFinalState(states, tlas.id); state != nullptr) {
        tlasState_ = *state;
    }
}

void RtScene::commitScratch(const rg::FinalStates& states, rg::BufferHandle scratch) {
    if (const ResourceState* state = rg::findFinalState(states, scratch.id); state != nullptr) {
        scratchState_ = *state;
    }
}
