// TLAS of the ray tracing scene (see rt_scene.hpp).
//
// Instance layout (custom index = mesh index, mask = RT_MASK_*) follows
// Scene::build_tlas_from_mesh_instances of Timberdoodle (src/scene/scene.cpp),
// Copyright 2023 Patrick Ahrens, Matej Sakmary, licensed under the Apache
// License 2.0 (https://github.com/Timberdoodle-Engine/Timberdoodle, LICENSE).
#include <chrono>
#include <cstring>

#include "frame/frame.hpp"
#include "gfx/graph_exec.hpp"
#include "scene/rt_scene.hpp"
#include "scene/scene_collection.hpp"
#include "shared/cull.inl"

#include <algorithm>
#include <print>

namespace {

constexpr uint64_t kStorageAlignment = 256;

auto nextPow2(uint32_t v) -> uint32_t {
    if (v <= 1) {
        return 1;
    }
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1;
}

auto materialRow(const InstanceSource& src, size_t e, uint32_t group) -> uint32_t {
    if (e < src.entityMaterial.size() && src.entityMaterial[e] != MESH_INSTANCE_MATERIAL_USE_MESH) {
        return src.entityMaterial[e];
    }
    const size_t base = static_cast<size_t>(group) * MAX_LODS;
    return base < src.meshes.size() ? src.meshes[base].material_index : 0U;
}

auto isTransmissive(const InstanceSource& src, uint32_t material) -> bool {
    if (material >= src.materials.size()) {
        return false;
    }
    const GPUMaterial& m = src.materials[material];
    return m.transmission > 0.0F || m.volume_thickness > 0.0F;
}

auto tlasGeometry(VkDeviceAddress instances) -> VkAccelerationStructureGeometryKHR {
    return {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
            .geometry = {.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                                       .arrayOfPointers = VK_FALSE,
                                       .data = {.deviceAddress = instances}}}};
}

}  // namespace

void RtScene::fillTlasData(const InstanceSource& src, std::vector<VkAccelerationStructureInstanceKHR>& instances,
                           std::vector<RtInstance>& table) const {
    instances.clear();
    table.clear();
    instances.reserve(src.entityGroups.size() + 1);
    table.reserve(src.entityGroups.size());

    for (size_t e = 0; e < src.entityGroups.size(); ++e) {
        const uint32_t group = src.entityGroups[e];
        const uint32_t slot = e < src.entityIndex.size() ? src.entityIndex[e] : static_cast<uint32_t>(e);
        const auto dynIt = dynBlas_.find(slot);
        const uint64_t blasAddr = dynIt != dynBlas_.end() ? dynIt->second.address
                                                          : (group < blasAddress_.size() ? blasAddress_[group] : 0);
        if (blasAddr == 0) {
            continue;
        }
        const uint32_t meshIndex = (group * MAX_LODS) & 0xFFFFFFU;
        const uint32_t material = materialRow(src, e, group);
        const uint32_t flags = e < src.entityFlags.size() ? src.entityFlags[e] : 1U;
        VkAccelerationStructureInstanceKHR inst{};
        inst.transform = toVkTransform(toTransform3x4(src.entityWorld[e]));
        inst.instanceCustomIndex = meshIndex;
        inst.instanceShaderBindingTableRecordOffset = 0;
        inst.mask = (isTransmissive(src, material) ? (RT_MASK_OPAQUE | RT_MASK_TRANSMISSIVE) : RT_MASK_OPAQUE) |
                    ((flags & 1U) != 0 ? RT_MASK_SHADOW : 0U);
        inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        inst.accelerationStructureReference = blasAddr;
        instances.push_back(inst);
        table.push_back({.mesh_index = meshIndex, .entity_index = slot, .material_index = material, .reserved = 0});
    }

    if (instances.empty()) {
        uint64_t dummyBlas = 0;
        for (const uint64_t address : blasAddress_) {
            if (address != 0) {
                dummyBlas = address;
                break;
            }
        }
        if (dummyBlas != 0) {
            VkAccelerationStructureInstanceKHR dummy{};
            dummy.transform = toVkTransform(toTransform3x4(glm::mat4{1.0F}));
            dummy.mask = 0;
            dummy.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            dummy.accelerationStructureReference = dummyBlas;
            instances.push_back(dummy);
        }
    }
}

void RtScene::buildTlas() {
    const auto start = std::chrono::steady_clock::now();
    if (scene_ == nullptr && collection_ == nullptr) {
        std::println(stderr, "RtScene::buildTlas: buildBlas() first");
        return;
    }
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    std::vector<RtInstance> table;
    if (scene_ != nullptr) {
        fillTlasData(scene_->instanceSource(), instances, table);
    } else {
        fillTlasData(collection_->instanceSource(), instances, table);
    }
    if (instances.empty()) {
        return;
    }
    tlasInstanceCount_ = static_cast<uint32_t>(table.size());
    growTlas(static_cast<uint32_t>(instances.size()), 0, false);

    for (uint32_t slot = 0; slot < kFramesInFlight; ++slot) {
        Buffer& buffer = instanceBuffers_[slot];
        std::memcpy(buffer.mapped, instances.data(), instances.size() * sizeof(VkAccelerationStructureInstanceKHR));
        flushBuffer(*ctx_, buffer, 0, instances.size() * sizeof(VkAccelerationStructureInstanceKHR));
        Buffer& rtBuffer = rtInstanceBuffers_[slot];
        std::memcpy(rtBuffer.mapped, table.data(), table.size() * sizeof(RtInstance));
        flushBuffer(*ctx_, rtBuffer, 0, table.size() * sizeof(RtInstance));
        lastInstances_[slot] = instances;
        lastTable_[slot] = table;
        consecutiveUpdates_[slot] = 0;
        forceFullBuild_[slot] = false;
    }
    const VkAccelerationStructureGeometryKHR geometry = tlasGeometry(instanceBuffers_[0].addr);
    const VkAccelerationStructureBuildGeometryInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .dstAccelerationStructure = VK_NULL_HANDLE,
        .geometryCount = 1,
        .pGeometries = &geometry};
    const uint32_t primitives = static_cast<uint32_t>(instances.size());

    rg::RenderGraph graph;
    graph.setReferenceExtent({1, 1});
    constexpr VkPipelineStageFlags2 kBuild = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    std::array<rg::BufferHandle, kFramesInFlight> tlasTargets{};
    std::array<rg::BufferHandle, kFramesInFlight> scratchTargets{};
    for (uint32_t slot = 0; slot < kFramesInFlight; ++slot) {
        tlasTargets[slot] = graph.importBuffer(
            tlasBuffers_[slot].handle(),
            {.size = tlasBuffers_[slot].size, .usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR},
            tlasStates_[slot], std::format("init.tlas{}", slot));
        scratchTargets[slot] = graph.importBuffer(
            tlasScratch_[slot].handle(), {.size = tlasScratch_[slot].size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
            scratchStates_[slot], std::format("init.scratch{}", slot));
        rg::PassUsageVisitor usages;
        usages.buffer(tlasTargets[slot], rg::UsageMode::Write, kBuild, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
        usages.buffer(scratchTargets[slot], rg::UsageMode::ReadWrite, kBuild,
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                          VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
        const VkAccelerationStructureKHR as = tlas_[slot].get();
        const VkDeviceAddress scratch = tlasScratchAddresses_[slot];
        graph.addPass(
            std::format("init_tlas{}", slot), std::move(usages),
            [info, as, scratch, primitives](VkCommandBuffer cmd, const rg::PassContext&) {
                VkAccelerationStructureBuildGeometryInfoKHR local = info;
                local.dstAccelerationStructure = as;
                local.scratchData.deviceAddress = scratch;
                const VkAccelerationStructureBuildRangeInfoKHR range{.primitiveCount = primitives};
                const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
                vkCmdBuildAccelerationStructuresKHR(cmd, 1, &local, &pRange);
            },
            {.sideEffect = true});
    }
    auto compiled = graph.compile();
    if (!compiled) {
        std::println(stderr, "rt: initial TLAS graph failed to compile: {}", compiled.error());
        std::exit(1);
    }
    rg::GraphExecutor executor(*ctx_, *bindless_);
    upload_->immediateSubmit([&](VkCommandBuffer cmd) { executor.execute(*compiled, cmd, 0, 0); });
    for (uint32_t slot = 0; slot < kFramesInFlight; ++slot) {
        commitTlas(slot, compiled->finalStates(), tlasTargets[slot]);
        commitScratch(slot, compiled->finalStates(), scratchTargets[slot]);
        bindless_->setTlas(slot, tlas_[slot].get());
    }
    registryDirty_ = false;

    const uint32_t live = static_cast<uint32_t>(table.size());
    for (uint32_t slot = 0; slot < kFramesInFlight; ++slot) {
        tlasRuntime_[slot] = {.tlas = tlas_[slot].get(),
                              .scratch = tlasScratchAddresses_[slot],
                              .instances = instanceBuffers_[slot].addr,
                              .primitiveCount = primitives,
                              .rtInstances = rtInstanceBuffers_[slot].addr,
                              .rtInstanceCount = live,
                              .build = false,
                              .update = false};
    }
    stats_.tlasInstances = live;
    stats_.tlasSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::println("rt: TLAS with {} live instance(s) ({} slot(s)), capacity {}, {:.2f} MB (+{:.2f} MB scratch), "
                 "initial build {:.3f} s",
                 live, kFramesInFlight, tlasCapacity_,
                 static_cast<double>(tlasBuffers_[0].size) * kFramesInFlight / (1024.0 * 1024.0),
                 static_cast<double>(tlasScratch_[0].size) * kFramesInFlight / (1024.0 * 1024.0), stats_.tlasSeconds);
}

void RtScene::growTlas(const uint32_t required, const uint64_t frameIndex, const bool allowUpdate) {
    const uint32_t capacity = nextPow2(std::max(required, 1U));
    if (capacity == tlasCapacity_ && updatable_ == allowUpdate && tlas_[0]) {
        return;
    }
    const VkDevice device = ctx_->device.get();
    const VkAccelerationStructureGeometryKHR geometry = tlasGeometry(0);
    VkAccelerationStructureBuildGeometryInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                 (allowUpdate ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0U),
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1,
        .pGeometries = &geometry};
    uint32_t primitives = capacity;
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType =
                                                       VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &primitives,
                                            &sizes);
    uint64_t updateScratch = 0;
    if (allowUpdate) {
        VkAccelerationStructureBuildGeometryInfoKHR updateInfo = info;
        updateInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        VkAccelerationStructureBuildSizesInfoKHR updateSizes{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &updateInfo,
                                                &primitives, &updateSizes);
        updateScratch = updateSizes.buildScratchSize;
    }

    const uint64_t storage = alignUp(sizes.accelerationStructureSize, kStorageAlignment);
    const uint64_t scratchAlign =
        std::max<uint64_t>(1, ctx_->asProps.minAccelerationStructureScratchOffsetAlignment);
    const uint64_t scratchBytes = std::max(sizes.buildScratchSize, updateScratch);

    for (uint32_t slot = 0; slot < kFramesInFlight; ++slot) {
        tlasRetired_.push_back(
            {.frame = frameIndex, .buffer = std::move(tlasBuffers_[slot]), .as = std::move(tlas_[slot])});
        tlasRetired_.push_back({.frame = frameIndex, .buffer = std::move(tlasScratch_[slot])});
        tlasBuffers_[slot] = {};
        tlasScratch_[slot] = {};
        tlasStates_[slot] = {};
        scratchStates_[slot] = {};
    }
    for (Buffer& buffer : instanceBuffers_) {
        tlasRetired_.push_back({.frame = frameIndex, .buffer = std::move(buffer)});
    }
    for (Buffer& buffer : rtInstanceBuffers_) {
        tlasRetired_.push_back({.frame = frameIndex, .buffer = std::move(buffer)});
    }

    for (uint32_t slot = 0; slot < kFramesInFlight; ++slot) {
        tlasBuffers_[slot] =
            createBuffer(*ctx_, storage, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, MemKind::Device);
        const VkAccelerationStructureCreateInfoKHR ci{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
            .buffer = tlasBuffers_[slot].handle(),
            .offset = 0,
            .size = sizes.accelerationStructureSize,
            .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR};
        tlas_[slot] = vkw::create<vkw::AccelerationStructure>(device, ci, vkCreateAccelerationStructureKHR);
        tlasScratch_[slot] =
            createBuffer(*ctx_, scratchBytes + scratchAlign, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device);
        tlasScratchAddresses_[slot] = alignUp(tlasScratch_[slot].addr, scratchAlign);
        forceFullBuild_[slot] = true;
    }
    for (Buffer& buffer : instanceBuffers_) {
        buffer = createBuffer(*ctx_, VkDeviceSize{capacity} * sizeof(VkAccelerationStructureInstanceKHR),
                              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                              MemKind::HostSequential);
    }
    for (Buffer& buffer : rtInstanceBuffers_) {
        buffer = createBuffer(*ctx_, VkDeviceSize{capacity} * sizeof(RtInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              MemKind::HostSequential);
    }
    tlasCapacity_ = capacity;
    updatable_ = allowUpdate;
    registryDirty_ = true;
    ++stats_.tlasGrowths;
    stats_.tlasBytes = storage * kFramesInFlight;
    stats_.tlasScratchBytes = scratchBytes * kFramesInFlight;
}

void RtScene::collectTlasRetired(const uint64_t frameIndex) {
    if (tlasRetired_.empty()) {
        return;
    }
    std::vector<RetiredTlas> keep;
    keep.reserve(tlasRetired_.size());
    for (RetiredTlas& entry : tlasRetired_) {
        if (frameIndex >= entry.frame + kFramesInFlight) {
        } else {
            keep.push_back(std::move(entry));
        }
    }
    tlasRetired_ = std::move(keep);
}

void RtScene::prepareTlas(const InstanceSource& source, const uint32_t frameSlot, const uint64_t frameIndex) {
    const uint32_t slot = frameSlot % kFramesInFlight;
    collectTlasRetired(frameIndex);
    TlasRuntime& runtime = tlasRuntime_[slot];
    runtime.build = false;
    runtime.update = false;
    if (!tlas_[slot]) {
        return;
    }
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    std::vector<RtInstance> table;
    fillTlasData(source, instances, table);
    if (instances.empty()) {
        return;
    }
    if (instances.size() > tlasCapacity_) {
        growTlas(static_cast<uint32_t>(instances.size()), frameIndex, true);
    }
    Buffer& instanceBuffer = instanceBuffers_[slot];
    Buffer& rtInstanceBuffer = rtInstanceBuffers_[slot];
    std::memcpy(instanceBuffer.mapped, instances.data(),
                instances.size() * sizeof(VkAccelerationStructureInstanceKHR));
    flushBuffer(*ctx_, instanceBuffer, 0, instances.size() * sizeof(VkAccelerationStructureInstanceKHR));
    std::memcpy(rtInstanceBuffer.mapped, table.data(), table.size() * sizeof(RtInstance));
    flushBuffer(*ctx_, rtInstanceBuffer, 0, table.size() * sizeof(RtInstance));

    const bool tableChanged = table.size() != lastTable_[slot].size() ||
                              (table.size() != 0 && std::memcmp(table.data(), lastTable_[slot].data(),
                                                                 table.size() * sizeof(RtInstance)) != 0);
    const bool transformsChanged =
        instances.size() != lastInstances_[slot].size() ||
        (instances.size() != 0 &&
         std::memcmp(instances.data(), lastInstances_[slot].data(),
                     instances.size() * sizeof(VkAccelerationStructureInstanceKHR)) != 0);

    if (!updatable_ && (forceFullBuild_[slot] || tableChanged || transformsChanged)) {
        growTlas(std::max(tlasCapacity_, static_cast<uint32_t>(instances.size())), frameIndex, true);
    }
    if (forceFullBuild_[slot] || tableChanged) {
        runtime.build = true;
        runtime.update = false;
        consecutiveUpdates_[slot] = 0;
        forceFullBuild_[slot] = false;
        ++stats_.tlasBuilds;
    } else if (transformsChanged) {
        if (consecutiveUpdates_[slot] < 8) {
            runtime.build = true;
            runtime.update = true;
            ++consecutiveUpdates_[slot];
            ++stats_.tlasUpdates;
        } else {
            runtime.build = true;
            runtime.update = false;
            consecutiveUpdates_[slot] = 0;
            ++stats_.tlasBuilds;
        }
    }
    lastTable_[slot] = std::move(table);
    lastInstances_[slot] = std::move(instances);

    runtime.tlas = tlas_[slot].get();
    runtime.scratch = tlasScratchAddresses_[slot];
    runtime.instances = instanceBuffer.addr;
    runtime.primitiveCount = static_cast<uint32_t>(lastInstances_[slot].size());
    runtime.rtInstances = rtInstanceBuffer.addr;
    runtime.rtInstanceCount = static_cast<uint32_t>(lastTable_[slot].size());
    tlasInstanceCount_ = runtime.rtInstanceCount;
}

auto RtScene::recordTlasBuild(rg::RenderGraph& graph, const RtRgTlasTargets& targets, const uint32_t frameIndex) -> bool {
    if (!hasTlas()) {
        return false;
    }
    constexpr VkPipelineStageFlags2 kBuild = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    recordSkinCompute(graph);
    const std::vector<rg::BufferHandle> dynHandles = recordBlasRefit(graph);
    rg::PassUsageVisitor usages;
    for (const rg::BufferHandle handle : dynHandles) {
        usages.buffer(handle, rg::UsageMode::Read, kBuild, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    }
    usages.buffer(targets.tlas, rg::UsageMode::ReadWrite, kBuild,
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    usages.buffer(targets.scratch, rg::UsageMode::ReadWrite, kBuild,
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    graph.addPass(
        "build_tlas", std::move(usages),
        [](VkCommandBuffer cmd, const rg::PassContext& ctx) {
            const frame::FrameRuntime* runtime = ctx.frame<frame::FrameRuntime>();
            if (runtime == nullptr || !runtime->scene.tlasBuild) {
                return;
            }
            const frame::SceneChainRuntime& scene = runtime->scene;
            const VkAccelerationStructureGeometryKHR geometry = tlasGeometry(scene.tlasInstances);
            VkAccelerationStructureBuildGeometryInfoKHR info{
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                         VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
                .mode = scene.tlasUpdate ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                         : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                .srcAccelerationStructure = scene.tlasUpdate ? scene.tlas : VK_NULL_HANDLE,
                .dstAccelerationStructure = scene.tlas,
                .geometryCount = 1,
                .pGeometries = &geometry};
            info.scratchData.deviceAddress = scene.tlasScratch;
            const VkAccelerationStructureBuildRangeInfoKHR range{.primitiveCount = scene.tlasInstanceCount};
            const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
            vkCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &pRange);
        },
        {.sideEffect = true});
    return tlasRuntime_[frameIndex % kFramesInFlight].build;
}

void RtScene::commitTlas(const uint32_t frameSlot, const rg::FinalStates& states, const rg::BufferHandle tlas) {
    if (const ResourceState* state = rg::findFinalState(states, tlas.id); state != nullptr) {
        tlasStates_[frameSlot % kFramesInFlight] = *state;
    }
}

void RtScene::commitScratch(const uint32_t frameSlot, const rg::FinalStates& states, const rg::BufferHandle scratch) {
    if (const ResourceState* state = rg::findFinalState(states, scratch.id); state != nullptr) {
        scratchStates_[frameSlot % kFramesInFlight] = *state;
    }
}
