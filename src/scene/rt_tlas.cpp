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

auto tlasGeometry(gfx::DeviceAddress instances) -> gfx::AccelerationStructureGeometry {
    return {.kind = gfx::AccelerationStructureGeometry::Kind::Instances, .instanceAddress = instances};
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
    const uint32_t primitives = static_cast<uint32_t>(instances.size());

    rg::RenderGraph graph;
    graph.setReferenceExtent({1, 1});
    constexpr gfx::Stage kBuild = gfx::Stage::AccelerationStructureBuild;
    std::array<rg::BufferHandle, kFramesInFlight> tlasTargets{};
    std::array<rg::BufferHandle, kFramesInFlight> scratchTargets{};
    for (uint32_t slot = 0; slot < kFramesInFlight; ++slot) {
        const gfx::AccelerationStructureGeometry geometry = tlasGeometry(instanceBuffers_[slot].addr);
        tlasTargets[slot] = graph.importBuffer(
            tlasBuffers_[slot],
            {.size = tlasBuffers_[slot].size, .usage = gfx::BufferUsage::AccelerationStructureStorage},
            tlasStates_[slot], std::format("init.tlas{}", slot));
        scratchTargets[slot] = graph.importBuffer(
            tlasScratch_[slot], {.size = tlasScratch_[slot].size, .usage = gfx::BufferUsage::Storage},
            scratchStates_[slot], std::format("init.scratch{}", slot));
        rg::PassUsageVisitor usages;
        usages.buffer(tlasTargets[slot], rg::UsageMode::Write, kBuild, gfx::Access::AccelerationStructureWrite);
        usages.buffer(scratchTargets[slot], rg::UsageMode::ReadWrite, kBuild,
                      gfx::Access::AccelerationStructureRead |
                          gfx::Access::AccelerationStructureWrite);
        const gfx::AccelerationStructure as = tlas_[slot];
        const gfx::DeviceAddress scratch = tlasScratchAddresses_[slot];
        graph.addPass(
            std::format("init_tlas{}", slot), std::move(usages),
            [geometry, as, scratch, primitives](gfx::CommandEncoder& cmd, const rg::PassContext&) {
                cmd.buildAccelerationStructures(std::array{gfx::AccelerationStructureBuildDesc{
                    .dst = as,
                    .scratch = scratch,
                    .preferFastTrace = true,
                    .geometry = geometry,
                    .primitiveCount = primitives}});
            },
            {.sideEffect = true});
    }
    auto compiled = graph.compile();
    if (!compiled) {
        std::println(stderr, "rt: initial TLAS graph failed to compile: {}", compiled.error());
        std::exit(1);
    }
    rg::GraphExecutor executor(*ctx_, *bindless_);
    upload_->immediateSubmit([&](gfx::CommandEncoder& cmd) { executor.execute(*compiled, cmd, 0, 0); });
    for (uint32_t slot = 0; slot < kFramesInFlight; ++slot) {
        commitTlas(slot, compiled->finalStates(), tlasTargets[slot]);
        commitScratch(slot, compiled->finalStates(), scratchTargets[slot]);
        bindless_->setTlas(slot, tlas_[slot]);
    }
    registryDirty_ = false;

    const uint32_t live = static_cast<uint32_t>(table.size());
    for (uint32_t slot = 0; slot < kFramesInFlight; ++slot) {
        tlasRuntime_[slot] = {.tlas = tlas_[slot],
                              .scratch = tlasScratchAddresses_[slot],
                              .instances = instanceBuffers_[slot].addr,
                              .primitiveCount = primitives,
                              .rtInstances = {.slot = rtInstanceSlots_[slot], .elem = 0},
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
    const gfx::AccelerationStructureGeometry geometry = tlasGeometry(0);
    const gfx::AccelerationStructureBuildSizes sizes = gfx::accelerationStructureBuildSizes(
        *ctx_, {.type = gfx::AccelerationStructureType::TopLevel, .geometry = geometry, .primitiveCount = capacity});
    uint64_t updateScratch = 0;
    if (allowUpdate) {
        const gfx::AccelerationStructureBuildSizes updateSizes = gfx::accelerationStructureBuildSizes(
            *ctx_, {.type = gfx::AccelerationStructureType::TopLevel,
                    .update = true,
                    .geometry = geometry,
                    .primitiveCount = capacity});
        updateScratch = std::max(updateSizes.buildScratchSize, updateSizes.updateScratchSize);
    }

    const uint64_t storage = alignUp(sizes.accelerationStructureSize, kStorageAlignment);
    const uint64_t scratchAlign = gfx::accelerationStructureScratchAlignment(*ctx_);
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
            createBuffer(*ctx_, storage, gfx::BufferUsage::AccelerationStructureStorage, MemKind::Device);
        tlas_[slot] = gfx::createAccelerationStructure(*ctx_, tlasBuffers_[slot], 0, sizes.accelerationStructureSize,
                                                       gfx::AccelerationStructureType::TopLevel);
        tlasScratch_[slot] =
            createBuffer(*ctx_, scratchBytes + scratchAlign, gfx::BufferUsage::Storage, MemKind::Device);
        tlasScratchAddresses_[slot] = alignUp(tlasScratch_[slot].addr, scratchAlign);
        forceFullBuild_[slot] = true;
    }
    for (Buffer& buffer : instanceBuffers_) {
        buffer = createBuffer(*ctx_, gfx::DeviceSize{capacity} * sizeof(VkAccelerationStructureInstanceKHR),
                              gfx::BufferUsage::AccelerationStructureBuildInput,
                              MemKind::HostSequential);
    }
    for (uint32_t slot = 0; slot < kFramesInFlight; ++slot) {
        rtInstanceBuffers_[slot] =
            createBuffer(*ctx_, gfx::DeviceSize{capacity} * sizeof(RtInstance), gfx::BufferUsage::Storage,
                         MemKind::HostSequential);
        registerHeapBuffer(bindless_, BufferHeapKind::RtInstance, rtInstanceBuffers_[slot], rtInstanceSlots_[slot]);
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
    Buffer& instanceBuffer = instanceBuffers_[slot];
    Buffer& rtInstanceBuffer = rtInstanceBuffers_[slot];
    std::memcpy(instanceBuffer.mapped, instances.data(),
                instances.size() * sizeof(VkAccelerationStructureInstanceKHR));
    flushBuffer(*ctx_, instanceBuffer, 0, instances.size() * sizeof(VkAccelerationStructureInstanceKHR));
    std::memcpy(rtInstanceBuffer.mapped, table.data(), table.size() * sizeof(RtInstance));
    flushBuffer(*ctx_, rtInstanceBuffer, 0, table.size() * sizeof(RtInstance));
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

    runtime.tlas = tlas_[slot];
    runtime.scratch = tlasScratchAddresses_[slot];
    runtime.instances = instanceBuffer.addr;
    runtime.primitiveCount = static_cast<uint32_t>(lastInstances_[slot].size());
    runtime.rtInstances = {.slot = rtInstanceSlots_[slot], .elem = 0};
    runtime.rtInstanceCount = static_cast<uint32_t>(lastTable_[slot].size());
    tlasInstanceCount_ = runtime.rtInstanceCount;
}

auto RtScene::recordTlasBuild(rg::RenderGraph& graph, const RtRgTlasTargets& targets, const uint32_t slot) -> bool {
    if (!hasTlas()) {
        return false;
    }
    constexpr gfx::Stage kBuild = gfx::Stage::AccelerationStructureBuild;
    recordSkinCompute(graph);
    recordDisplaceCompute(graph);
    const std::vector<rg::BufferHandle> dynHandles = recordBlasRefit(graph);
    rg::PassUsageVisitor usages;
    for (const rg::BufferHandle handle : dynHandles) {
        usages.buffer(handle, rg::UsageMode::Read, kBuild, gfx::Access::AccelerationStructureRead);
    }
    usages.buffer(targets.tlas, rg::UsageMode::ReadWrite, kBuild,
                  gfx::Access::AccelerationStructureRead |
                      gfx::Access::AccelerationStructureWrite);
    usages.buffer(targets.scratch, rg::UsageMode::ReadWrite, kBuild,
                  gfx::Access::AccelerationStructureRead |
                      gfx::Access::AccelerationStructureWrite);
    graph.addPass(
        "build_tlas", std::move(usages),
        [](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
            const frame::FrameRuntime* runtime = ctx.frame<frame::FrameRuntime>();
            if (runtime == nullptr || !runtime->scene.tlasBuild) {
                return;
            }
            const frame::SceneChainRuntime& scene = runtime->scene;
            cmd.buildAccelerationStructures(std::array{gfx::AccelerationStructureBuildDesc{
                .dst = scene.tlas,
                .src = scene.tlasUpdate ? scene.tlas : gfx::AccelerationStructure{},
                .scratch = scene.tlasScratch,
                .update = scene.tlasUpdate,
                .preferFastTrace = true,
                .geometry = tlasGeometry(scene.tlasInstances),
                .primitiveCount = scene.tlasInstanceCount}});
        },
        {.sideEffect = true});
    return tlasRuntime_[slot % kFramesInFlight].build;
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
