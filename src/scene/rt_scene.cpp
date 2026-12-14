#include "scene/rt_scene.hpp"

#include <chrono>

#include "frame/frame.hpp"
#include "gfx/pipelines.hpp"
#include "scene/scene_collection.hpp"

#include <algorithm>
#include <cstring>
#include <print>

using vkw::chk;

// BLAS build structure after Scene::create_mesh_acceleration_structures of Timberdoodle (src/scene/scene.cpp),
// Copyright 2023 Patrick Ahrens, Matej Sakmary, licensed under the Apache License 2.0
// (https://github.com/Timberdoodle-Engine/Timberdoodle, LICENSE): per mesh geometry flags OPAQUE unless the material
// alpha-discards, PREFER_FAST_TRACE builds, scratch offsets rounded up to
// minAccelerationStructureScratchOffsetAlignment, storage rounded up to 256 bytes. Modified: Vulkan instead of Daxa,
// all builds batched into few build calls with one shared scratch buffer, followed by compaction.

auto planBuildBatches(std::span<const uint64_t> scratchSizes, uint64_t budget) -> std::vector<BuildBatch> {
    std::vector<BuildBatch> batches;
    for (size_t i = 0; i < scratchSizes.size(); ++i) {
        if (!batches.empty() && batches.back().scratchBytes + scratchSizes[i] <= budget) {
            ++batches.back().count;
            batches.back().scratchBytes += scratchSizes[i];
        } else {
            batches.push_back({.first = i, .count = 1, .scratchBytes = scratchSizes[i]});
        }
    }
    return batches;
}

auto maxBatchScratch(std::span<const BuildBatch> batches) -> uint64_t {
    uint64_t most = 0;
    for (const BuildBatch& b : batches) {
        most = std::max(most, b.scratchBytes);
    }
    return most;
}

auto toVkTransform(const Transform3x4& t) -> VkTransformMatrixKHR {
    VkTransformMatrixKHR m{};
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 4; ++c) {
            m.matrix[r][c] = t.row[r][static_cast<glm::length_t>(c)];
        }
    }
    return m;
}

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint64_t kStorageAlignment = 256;                // acceleration structure offset alignment (spec)
constexpr uint64_t kPoolChunkBytes = uint64_t{256} << 20;  // one BLAS storage buffer holds many BLAS
constexpr uint64_t kScratchBudget = uint64_t{128} << 20;   // summed scratch of one build call

constexpr VkAccessFlags2 kAsRead = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
constexpr VkAccessFlags2 kAsWrite = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

// Bump allocator over acceleration-structure storage buffers.
class StoragePool {
   public:
    struct Slot {
        VkBuffer buffer = VK_NULL_HANDLE;
        uint64_t offset = 0;
    };
    StoragePool(const Context& ctx, std::vector<Buffer>& chunks) : ctx_(&ctx), chunks_(&chunks) {}

    auto alloc(uint64_t size) -> Slot {
        size = alignUp(size, kStorageAlignment);
        if (chunks_->empty() || used_ + size > chunks_->back().size) {
            chunks_->push_back(createBuffer(*ctx_, std::max(kPoolChunkBytes, size),
                                            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, MemKind::Device));
            used_ = 0;
        }
        const Slot slot{.buffer = chunks_->back().handle(), .offset = used_};
        used_ += size;
        return slot;
    }

   private:
    const Context* ctx_;
    std::vector<Buffer>* chunks_;
    uint64_t used_ = 0;
};

auto createAs(const Context& ctx, const StoragePool::Slot& slot, uint64_t size, VkAccelerationStructureTypeKHR type)
    -> vkw::AccelerationStructure {
    const VkAccelerationStructureCreateInfoKHR ci{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                                                  .buffer = slot.buffer,
                                                  .offset = slot.offset,
                                                  .size = size,
                                                  .type = type};
    return vkw::create<vkw::AccelerationStructure>(ctx.device.get(), ci, vkCreateAccelerationStructureKHR);
}

auto asAddress(const Context& ctx, VkAccelerationStructureKHR as) -> VkDeviceAddress {
    const VkAccelerationStructureDeviceAddressInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = as};
    return vkGetAccelerationStructureDeviceAddressKHR(ctx.device.get(), &info);
}

void asBuildBarrier(VkCommandBuffer cmd) {
    const VkMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                   .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                   .srcAccessMask = kAsWrite,
                                   .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                   .dstAccessMask = kAsRead | kAsWrite};
    const VkDependencyInfo dep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(cmd, &dep);
}

auto seconds(Clock::time_point since) -> double {
    return std::chrono::duration<double>(Clock::now() - since).count();
}

constexpr double kMiB = 1024.0 * 1024.0;

}  // namespace

RtScene::RtScene(const Context& ctx, Bindless& bindless, UploadContext& upload)
    : ctx_(&ctx), bindless_(&bindless), upload_(&upload) {
    const vkw::ShaderModule module = loadShader(ctx, "skin_vertices");
    skinPipeline_ = createComputePipeline(ctx, bindless, module.get(), "skinMain", false);
}

RtScene::~RtScene() = default;

void RtScene::build(const Scene& scene, bool compact) {
    collection_ = nullptr;
    scene_ = &scene;
    buildBlas(scene, compact);
    buildTlas();
}

void RtScene::build(const SceneCollection& collection, bool compact) {
    scene_ = nullptr;
    collection_ = &collection;
    buildBlas(collection, compact);
    buildTlas();
}

void RtScene::buildBlas(const Scene& scene, bool compact) {
    scene_ = &scene;
    buildBlasFromSource(scene.instanceSource(), compact);
}

void RtScene::buildBlas(const SceneCollection& collection, bool compact) {
    collection_ = &collection;
    buildBlasFromSource(collection.instanceSource(), compact);
}

void RtScene::buildBlasFromSource(const InstanceSource& src, bool compact) {
    const auto start = Clock::now();
    const VkDevice device = ctx_->device.get();
    const size_t groupCount = src.lodCounts.size();
    blasAddress_.assign(groupCount, 0);
    blas_.clear();
    blasStorage_.clear();
    dynBlas_.clear();
    dynBlasExcluded_.clear();
    skinVertAddrs_ = {};
    skinVertAddrCpu_.clear();
    skinVertCapacity_ = 0;
    stats_ = {};
    upload_->flush();  // pending copies (mesh blobs) must have run before the builds read them

    // One BLAS per mesh group, LOD 0.
    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
    std::vector<uint32_t> itemGroup;
    geometries.reserve(groupCount);  // infos point into this vector: it must never reallocate
    const VkBuildAccelerationStructureFlagsKHR flags =
        VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
        (compact ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR : 0U);
    for (size_t g = 0; g < groupCount; ++g) {
        const GPUMesh& mesh = src.meshes[g * MAX_LODS];
        if (mesh.primitive_count == 0 || mesh.vertex_count == 0 || mesh.positions.address == 0 ||
            mesh.primitive_indices.address == 0) {
            continue;
        }
        const bool alphaMasked = mesh.material_index < src.materials.size() &&
                                 (src.materials[mesh.material_index].flags & MATERIAL_FLAG_ALPHA_DISCARD) != 0U;
        const bool transmissive = mesh.material_index < src.materials.size() &&
                                  src.materials[mesh.material_index].material_class == MATERIAL_CLASS_TRANSMISSIVE;
        geometries.push_back(VkAccelerationStructureGeometryKHR{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .geometry = {.triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                                       .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                                       .vertexData = {.deviceAddress = mesh.positions.address},
                                       .vertexStride = sizeof(float3),
                                       .maxVertex = mesh.vertex_count - 1,
                                       .indexType = VK_INDEX_TYPE_UINT32,
                                       .indexData = {.deviceAddress = mesh.primitive_indices.address}}},
            .flags = (alphaMasked || transmissive) ? VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR
                                                   : VK_GEOMETRY_OPAQUE_BIT_KHR});
        infos.push_back(VkAccelerationStructureBuildGeometryInfoKHR{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
            .flags = flags,
            .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            .geometryCount = 1,
            .pGeometries = &geometries.back()});
        ranges.push_back({.primitiveCount = mesh.primitive_count});
        itemGroup.push_back(static_cast<uint32_t>(g));
        stats_.blasTriangles += mesh.primitive_count;
    }
    const size_t count = infos.size();
    stats_.blasCount = static_cast<uint32_t>(count);
    if (count == 0) {
        return;
    }

    // Sizes.
    const uint64_t scratchAlign = std::max<uint64_t>(1, ctx_->asProps.minAccelerationStructureScratchOffsetAlignment);
    std::vector<uint64_t> asSize(count);
    std::vector<uint64_t> scratchSize(count);
    for (size_t i = 0; i < count; ++i) {
        VkAccelerationStructureBuildSizesInfoKHR sizes{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &infos[i],
                                                &ranges[i].primitiveCount, &sizes);
        asSize[i] = sizes.accelerationStructureSize;
        scratchSize[i] = alignUp(sizes.buildScratchSize, scratchAlign);
        stats_.blasBytesBuilt += alignUp(asSize[i], kStorageAlignment);
    }
    const std::vector<BuildBatch> batches = planBuildBatches(scratchSize, kScratchBudget);
    stats_.blasBatches = static_cast<uint32_t>(batches.size());
    stats_.blasScratchBytes = maxBatchScratch(batches);

    std::vector<Buffer> tempStorage;
    StoragePool buildPool{*ctx_, compact ? tempStorage : blasStorage_};
    std::vector<vkw::AccelerationStructure> built;
    built.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        built.push_back(
            createAs(*ctx_, buildPool.alloc(asSize[i]), asSize[i], VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR));
        infos[i].dstAccelerationStructure = built.back().get();
    }

    const Buffer scratch = createBuffer(*ctx_, stats_.blasScratchBytes + scratchAlign,
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device);
    const VkDeviceAddress scratchBase = alignUp(scratch.addr, scratchAlign);
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePtrs(count);
    for (const BuildBatch& batch : batches) {
        uint64_t offset = 0;
        for (size_t i = batch.first; i < batch.first + batch.count; ++i) {
            infos[i].scratchData.deviceAddress = scratchBase + offset;
            offset += scratchSize[i];
        }
    }
    for (size_t i = 0; i < count; ++i) {
        rangePtrs[i] = &ranges[i];
    }

    VkQueryPool queries = VK_NULL_HANDLE;
    if (compact) {
        const VkQueryPoolCreateInfo qci{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                        .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                        .queryCount = static_cast<uint32_t>(count)};
        chk(vkCreateQueryPool(device, &qci, nullptr, &queries));
    }
    std::vector<VkAccelerationStructureKHR> builtHandles(count);
    for (size_t i = 0; i < count; ++i) {
        builtHandles[i] = built[i].get();
    }

    upload_->immediateSubmit([&](VkCommandBuffer cmd) {
        if (compact) {
            vkCmdResetQueryPool(cmd, queries, 0, static_cast<uint32_t>(count));
        }
        for (const BuildBatch& batch : batches) {
            vkCmdBuildAccelerationStructuresKHR(cmd, static_cast<uint32_t>(batch.count), &infos[batch.first],
                                                &rangePtrs[batch.first]);
            asBuildBarrier(cmd);
        }
        if (compact) {
            vkCmdWriteAccelerationStructuresPropertiesKHR(cmd, static_cast<uint32_t>(count), builtHandles.data(),
                                                          VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                                          queries, 0);
        }
    });

    if (!compact) {
        blas_ = std::move(built);
        stats_.blasBytes = stats_.blasBytesBuilt;
    } else {
        // Submit 2: compacting copies into exactly-sized structures.
        std::vector<uint64_t> compactSize(count);
        chk(vkGetQueryPoolResults(device, queries, 0, static_cast<uint32_t>(count), count * sizeof(uint64_t),
                                  compactSize.data(), sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        vkDestroyQueryPool(device, queries, nullptr);
        StoragePool finalPool{*ctx_, blasStorage_};
        blas_.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            blas_.push_back(createAs(*ctx_, finalPool.alloc(compactSize[i]), compactSize[i],
                                     VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR));
            stats_.blasBytes += alignUp(compactSize[i], kStorageAlignment);
        }
        upload_->immediateSubmit([&](VkCommandBuffer cmd) {
            for (size_t i = 0; i < count; ++i) {
                const VkCopyAccelerationStructureInfoKHR copy{
                    .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
                    .src = built[i].get(),
                    .dst = blas_[i].get(),
                    .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR};
                vkCmdCopyAccelerationStructureKHR(cmd, &copy);
            }
        });
        built
            .clear();  // the uncompacted structures and their temporary storage are no longer used (the device is idle)
        tempStorage.clear();
    }
    for (size_t i = 0; i < count; ++i) {
        blasAddress_[itemGroup[i]] = asAddress(*ctx_, blas_[i].get());
    }
    prepareDynamicBlas(src);
    stats_.blasSeconds = seconds(start);
    std::println(
        "rt: {} BLAS (LOD 0, {} triangles), {} build call(s) with {:.1f} MB scratch, {:.1f} MB built -> {:.1f} MB {}, "
        "{:.3f} s",
        count, stats_.blasTriangles, stats_.blasBatches, static_cast<double>(stats_.blasScratchBytes) / kMiB,
        static_cast<double>(stats_.blasBytesBuilt) / kMiB, static_cast<double>(stats_.blasBytes) / kMiB,
        compact ? "compacted" : "(no compaction)", stats_.blasSeconds);
}

void RtScene::growDynScratch(const uint64_t needed) {
    if (needed <= dynScratchBytes_) {
        return;
    }
    const uint64_t scratchAlign =
        std::max<uint64_t>(1, ctx_->asProps.minAccelerationStructureScratchOffsetAlignment);
    dynScratch_ = createBuffer(*ctx_, needed + scratchAlign, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemKind::Device);
    dynScratchBytes_ = needed;
}

void RtScene::ensureSkinVertCapacity(const uint32_t slot) {
    if (slot < skinVertCapacity_) {
        return;
    }
    uint32_t capacity = skinVertCapacity_ != 0 ? skinVertCapacity_ : 16;
    while (capacity <= slot) {
        capacity *= 2;
    }
    skinVertAddrCpu_.resize(capacity, 0);
    if (ctx_ == nullptr) {
        skinVertCapacity_ = capacity;
        return;
    }
    if (skinVertAddrs_.handle() != VK_NULL_HANDLE) {
        chk(vkDeviceWaitIdle(ctx_->device.get()));
    }
    skinVertAddrs_ = createBuffer(*ctx_, sizeof(uint64_t) * capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                  MemKind::HostSequential);
    skinVertCapacity_ = capacity;
    if (skinVertAddrs_.mapped != nullptr) {
        std::memcpy(skinVertAddrs_.mapped, skinVertAddrCpu_.data(), sizeof(uint64_t) * capacity);
        flushBuffer(*ctx_, skinVertAddrs_, 0, sizeof(uint64_t) * capacity);
    }
}

void RtScene::ensureDynamicBlas(const uint32_t slot, const GPUMesh& mesh, const bool opaque) {
    if (dynBlas_.find(slot) != dynBlas_.end() || mesh.vertex_count == 0 || mesh.primitive_count == 0 ||
        mesh.primitive_indices.address == 0) {
        return;
    }
    const VkDevice device = ctx_->device.get();
    DynBlas dyn;
    dyn.vertexCount = mesh.vertex_count;
    dyn.primitiveCount = mesh.primitive_count;
    dyn.indexAddress = mesh.primitive_indices.address;
    dyn.opaque = opaque;
    dyn.verts = createBuffer(*ctx_, sizeof(float3) * static_cast<uint64_t>(mesh.vertex_count) * 2,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                             MemKind::HostSequential);
    if (dyn.verts.mapped != nullptr) {
        std::memset(dyn.verts.mapped, 0, static_cast<size_t>(dyn.verts.size));
        flushBuffer(*ctx_, dyn.verts, 0, dyn.verts.size);
    }
    const VkAccelerationStructureGeometryKHR geometry{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
        .geometry = {.triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                                   .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                                   .vertexData = {.deviceAddress = mesh.positions.address},
                                   .vertexStride = sizeof(float3),
                                   .maxVertex = mesh.vertex_count - 1,
                                   .indexType = VK_INDEX_TYPE_UINT32,
                                   .indexData = {.deviceAddress = mesh.primitive_indices.address}}},
        .flags = opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0U};
    VkAccelerationStructureBuildGeometryInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                 VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1,
        .pGeometries = &geometry};
    VkAccelerationStructureBuildSizesInfoKHR sizes{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
                                            &dyn.primitiveCount, &sizes);
    const uint64_t scratchAlign =
        std::max<uint64_t>(1, ctx_->asProps.minAccelerationStructureScratchOffsetAlignment);
    dyn.scratchSize = alignUp(sizes.buildScratchSize, scratchAlign);
    growDynScratch(dyn.scratchSize);
    dyn.storage = createBuffer(*ctx_, alignUp(sizes.accelerationStructureSize, kStorageAlignment),
                               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, MemKind::Device);
    const VkAccelerationStructureCreateInfoKHR ci{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = dyn.storage.handle(),
        .offset = 0,
        .size = sizes.accelerationStructureSize,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR};
    dyn.blas = vkw::create<vkw::AccelerationStructure>(device, ci, vkCreateAccelerationStructureKHR);
    info.dstAccelerationStructure = dyn.blas.get();
    info.scratchData.deviceAddress = alignUp(dynScratch_.addr, scratchAlign);
    const VkAccelerationStructureBuildRangeInfoKHR range{.primitiveCount = dyn.primitiveCount};
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
    upload_->immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &pRange);
        asBuildBarrier(cmd);
    });
    dyn.address = asAddress(*ctx_, dyn.blas.get());
    ensureSkinVertCapacity(slot);
    skinVertAddrCpu_[slot] = dyn.verts.addr;
    if (skinVertAddrs_.mapped != nullptr && skinVertCapacity_ != 0) {
        std::memcpy(skinVertAddrs_.mapped, skinVertAddrCpu_.data(), sizeof(uint64_t) * skinVertCapacity_);
        flushBuffer(*ctx_, skinVertAddrs_, 0, sizeof(uint64_t) * skinVertCapacity_);
    }
    dynBlas_.emplace(slot, std::move(dyn));
}

void RtScene::prepareDynamicBlas(const InstanceSource& src) {
    if (ctx_ == nullptr) {
        return;
    }
    uint32_t maxSlot = 0;
    for (size_t e = 0; e < src.entityGroups.size(); ++e) {
        const uint32_t slot = e < src.entityIndex.size() ? src.entityIndex[e] : static_cast<uint32_t>(e);
        maxSlot = std::max(maxSlot, slot);
    }
    if (!src.entityGroups.empty()) {
        ensureSkinVertCapacity(maxSlot);
    }
    uint64_t totalScratch = 0;
    for (size_t e = 0; e < src.entityGroups.size(); ++e) {
        const uint32_t group = src.entityGroups[e];
        const size_t base = static_cast<size_t>(group) * MAX_LODS;
        if (base >= src.meshes.size()) {
            continue;
        }
        const GPUMesh& mesh = src.meshes[base];
        const bool skinned = e < src.entitySkins.size() && src.entitySkins[e] >= 0;
        const bool morph = mesh.morph_count != 0;
        if (!skinned && !morph) {
            continue;
        }
        const bool alphaMasked = mesh.material_index < src.materials.size() &&
                                 (src.materials[mesh.material_index].flags & MATERIAL_FLAG_ALPHA_DISCARD) != 0U;
        const bool transmissive = mesh.material_index < src.materials.size() &&
                                  src.materials[mesh.material_index].material_class == MATERIAL_CLASS_TRANSMISSIVE;
        const uint32_t slot = e < src.entityIndex.size() ? src.entityIndex[e] : static_cast<uint32_t>(e);
        if (dynBlasExcluded_.contains(slot)) {
            continue;
        }
        ensureDynamicBlas(slot, mesh, !alphaMasked && !transmissive);
    }
    for (const auto& [slot, dyn] : dynBlas_) {
        (void)slot;
        totalScratch += dyn.scratchSize;
    }
    growDynScratch(totalScratch);
}

auto RtScene::skinVertsAddressFor(const uint32_t slot) const -> VkDeviceAddress {
    const auto it = dynBlas_.find(slot);
    return it != dynBlas_.end() ? it->second.verts.addr : 0;
}

void RtScene::setDynBlasExcluded(const uint32_t slot, const bool excluded) {
    if (excluded) {
        dynBlasExcluded_.insert(slot);
    } else {
        dynBlasExcluded_.erase(slot);
    }
}

void RtScene::setSkinJobs(const std::span<const SkinJob> jobs) {
    skinJobsCpu_.assign(jobs.begin(), jobs.end());
    skinJobMaxVerts_ = 0;
    for (const SkinJob& job : skinJobsCpu_) {
        skinJobMaxVerts_ = std::max(skinJobMaxVerts_, job.vertex_count);
    }
    if (skinJobsCpu_.empty() || ctx_ == nullptr) {
        return;
    }
    const uint64_t bytes = sizeof(SkinJob) * skinJobsCpu_.size();
    if (skinJobsBuffer_.handle() == VK_NULL_HANDLE || skinJobsBuffer_.size < bytes) {
        chk(vkDeviceWaitIdle(ctx_->device.get()));
        skinJobsBuffer_ = createBuffer(*ctx_, bytes,
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                       MemKind::HostSequential);
    }
    if (skinJobsBuffer_.mapped != nullptr) {
        std::memcpy(skinJobsBuffer_.mapped, skinJobsCpu_.data(), static_cast<size_t>(bytes));
        flushBuffer(*ctx_, skinJobsBuffer_, 0, bytes);
    }
    for (auto& [slot, dyn] : dynBlas_) {
        for (const SkinJob& job : skinJobsCpu_) {
            if (job.entity_index == slot) {
                dyn.dirty = true;
                break;
            }
        }
    }
}

void RtScene::recordSkinCompute(rg::RenderGraph& graph) {
    if (skinJobsCpu_.empty() || skinJobsBuffer_.handle() == VK_NULL_HANDLE || !skinPipeline_) {
        return;
    }
    const uint32_t jobCount = static_cast<uint32_t>(skinJobsCpu_.size());
    const uint32_t groupsY = (skinJobMaxVerts_ + 63U) / 64U;
    const VkDeviceAddress jobsAddr = skinJobsBuffer_.addr;
    const Bindless* bindless = bindless_;
    const VkPipeline pipeline = skinPipeline_.get();
    graph.addPass("skin_compute",
                  [bindless, pipeline, jobsAddr, jobCount, groupsY](VkCommandBuffer cmd, const rg::PassContext& ctx) {
                      struct SkinPushHost {
                          uint64_t globals = 0;
                          uint64_t jobs = 0;
                      };
                      SkinPushHost push{.jobs = jobsAddr};
                      if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                          push.globals = rt->scene.globals;
                      }
                      const VkDescriptorSet set = bindless->set();
                      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bindless->pipelineLayout(), 0, 1,
                                              &set, 0, nullptr);
                      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                      vkCmdPushConstants(cmd, bindless->pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
                      vkCmdDispatch(cmd, jobCount, groupsY, 1);
                      const VkMemoryBarrier2 barrier{
                          .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                          .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
                          .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                          .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR};
                      const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                                 .memoryBarrierCount = 1,
                                                 .pMemoryBarriers = &barrier};
                      vkCmdPipelineBarrier2(cmd, &dep);
                  },
                  {.sideEffect = true});
}

auto RtScene::recordBlasRefit(rg::RenderGraph& graph) -> std::vector<rg::BufferHandle> {
    struct RefitItem {
        VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
        VkDeviceAddress verts = 0;
        VkDeviceAddress index = 0;
        uint32_t vertexCount = 0;
        uint32_t primitiveCount = 0;
        bool opaque = true;
        uint64_t scratchOffset = 0;
    };
    std::vector<RefitItem> items;
    uint64_t totalScratch = 0;
    for (auto& [slot, dyn] : dynBlas_) {
        (void)slot;
        totalScratch += dyn.scratchSize;
        if (!dyn.dirty) {
            continue;
        }
        items.push_back({.blas = dyn.blas.get(),
                         .verts = dyn.verts.addr,
                         .index = dyn.indexAddress,
                         .vertexCount = dyn.vertexCount,
                         .primitiveCount = dyn.primitiveCount,
                         .opaque = dyn.opaque,
                         .scratchOffset = 0});
        dyn.dirty = false;
    }
    std::vector<rg::BufferHandle> storageHandles;
    if (items.empty()) {
        return storageHandles;
    }
    growDynScratch(totalScratch);
    const uint64_t scratchAlign =
        std::max<uint64_t>(1, ctx_->asProps.minAccelerationStructureScratchOffsetAlignment);
    const VkDeviceAddress scratchBase = alignUp(dynScratch_.addr, scratchAlign);
    uint64_t offset = 0;
    std::unordered_map<VkAccelerationStructureKHR, uint64_t> scratchByBlas;
    for (auto& [slot, dyn] : dynBlas_) {
        (void)slot;
        scratchByBlas[dyn.blas.get()] = dyn.scratchSize;
    }
    for (RefitItem& item : items) {
        item.scratchOffset = offset;
        offset += scratchByBlas[item.blas];
    }
    graph.addPass("refit_skinned_blas",
                  [items = std::move(items), scratchBase](VkCommandBuffer cmd, const rg::PassContext&) {
                      std::vector<VkAccelerationStructureGeometryKHR> geometries;
                      std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
                      std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
                      std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePtrs;
                      geometries.reserve(items.size());
                      ranges.reserve(items.size());
                      infos.reserve(items.size());
                      rangePtrs.reserve(items.size());
                      for (const RefitItem& item : items) {
                          geometries.push_back(VkAccelerationStructureGeometryKHR{
                              .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                              .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                              .geometry = {.triangles =
                                               {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                                                .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                                                .vertexData = {.deviceAddress = item.verts},
                                                .vertexStride = sizeof(float3) * 2,
                                                .maxVertex = item.vertexCount - 1,
                                                .indexType = VK_INDEX_TYPE_UINT32,
                                                .indexData = {.deviceAddress = item.index}}},
                              .flags = item.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0U});
                          infos.push_back(VkAccelerationStructureBuildGeometryInfoKHR{
                              .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                              .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                              .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                                       VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
                              .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
                              .geometryCount = 1,
                              .pGeometries = &geometries.back(),
                              .srcAccelerationStructure = item.blas,
                              .dstAccelerationStructure = item.blas,
                              .scratchData = {.deviceAddress = scratchBase + item.scratchOffset}});
                          ranges.push_back({.primitiveCount = item.primitiveCount});
                      }
                      for (const VkAccelerationStructureBuildRangeInfoKHR& range : ranges) {
                          rangePtrs.push_back(&range);
                      }
                      vkCmdBuildAccelerationStructuresKHR(cmd, static_cast<uint32_t>(infos.size()), infos.data(),
                                                          rangePtrs.data());
                      const VkMemoryBarrier2 barrier{
                          .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                          .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                          .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                          .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                          .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                           VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR};
                      const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                                 .memoryBarrierCount = 1,
                                                 .pMemoryBarriers = &barrier};
                      vkCmdPipelineBarrier2(cmd, &dep);
                  },
                  {.sideEffect = true});
    return storageHandles;
}
