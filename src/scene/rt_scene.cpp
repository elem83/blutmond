#include "scene/rt_scene.hpp"

#include <chrono>

#include "scene/scene_collection.hpp"

#include <algorithm>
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
    : ctx_(&ctx), bindless_(&bindless), upload_(&upload) {}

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
    stats_.blasSeconds = seconds(start);
    std::println(
        "rt: {} BLAS (LOD 0, {} triangles), {} build call(s) with {:.1f} MB scratch, {:.1f} MB built -> {:.1f} MB {}, "
        "{:.3f} s",
        count, stats_.blasTriangles, stats_.blasBatches, static_cast<double>(stats_.blasScratchBytes) / kMiB,
        static_cast<double>(stats_.blasBytesBuilt) / kMiB, static_cast<double>(stats_.blasBytes) / kMiB,
        compact ? "compacted" : "(no compaction)", stats_.blasSeconds);
}
