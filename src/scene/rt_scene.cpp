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

constexpr gfx::Access kAsRead = gfx::Access::AccelerationStructureRead;
constexpr gfx::Access kAsWrite = gfx::Access::AccelerationStructureWrite;

// Bump allocator over acceleration-structure storage buffers.
class StoragePool {
   public:
    struct Slot {
        Buffer buffer;
        uint64_t offset = 0;
    };
    StoragePool(const Context& ctx, std::vector<Buffer>& chunks) : ctx_(&ctx), chunks_(&chunks) {}

    auto alloc(uint64_t size) -> Slot {
        size = alignUp(size, kStorageAlignment);
        if (chunks_->empty() || used_ + size > chunks_->back().size) {
            chunks_->push_back(createBuffer(*ctx_, std::max(kPoolChunkBytes, size),
                                            gfx::BufferUsage::AccelerationStructureStorage, MemKind::Device));
            used_ = 0;
        }
        const Slot slot{.buffer = chunks_->back(), .offset = used_};
        used_ += size;
        return slot;
    }

   private:
    const Context* ctx_;
    std::vector<Buffer>* chunks_;
    uint64_t used_ = 0;
};

void asBuildBarrier(gfx::CommandEncoder& cmd) {
    cmd.pipelineBarriers(
        {}, {},
        std::array{gfx::MemoryBarrier{.srcStage = gfx::Stage::AccelerationStructureBuild,
                            .srcAccess = kAsWrite,
                            .dstStage = gfx::Stage::AccelerationStructureBuild,
                            .dstAccess = kAsRead | kAsWrite}});
}

auto seconds(Clock::time_point since) -> double {
    return std::chrono::duration<double>(Clock::now() - since).count();
}

constexpr double kMiB = 1024.0 * 1024.0;

}  // namespace

RtScene::RtScene(const Context& ctx, Bindless& bindless, UploadContext& upload)
    : ctx_(&ctx), bindless_(&bindless), upload_(&upload) {
    const ShaderModule module = loadShader(ctx, "skin_vertices");
    skinPipeline_ = createComputePipeline(ctx, bindless, module, "skinMain", false);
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

void RtScene::setForceAlphaMasked(const bool enabled) {
    if (forceAlphaMasked_ == enabled) {
        return;
    }
    forceAlphaMasked_ = enabled;
    if (ctx_ == nullptr) {
        return;
    }
    gfx::waitIdle(*ctx_);
    if (collection_ != nullptr) {
        buildBlas(*collection_);
        buildTlas();
    } else if (scene_ != nullptr) {
        buildBlas(*scene_);
        buildTlas();
    }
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
    const size_t groupCount = src.lodCounts.size();
    blasAddress_.assign(groupCount, 0);
    blas_.clear();
    blasStorage_.clear();
    for (auto& entry : dynBlas_) {
        registerHeapBuffer(bindless_, BufferHeapKind::Float3, Buffer{}, entry.second.vertsSlot);
    }
    dynBlas_.clear();
    skinVertAddrs_ = {};
    skinVertAddrCpu_.clear();
    skinVertCapacity_ = 0;
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, skinVertAddrs_, skinVertSlotsSlot_);
    stats_ = {};
    upload_->flush();  // pending copies (mesh blobs) must have run before the builds read them

    std::vector<gfx::AccelerationStructureGeometry> geometries;
    std::vector<uint32_t> primitiveCounts;
    std::vector<uint32_t> itemGroup;
    geometries.reserve(groupCount);
    for (size_t g = 0; g < groupCount; ++g) {
        const GPUMesh& mesh = src.meshes[g * MAX_LODS];
        const gfx::DeviceAddress posAddr =
            arena_ != nullptr ? arena_->addressFor<float3>(mesh.positions, BufferHeapKind::Float3) : 0;
        const gfx::DeviceAddress idxAddr =
            arena_ != nullptr ? arena_->addressFor<uint32_t>(mesh.primitive_indices, BufferHeapKind::Uint) : 0;
        if (mesh.primitive_count == 0 || mesh.vertex_count == 0 || posAddr == 0 || idxAddr == 0) {
            continue;
        }
        const bool alphaMasked = forceAlphaMasked_ ||
                                 (mesh.material_index < src.materials.size() &&
                                  (src.materials[mesh.material_index].flags & MATERIAL_FLAG_ALPHA_DISCARD) != 0U);
        const bool transmissive = mesh.material_index < src.materials.size() &&
                                  src.materials[mesh.material_index].material_class == MATERIAL_CLASS_TRANSMISSIVE;
        geometries.push_back(gfx::AccelerationStructureGeometry{
            .kind = gfx::AccelerationStructureGeometry::Kind::Triangles,
            .vertexAddress = posAddr,
            .vertexFormat = gfx::Format::R32G32B32Sfloat,
            .vertexStride = sizeof(float3),
            .vertexCount = mesh.vertex_count,
            .indexAddress = idxAddr,
            .indexType = gfx::IndexType::Uint32,
            .opaque = !(alphaMasked || transmissive),
            .noDuplicateAnyHit = alphaMasked || transmissive});
        primitiveCounts.push_back(mesh.primitive_count);
        itemGroup.push_back(static_cast<uint32_t>(g));
        stats_.blasTriangles += mesh.primitive_count;
    }
    const size_t count = geometries.size();
    stats_.blasCount = static_cast<uint32_t>(count);
    if (count == 0) {
        return;
    }

    const uint64_t scratchAlign = gfx::accelerationStructureScratchAlignment(*ctx_);
    std::vector<uint64_t> asSize(count);
    std::vector<uint64_t> scratchSize(count);
    for (size_t i = 0; i < count; ++i) {
        const gfx::AccelerationStructureBuildSizes sizes = gfx::accelerationStructureBuildSizes(
            *ctx_, {.type = gfx::AccelerationStructureType::BottomLevel,
                    .geometry = geometries[i],
                    .primitiveCount = primitiveCounts[i]});
        asSize[i] = sizes.accelerationStructureSize;
        scratchSize[i] = alignUp(sizes.buildScratchSize, scratchAlign);
        stats_.blasBytesBuilt += alignUp(asSize[i], kStorageAlignment);
    }
    const std::vector<BuildBatch> batches = planBuildBatches(scratchSize, kScratchBudget);
    stats_.blasBatches = static_cast<uint32_t>(batches.size());
    stats_.blasScratchBytes = maxBatchScratch(batches);

    std::vector<Buffer> tempStorage;
    StoragePool buildPool{*ctx_, compact ? tempStorage : blasStorage_};
    std::vector<gfx::AccelerationStructure> built;
    built.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const StoragePool::Slot slot = buildPool.alloc(asSize[i]);
        built.push_back(gfx::createAccelerationStructure(*ctx_, slot.buffer, slot.offset, asSize[i],
                                                         gfx::AccelerationStructureType::BottomLevel));
    }

    const Buffer scratch = createBuffer(*ctx_, stats_.blasScratchBytes + scratchAlign,
                                        gfx::BufferUsage::Storage, MemKind::Device);
    const gfx::DeviceAddress scratchBase = alignUp(scratch.addr, scratchAlign);

    gfx::TimestampPool queries;
    if (compact) {
        queries = gfx::createAccelerationStructureSizePool(*ctx_, static_cast<uint32_t>(count));
    }

    upload_->immediateSubmit([&](gfx::CommandEncoder& cmd) {
        if (compact) {
            cmd.resetTimestamps(queries, 0, static_cast<uint32_t>(count));
        }
        for (const BuildBatch& batch : batches) {
            std::vector<gfx::AccelerationStructureBuildDesc> builds;
            builds.reserve(batch.count);
            uint64_t offset = 0;
            for (size_t i = batch.first; i < batch.first + batch.count; ++i) {
                builds.push_back(gfx::AccelerationStructureBuildDesc{
                    .dst = built[i],
                    .scratch = scratchBase + offset,
                    .preferFastTrace = true,
                    .allowCompaction = compact,
                    .geometry = geometries[i],
                    .primitiveCount = primitiveCounts[i]});
                offset += scratchSize[i];
            }
            cmd.buildAccelerationStructures(builds);
            asBuildBarrier(cmd);
        }
        if (compact) {
            cmd.writeAccelerationStructureCompactedSizes(built, queries, 0);
        }
    });

    if (!compact) {
        blas_ = std::move(built);
        stats_.blasBytes = stats_.blasBytesBuilt;
    } else {
        // Submit 2: compacting copies into exactly-sized structures.
        std::vector<uint64_t> compactSize(count);
        chk(gfx::readAccelerationStructureSizes(queries, compactSize) ? VK_SUCCESS : VK_ERROR_UNKNOWN);
        gfx::destroyTimestampPool(queries);
        StoragePool finalPool{*ctx_, blasStorage_};
        blas_.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const StoragePool::Slot slot = finalPool.alloc(compactSize[i]);
            blas_.push_back(gfx::createAccelerationStructure(*ctx_, slot.buffer, slot.offset, compactSize[i],
                                                             gfx::AccelerationStructureType::BottomLevel));
            stats_.blasBytes += alignUp(compactSize[i], kStorageAlignment);
        }
        upload_->immediateSubmit([&](gfx::CommandEncoder& cmd) {
            for (size_t i = 0; i < count; ++i) {
                cmd.copyAccelerationStructure(built[i], blas_[i]);
            }
        });
        built
            .clear();  // the uncompacted structures and their temporary storage are no longer used (the device is idle)
        tempStorage.clear();
    }
    for (size_t i = 0; i < count; ++i) {
        blasAddress_[itemGroup[i]] = blas_[i].addr;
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
        gfx::accelerationStructureScratchAlignment(*ctx_);
    dynScratch_ = createBuffer(*ctx_, needed + scratchAlign, gfx::BufferUsage::Storage, MemKind::Device);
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
    skinVertAddrCpu_.resize(capacity, 0xFFFFFFFFU);
    if (ctx_ == nullptr) {
        skinVertCapacity_ = capacity;
        return;
    }
    if (skinVertAddrs_) {
        gfx::waitIdle(*ctx_);
    }
    skinVertAddrs_ = createBuffer(*ctx_, sizeof(uint32_t) * capacity, gfx::BufferUsage::Storage,
                                  MemKind::HostSequential);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, skinVertAddrs_, skinVertSlotsSlot_);
    skinVertCapacity_ = capacity;
    if (skinVertAddrs_.mapped != nullptr) {
        std::memcpy(skinVertAddrs_.mapped, skinVertAddrCpu_.data(), sizeof(uint32_t) * capacity);
        flushBuffer(*ctx_, skinVertAddrs_, 0, sizeof(uint32_t) * capacity);
    }
}

void RtScene::ensureDynamicBlas(const uint32_t slot, const GPUMesh& mesh, const bool opaque) {
    const gfx::DeviceAddress posAddr =
        arena_ != nullptr ? arena_->addressFor<float3>(mesh.positions, BufferHeapKind::Float3) : 0;
    const gfx::DeviceAddress idxAddr =
        arena_ != nullptr ? arena_->addressFor<uint32_t>(mesh.primitive_indices, BufferHeapKind::Uint) : 0;
    if (dynBlas_.find(slot) != dynBlas_.end() || mesh.vertex_count == 0 || mesh.primitive_count == 0 ||
        idxAddr == 0) {
        return;
    }
    DynBlas dyn;
    dyn.vertexCount = mesh.vertex_count;
    dyn.primitiveCount = mesh.primitive_count;
    dyn.indexAddress = idxAddr;
    dyn.opaque = opaque;
    dyn.verts = createBuffer(*ctx_, sizeof(float3) * static_cast<uint64_t>(mesh.vertex_count) * 2,
                             gfx::BufferUsage::Storage |
                                 gfx::BufferUsage::AccelerationStructureBuildInput,
                             MemKind::HostSequential);
    if (dyn.verts.mapped != nullptr) {
        std::memset(dyn.verts.mapped, 0, static_cast<size_t>(dyn.verts.size));
        flushBuffer(*ctx_, dyn.verts, 0, dyn.verts.size);
    }
    registerHeapBuffer(bindless_, BufferHeapKind::Float3, dyn.verts, dyn.vertsSlot);
    const gfx::AccelerationStructureGeometry geometry{
        .kind = gfx::AccelerationStructureGeometry::Kind::Triangles,
        .vertexAddress = posAddr,
        .vertexFormat = gfx::Format::R32G32B32Sfloat,
        .vertexStride = sizeof(float3),
        .vertexCount = mesh.vertex_count,
        .indexAddress = idxAddr,
        .indexType = gfx::IndexType::Uint32,
        .opaque = opaque};
    const gfx::AccelerationStructureBuildSizes sizes = gfx::accelerationStructureBuildSizes(
        *ctx_, {.type = gfx::AccelerationStructureType::BottomLevel,
                .geometry = geometry,
                .primitiveCount = dyn.primitiveCount});
    const gfx::AccelerationStructureBuildSizes updateSizes = gfx::accelerationStructureBuildSizes(
        *ctx_, {.type = gfx::AccelerationStructureType::BottomLevel,
                .update = true,
                .geometry = geometry,
                .primitiveCount = dyn.primitiveCount});
    const uint64_t scratchAlign = gfx::accelerationStructureScratchAlignment(*ctx_);
    dyn.scratchSize = alignUp(std::max({sizes.buildScratchSize, updateSizes.buildScratchSize, updateSizes.updateScratchSize}), scratchAlign);
    growDynScratch(dyn.scratchSize);
    dyn.storage = createBuffer(*ctx_, alignUp(sizes.accelerationStructureSize, kStorageAlignment),
                               gfx::BufferUsage::AccelerationStructureStorage, MemKind::Device);
    dyn.blas = gfx::createAccelerationStructure(*ctx_, dyn.storage, 0, sizes.accelerationStructureSize,
                                                gfx::AccelerationStructureType::BottomLevel);
    upload_->immediateSubmit([&](gfx::CommandEncoder& cmd) {
        cmd.buildAccelerationStructures(std::array{gfx::AccelerationStructureBuildDesc{
            .dst = dyn.blas,
            .scratch = alignUp(dynScratch_.addr, scratchAlign),
            .update = false,
            .allowUpdate = true,
            .preferFastTrace = true,
            .geometry = geometry,
            .primitiveCount = dyn.primitiveCount}});
        asBuildBarrier(cmd);
    });
    dyn.address = dyn.blas.addr;
    ensureSkinVertCapacity(slot);
    skinVertAddrCpu_[slot] = dyn.vertsSlot;
    if (skinVertAddrs_.mapped != nullptr && skinVertCapacity_ != 0) {
        std::memcpy(skinVertAddrs_.mapped, skinVertAddrCpu_.data(), sizeof(uint32_t) * skinVertCapacity_);
        flushBuffer(*ctx_, skinVertAddrs_, 0, sizeof(uint32_t) * skinVertCapacity_);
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
        const uint32_t slot = e < src.entityIndex.size() ? src.entityIndex[e] : static_cast<uint32_t>(e);
        const bool displaced = displaceSlots_.contains(slot);
        if (!skinned && !morph && !displaced) {
            continue;
        }
        const bool alphaMasked = forceAlphaMasked_ ||
                                 (mesh.material_index < src.materials.size() &&
                                  (src.materials[mesh.material_index].flags & MATERIAL_FLAG_ALPHA_DISCARD) != 0U);
        const bool transmissive = mesh.material_index < src.materials.size() &&
                                  src.materials[mesh.material_index].material_class == MATERIAL_CLASS_TRANSMISSIVE;
        ensureDynamicBlas(slot, mesh, !alphaMasked && !transmissive);
    }
    for (const auto& [slot, dyn] : dynBlas_) {
        (void)slot;
        totalScratch += dyn.scratchSize;
    }
    growDynScratch(totalScratch);
}

auto RtScene::skinVertsRefFor(const uint32_t slot) const -> DeviceRef<float3> {
    const auto it = dynBlas_.find(slot);
    return it != dynBlas_.end() ? DeviceRef<float3>{.slot = it->second.vertsSlot, .elem = 0} : DeviceRef<float3>{};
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
    if (!skinJobsBuffer_ || skinJobsBuffer_.size < bytes) {
        gfx::waitIdle(*ctx_);
        skinJobsBuffer_ = createBuffer(*ctx_, bytes,
                                       gfx::BufferUsage::Storage,
                                       MemKind::HostSequential);
        registerHeapBuffer(bindless_, BufferHeapKind::SkinJob, skinJobsBuffer_, skinJobsSlot_);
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

void RtScene::setDisplaceSlots(const std::span<const uint32_t> slots) {
    displaceSlots_.clear();
    displaceSlots_.insert(slots.begin(), slots.end());
}

void RtScene::setDisplacePipeline(const gfx::Pipeline& pipeline, const uint32_t artistSlot,
                                  const uint32_t artistOffset, const uint32_t samplerSlot) {
    displacePipeline_ = pipeline;
    displaceArtistSlot_ = artistSlot;
    displaceArtistOffset_ = artistOffset;
    displaceSamplerSlot_ = samplerSlot;
}

void RtScene::setDisplaceJobs(const std::span<const SkinJob> jobs) {
    displaceJobsCpu_.assign(jobs.begin(), jobs.end());
    displaceJobMaxVerts_ = 0;
    for (const SkinJob& job : displaceJobsCpu_) {
        displaceJobMaxVerts_ = std::max(displaceJobMaxVerts_, job.vertex_count);
    }
    if (displaceJobsCpu_.empty() || ctx_ == nullptr) {
        return;
    }
    const uint64_t bytes = sizeof(SkinJob) * displaceJobsCpu_.size();
    if (!displaceJobsBuffer_ || displaceJobsBuffer_.size < bytes) {
        gfx::waitIdle(*ctx_);
        displaceJobsBuffer_ = createBuffer(*ctx_, bytes, gfx::BufferUsage::Storage, MemKind::HostSequential);
        registerHeapBuffer(bindless_, BufferHeapKind::SkinJob, displaceJobsBuffer_, displaceJobsSlot_);
    }
    if (displaceJobsBuffer_.mapped != nullptr) {
        std::memcpy(displaceJobsBuffer_.mapped, displaceJobsCpu_.data(), static_cast<size_t>(bytes));
        flushBuffer(*ctx_, displaceJobsBuffer_, 0, bytes);
    }
    for (auto& [slot, dyn] : dynBlas_) {
        for (const SkinJob& job : displaceJobsCpu_) {
            if (job.entity_index == slot) {
                dyn.dirty = true;
                break;
            }
        }
    }
}

void RtScene::recordDisplaceCompute(rg::RenderGraph& graph) {
    if (displaceJobsCpu_.empty() || !displaceJobsBuffer_ || !displacePipeline_) {
        return;
    }
    const uint32_t jobCount = static_cast<uint32_t>(displaceJobsCpu_.size());
    const uint32_t groupsY = (displaceJobMaxVerts_ + 63U) / 64U;
    const uint32_t jobsSlot = displaceJobsSlot_;
    const uint32_t artistSlot = displaceArtistSlot_;
    const uint32_t artistOffset = displaceArtistOffset_;
    const uint32_t samplerSlot = displaceSamplerSlot_;
    const Bindless* bindless = bindless_;
    const Pipeline pipeline = displacePipeline_;
    graph.addPass("displace_compute",
                  [bindless, pipeline, jobsSlot, artistSlot, artistOffset, samplerSlot, jobCount, groupsY](
                      gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                      struct DisplacePushHost {
                          DeviceRef<GlobalData> globals{};
                          DeviceRef<SkinJob> jobs{};
                          uint32_t artistParamsSlot = 0;
                          uint32_t artistParamsOffset = 0;
                          uint32_t artistSamplerSlot = 0;
                          uint32_t pad = 0;
                      };
                      DisplacePushHost push{.jobs = {.slot = jobsSlot, .elem = 0},
                                            .artistParamsSlot = artistSlot,
                                            .artistParamsOffset = artistOffset,
                                            .artistSamplerSlot = samplerSlot};
                      if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                          push.globals = rt->scene.globals;
                      }
                      cmd.bindBindless(gfx::BindPoint::Compute);
                      cmd.bindPipeline(pipeline);
                      cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
                      cmd.dispatch(jobCount, groupsY, 1);
                      cmd.pipelineBarriers({}, {},
                                           std::array{gfx::MemoryBarrier{
                                               .srcStage = gfx::Stage::ComputeShader,
                                               .srcAccess = gfx::Access::ShaderWrite,
                                               .dstStage = gfx::Stage::AccelerationStructureBuild,
                                               .dstAccess = gfx::Access::AccelerationStructureRead}});
                  },
                  {.sideEffect = true});
}

void RtScene::recordSkinCompute(rg::RenderGraph& graph) {
    if (skinJobsCpu_.empty() || !skinJobsBuffer_ || !skinPipeline_) {
        return;
    }
    const uint32_t jobCount = static_cast<uint32_t>(skinJobsCpu_.size());
    const uint32_t groupsY = (skinJobMaxVerts_ + 63U) / 64U;
    const uint32_t jobsSlot = skinJobsSlot_;
    const Bindless* bindless = bindless_;
    const Pipeline& pipeline = skinPipeline_;
    graph.addPass("skin_compute",
                  [bindless, pipeline, jobsSlot, jobCount, groupsY](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                      struct SkinPushHost {
                          DeviceRef<GlobalData> globals{};
                          DeviceRef<SkinJob> jobs{};
                      };
                      SkinPushHost push{.jobs = {.slot = jobsSlot, .elem = 0}};
                      if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                          push.globals = rt->scene.globals;
                      }
                      cmd.bindBindless(gfx::BindPoint::Compute);
                      cmd.bindPipeline(pipeline);
                      cmd.pushConstants({reinterpret_cast<const std::byte*>(&push), sizeof(push)});
                      cmd.dispatch(jobCount, groupsY, 1);
cmd.pipelineBarriers({}, {},
                                 std::array{gfx::MemoryBarrier{.srcStage = gfx::Stage::ComputeShader,
                                                     .srcAccess = gfx::Access::ShaderWrite,
                                                     .dstStage = gfx::Stage::AccelerationStructureBuild,
                                                     .dstAccess = gfx::Access::AccelerationStructureRead}});
                  },
                  {.sideEffect = true});
}

auto RtScene::recordBlasRefit(rg::RenderGraph& graph) -> std::vector<rg::BufferHandle> {
    struct RefitItem {
        gfx::AccelerationStructure blas;
        gfx::DeviceAddress verts = 0;
        gfx::DeviceAddress index = 0;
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
        items.push_back({.blas = dyn.blas,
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
        gfx::accelerationStructureScratchAlignment(*ctx_);
    const gfx::DeviceAddress scratchBase = alignUp(dynScratch_.addr, scratchAlign);
    uint64_t offset = 0;
    std::unordered_map<gfx::DeviceAddress, uint64_t> scratchByBlas;
    for (auto& [slot, dyn] : dynBlas_) {
        (void)slot;
        scratchByBlas[dyn.blas.addr] = dyn.scratchSize;
    }
    for (RefitItem& item : items) {
        item.scratchOffset = offset;
        offset += scratchByBlas[item.blas.addr];
    }
    graph.addPass("refit_skinned_blas",
                  [items = std::move(items), scratchBase](gfx::CommandEncoder& cmd, const rg::PassContext&) {
                      std::vector<gfx::AccelerationStructureBuildDesc> builds;
                      builds.reserve(items.size());
                      for (const RefitItem& item : items) {
                          builds.push_back(gfx::AccelerationStructureBuildDesc{
                              .dst = item.blas,
                              .src = item.blas,
                              .scratch = scratchBase + item.scratchOffset,
                              .update = true,
                              .preferFastTrace = true,
                              .geometry = gfx::AccelerationStructureGeometry{
                                  .kind = gfx::AccelerationStructureGeometry::Kind::Triangles,
                                  .vertexAddress = item.verts,
                                  .vertexFormat = gfx::Format::R32G32B32Sfloat,
                                  .vertexStride = sizeof(float3) * 2,
                                  .vertexCount = item.vertexCount,
                                  .indexAddress = item.index,
                                  .indexType = gfx::IndexType::Uint32,
                                  .opaque = item.opaque},
                              .primitiveCount = item.primitiveCount});
                      }
                      cmd.buildAccelerationStructures(builds);
cmd.pipelineBarriers({}, {},
                                 std::array{gfx::MemoryBarrier{.srcStage = gfx::Stage::AccelerationStructureBuild,
                                                     .srcAccess = gfx::Access::AccelerationStructureWrite,
                                                     .dstStage = gfx::Stage::AccelerationStructureBuild,
                                                     .dstAccess = gfx::Access::AccelerationStructureRead | gfx::Access::AccelerationStructureWrite}});
                  },
                  {.sideEffect = true});
    return storageHandles;
}
