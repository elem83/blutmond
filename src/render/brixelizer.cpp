#include "render/brixelizer.hpp"

#include <algorithm>
#include <cstring>
#include <print>
#include <unordered_map>

#if defined(BLUTMOND_BACKEND_VULKAN) && defined(BLUTMOND_HAS_BRIXELIZER)
#include "gfx/backend/vulkan/command_encoder_vulkan.hpp"
#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/mapping.hpp"

#include <FidelityFX/host/backends/vk/ffx_vk.h>
#include <FidelityFX/host/ffx_brixelizer.h>
#include <FidelityFX/host/ffx_brixelizer_raw.h>
#include <FidelityFX/host/ffx_interface.h>

namespace {

auto toFfxState(const gfx::ImageState s) -> FfxResourceStates {
    switch (s) {
        case gfx::ImageState::General: return FFX_RESOURCE_STATE_UNORDERED_ACCESS;
        case gfx::ImageState::ShaderReadOnly: return FFX_RESOURCE_STATE_COMPUTE_READ;
        default: return FFX_RESOURCE_STATE_COMMON;
    }
}

auto makeFfxBuffer(VkBuffer buf, VkDeviceSize size, uint32_t stride, FfxResourceStates state,
                   FfxResourceUsage usage, const wchar_t* name) -> FfxResource {
    FfxResourceDescription d{};
    d.type = FFX_RESOURCE_TYPE_BUFFER;
    d.format = FFX_SURFACE_FORMAT_UNKNOWN;
    d.size = static_cast<uint32_t>(size);
    d.stride = stride;
    d.alignment = 0;
    d.usage = usage;
    return ffxGetResourceVK(reinterpret_cast<void*>(buf), d, name, state);
}

auto makeFfxTexture3D(VkImage img, uint32_t dim, FfxResourceStates state, const wchar_t* name) -> FfxResource {
    FfxResourceDescription d{};
    d.type = FFX_RESOURCE_TYPE_TEXTURE3D;
    d.format = FFX_SURFACE_FORMAT_R8_UNORM;
    d.width = dim;
    d.height = dim;
    d.depth = dim;
    d.mipCount = 1;
    d.usage = FFX_RESOURCE_USAGE_UAV;
    return ffxGetResourceVK(reinterpret_cast<void*>(img), d, name, state);
}

}

struct Brixelizer::Impl {
    std::vector<uint8_t> backendScratch;
    FfxInterface backend{};
    std::unique_ptr<FfxBrixelizerContext> context;
    std::unique_ptr<FfxBrixelizerBakedUpdateDescription> baked;
    std::vector<uint32_t> registeredBuffers;
    std::vector<FfxBrixelizerInstanceID> instances;
    VkDeviceContext vkDev{};
};

Brixelizer::Brixelizer(const Context& ctx, Bindless& bindless, const glm::vec3& center, uint32_t cascadeCount,
                       float baseVoxelSize)
    : impl_(std::make_unique<Impl>()),
      ctx_(&ctx),
      bindless_(&bindless),
      cascadeCount_(std::clamp(cascadeCount, 1U, BRIX_MAX_CASCADES)) {
    const auto& vk = gfx::vulkanImpl(ctx);
    impl_->vkDev.vkDevice = gfx::vkDevice(ctx);
    impl_->vkDev.vkPhysicalDevice = vk.phys;
    impl_->vkDev.vkDeviceProcAddr = vkGetDeviceProcAddr;

    const FfxDevice ffxDev = ffxGetDeviceVK(&impl_->vkDev);
    const size_t scratchSize = ffxGetScratchMemorySizeVK(vk.phys, 1);
    impl_->backendScratch.resize(scratchSize);
    if (ffxGetInterfaceVK(&impl_->backend, ffxDev, impl_->backendScratch.data(), scratchSize, 1) != FFX_OK) {
        std::println(stderr, "brixelizer: ffxGetInterfaceVK failed");
        return;
    }

    constexpr uint32_t kAtlasDim = static_cast<uint32_t>(BRIX_ATLAS_SIZE);
    sdfAtlas_ = createImage(ctx, {
        .format = gfx::Format::R8Unorm,
        .extent = {.width = kAtlasDim, .height = kAtlasDim, .depth = kAtlasDim},
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst,
        .viewType = gfx::ViewType::View3D,
    });
    sdfSampler_ = createSampler(ctx, {
        .magFilter = gfx::Filter::Linear,
        .minFilter = gfx::Filter::Linear,
        .mipmapMode = gfx::MipmapMode::Nearest,
        .addressU = gfx::AddressMode::ClampToEdge,
        .addressV = gfx::AddressMode::ClampToEdge,
        .addressW = gfx::AddressMode::ClampToEdge,
        .maxLod = 0.0F,
    });
    sdfAtlasSlot_ = bindless.addSampled(sdfAtlas_.view).value_or(0xFFFFFFFFU);
    sdfSamplerSlot_ = bindless.addSampler(sdfSampler_);

    brickAabbs_ = createBuffer(ctx, FFX_BRIXELIZER_BRICK_AABBS_SIZE,
                               gfx::BufferUsage::Storage | gfx::BufferUsage::TransferDst, MemKind::Device);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, brickAabbs_, brickAabbsSlot_);

    contextInfoBuf_ = createBuffer(ctx, sizeof(FfxBrixelizerContextInfo),
                                   gfx::BufferUsage::Storage | gfx::BufferUsage::TransferDst, MemKind::HostSequential);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, contextInfoBuf_, contextInfoSlot_);

    for (uint32_t i = 0; i < cascadeCount_; ++i) {
        aabbTrees_[i] = createBuffer(ctx, FFX_BRIXELIZER_CASCADE_AABB_TREE_SIZE,
                                     gfx::BufferUsage::Storage | gfx::BufferUsage::TransferDst, MemKind::Device);
        brickMaps_[i] = createBuffer(ctx, FFX_BRIXELIZER_CASCADE_BRICK_MAP_SIZE,
                                     gfx::BufferUsage::Storage | gfx::BufferUsage::TransferDst, MemKind::Device);
        registerHeapBuffer(bindless_, BufferHeapKind::Uint, aabbTrees_[i], cascadeSlots_[i].aabb_tree_slot);
        registerHeapBuffer(bindless_, BufferHeapKind::Uint, brickMaps_[i], cascadeSlots_[i].brick_map_slot);
    }

    FfxBrixelizerContextDescription desc{};
    desc.sdfCenter[0] = center.x;
    desc.sdfCenter[1] = center.y;
    desc.sdfCenter[2] = center.z;
    desc.numCascades = cascadeCount_;
    desc.flags = static_cast<FfxBrixelizerContextFlags>(0);
    for (uint32_t i = 0; i < cascadeCount_; ++i) {
        desc.cascadeDescs[i].flags = FFX_BRIXELIZER_CASCADE_STATIC;
        desc.cascadeDescs[i].voxelSize = baseVoxelSize * static_cast<float>(1U << i);
    }
    desc.backendInterface = impl_->backend;

    impl_->context = std::make_unique<FfxBrixelizerContext>();
    impl_->baked = std::make_unique<FfxBrixelizerBakedUpdateDescription>();
    if (ffxBrixelizerContextCreate(&desc, impl_->context.get()) != FFX_OK) {
        std::println(stderr, "brixelizer: ffxBrixelizerContextCreate failed");
        impl_->context.reset();
        return;
    }

    const ShaderModule traceMod = loadShader(ctx, "pgi_trace_brixelizer");
    tracePipeline_ = createComputePipeline(ctx, bindless, traceMod, "pgiTraceBrixelizer", false);

    available_ = true;
    std::println("brixelizer: initialized ({} cascades, base voxel {:.2f} m, atlas {}^3)",
                 cascadeCount_, baseVoxelSize, kAtlasDim);
}

Brixelizer::~Brixelizer() {
    if (impl_ && impl_->context) {
        if (!impl_->instances.empty()) {
            ffxBrixelizerDeleteInstances(impl_->context.get(), impl_->instances.data(),
                                         static_cast<uint32_t>(impl_->instances.size()));
            impl_->instances.clear();
        }
        if (!impl_->registeredBuffers.empty()) {
            ffxBrixelizerUnregisterBuffers(impl_->context.get(), impl_->registeredBuffers.data(),
                                           static_cast<uint32_t>(impl_->registeredBuffers.size()));
            impl_->registeredBuffers.clear();
        }
        ffxBrixelizerContextDestroy(impl_->context.get());
        impl_->context.reset();
    }
    (void)toFfxState;
}

auto Brixelizer::setStaticScene(const std::vector<BrixelizerMeshDesc>& meshes) -> bool {
    if (!available_ || meshes.empty()) {
        return false;
    }
    if (!impl_->instances.empty()) {
        ffxBrixelizerDeleteInstances(impl_->context.get(), impl_->instances.data(),
                                     static_cast<uint32_t>(impl_->instances.size()));
        impl_->instances.clear();
    }
    if (!impl_->registeredBuffers.empty()) {
        ffxBrixelizerUnregisterBuffers(impl_->context.get(), impl_->registeredBuffers.data(),
                                       static_cast<uint32_t>(impl_->registeredBuffers.size()));
        impl_->registeredBuffers.clear();
    }

    std::unordered_map<const Buffer*, uint32_t> bufMap;
    std::vector<FfxBrixelizerBufferDescription> bufDescs;
    std::vector<uint32_t> bufOutIndices;
    bufDescs.reserve(meshes.size() * 2);
    bufOutIndices.reserve(meshes.size() * 2);

    auto ensureBuf = [&](const Buffer* b) -> uint32_t {
        if (auto it = bufMap.find(b); it != bufMap.end()) {
            return it->second;
        }
        const uint32_t slot = static_cast<uint32_t>(bufOutIndices.size());
        bufOutIndices.push_back(0);
        bufDescs.push_back({
            .buffer = makeFfxBuffer(gfx::backend::vulkan::vkBuffer(*b), b->size, 4, FFX_RESOURCE_STATE_COMPUTE_READ,
                                    FFX_RESOURCE_USAGE_READ_ONLY, L"brix_geom"),
            .outIndex = nullptr,
        });
        bufMap[b] = slot;
        return slot;
    };

    for (const auto& m : meshes) {
        if (m.positions == nullptr || m.indices == nullptr || m.triangleCount == 0) {
            continue;
        }
        ensureBuf(m.positions);
        ensureBuf(m.indices);
    }
    for (size_t i = 0; i < bufDescs.size(); ++i) {
        bufDescs[i].outIndex = &bufOutIndices[i];
    }
    if (bufDescs.empty()) {
        return false;
    }
    if (ffxBrixelizerRegisterBuffers(impl_->context.get(), bufDescs.data(),
                                     static_cast<uint32_t>(bufDescs.size())) != FFX_OK) {
        std::println(stderr, "brixelizer: ffxBrixelizerRegisterBuffers failed");
        return false;
    }
    impl_->registeredBuffers.assign(bufOutIndices.begin(), bufOutIndices.end());

    std::vector<FfxBrixelizerInstanceDescription> instDescs;
    instDescs.reserve(meshes.size());
    impl_->instances.resize(meshes.size(), 0);
    size_t idx = 0;
    for (const auto& m : meshes) {
        if (m.positions == nullptr || m.indices == nullptr || m.triangleCount == 0) {
            continue;
        }
        FfxBrixelizerInstanceDescription d{};
        d.maxCascade = cascadeCount_ - 1U;
        d.aabb.min[0] = m.aabbMin.x;
        d.aabb.min[1] = m.aabbMin.y;
        d.aabb.min[2] = m.aabbMin.z;
        d.aabb.max[0] = m.aabbMax.x;
        d.aabb.max[1] = m.aabbMax.y;
        d.aabb.max[2] = m.aabbMax.z;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) {
                d.transform[r * 4 + c] = m.transform[c][r];
            }
        }
        d.indexFormat = m.index16 ? FFX_INDEX_TYPE_UINT16 : FFX_INDEX_TYPE_UINT32;
        d.indexBuffer = bufOutIndices[bufMap[m.indices]];
        d.indexBufferOffset = m.indexOffsetBytes;
        d.triangleCount = m.triangleCount;
        d.vertexBuffer = bufOutIndices[bufMap[m.positions]];
        d.vertexStride = m.vertexStrideBytes;
        d.vertexBufferOffset = m.vertexOffsetBytes;
        d.vertexCount = m.vertexCount;
        d.vertexFormat = FFX_SURFACE_FORMAT_R32G32B32_FLOAT;
        d.flags = FFX_BRIXELIZER_INSTANCE_FLAG_NONE;
        d.outInstanceID = &impl_->instances[idx];
        instDescs.push_back(d);
        ++idx;
    }
    impl_->instances.resize(idx);
    if (ffxBrixelizerCreateInstances(impl_->context.get(), instDescs.data(), static_cast<uint32_t>(idx)) != FFX_OK) {
        std::println(stderr, "brixelizer: ffxBrixelizerCreateInstances failed");
        impl_->instances.clear();
        return false;
    }
    updated_ = false;
    return true;
}

auto Brixelizer::update(gfx::CommandEncoder& cmd, uint32_t frameIndex, const glm::vec3& center) -> bool {
    if (!available_) {
        return false;
    }
    if (updated_ && updateCount_ >= (1U << cascadeCount_) && glm::length(center - lastCenter_) < 0.5F) {
        return true;
    }
    lastCenter_ = center;
    ++updateCount_;
    FfxBrixelizerUpdateDescription upd{};
    upd.resources.sdfAtlas = makeFfxTexture3D(gfx::backend::vulkan::vkImage(sdfAtlas_), static_cast<uint32_t>(BRIX_ATLAS_SIZE),
                                              FFX_RESOURCE_STATE_UNORDERED_ACCESS, L"brix_sdf_atlas");
    upd.resources.brickAABBs = makeFfxBuffer(gfx::backend::vulkan::vkBuffer(brickAabbs_), brickAabbs_.size,
                                             FFX_BRIXELIZER_BRICK_AABBS_STRIDE,
                                             FFX_RESOURCE_STATE_UNORDERED_ACCESS, FFX_RESOURCE_USAGE_UAV,
                                             L"brix_aabbs");
    for (uint32_t i = 0; i < cascadeCount_; ++i) {
        upd.resources.cascadeResources[i].aabbTree = makeFfxBuffer(
            gfx::backend::vulkan::vkBuffer(aabbTrees_[i]), aabbTrees_[i].size, FFX_BRIXELIZER_CASCADE_AABB_TREE_STRIDE,
            FFX_RESOURCE_STATE_UNORDERED_ACCESS, FFX_RESOURCE_USAGE_UAV, L"brix_aabb_tree");
        upd.resources.cascadeResources[i].brickMap = makeFfxBuffer(
            gfx::backend::vulkan::vkBuffer(brickMaps_[i]), brickMaps_[i].size, FFX_BRIXELIZER_CASCADE_BRICK_MAP_STRIDE,
            FFX_RESOURCE_STATE_UNORDERED_ACCESS, FFX_RESOURCE_USAGE_UAV, L"brix_brick_map");
    }
    upd.frameIndex = frameIndex;
    upd.sdfCenter[0] = center.x;
    upd.sdfCenter[1] = center.y;
    upd.sdfCenter[2] = center.z;
    upd.maxReferences = 16U * 1024U * 1024U;
    upd.triangleSwapSize = 32U * 1024U * 1024U;
    upd.maxBricksPerBake = 65536U;

    size_t scratchNeeded = 0;
    upd.outScratchBufferSize = &scratchNeeded;
    if (ffxBrixelizerBakeUpdate(impl_->context.get(), &upd, impl_->baked.get()) != FFX_OK) {
        std::println(stderr, "brixelizer: ffxBrixelizerBakeUpdate failed");
        return false;
    }
    if (scratchNeeded > 0 && scratchBuf_.size < scratchNeeded) {
        scratchBuf_ = createBuffer(*ctx_, scratchNeeded,
                                   gfx::BufferUsage::Storage | gfx::BufferUsage::TransferDst, MemKind::Device);
    }
    FfxResource scratchRes = scratchNeeded > 0
                                 ? makeFfxBuffer(gfx::backend::vulkan::vkBuffer(scratchBuf_), scratchBuf_.size, 4,
                                                 FFX_RESOURCE_STATE_UNORDERED_ACCESS, FFX_RESOURCE_USAGE_UAV,
                                                 L"brix_scratch")
                                 : FfxResource{};
    VkCommandBuffer vkCmd = static_cast<const gfx::backend::vulkan::VulkanCommandEncoder&>(cmd).cmd();
    const gfx::SubresourceRange atlasRange{.aspect = gfx::Aspect::Color, .mipLevelCount = 1, .layerCount = 1};
    const gfx::ImageBarrier toGeneral{
        .image = &sdfAtlas_,
        .range = atlasRange,
        .srcStage = gfx::Stage::ComputeShader,
        .srcAccess = gfx::Access::ShaderSampledRead,
        .dstStage = gfx::Stage::ComputeShader,
        .dstAccess = gfx::Access::ShaderStorageRead | gfx::Access::ShaderStorageWrite,
        .oldState = updated_ ? gfx::ImageState::ShaderReadOnly : gfx::ImageState::Undefined,
        .newState = gfx::ImageState::General,
    };
    cmd.pipelineBarriers({}, std::array{toGeneral}, {});
    if (ffxBrixelizerUpdate(impl_->context.get(), impl_->baked.get(), scratchRes,
                            reinterpret_cast<FfxCommandList>(vkCmd)) != FFX_OK) {
        std::println(stderr, "brixelizer: ffxBrixelizerUpdate failed");
        return false;
    }
    const gfx::ImageBarrier toRead{
        .image = &sdfAtlas_,
        .range = atlasRange,
        .srcStage = gfx::Stage::ComputeShader,
        .srcAccess = gfx::Access::ShaderStorageWrite,
        .dstStage = gfx::Stage::ComputeShader,
        .dstAccess = gfx::Access::ShaderSampledRead,
        .oldState = gfx::ImageState::General,
        .newState = gfx::ImageState::ShaderReadOnly,
    };
    cmd.pipelineBarriers({}, std::array{toRead}, {});

    FfxBrixelizerContextInfo info{};
    if (ffxBrixelizerGetContextInfo(impl_->context.get(), &info) == FFX_OK && contextInfoBuf_.mapped != nullptr) {
        std::memcpy(contextInfoBuf_.mapped, &info, sizeof(info));
        flushBuffer(*ctx_, contextInfoBuf_, 0, sizeof(info));
    }
    updated_ = true;
    return true;
}

auto Brixelizer::tracePush(DeviceRef<GlobalData> globals) const -> BrixPgiTracePush {
    BrixPgiTracePush push{};
    push.globals = globals;
    push.context_info_slot = contextInfoSlot_;
    push.brick_aabbs_slot = brickAabbsSlot_;
    push.sdf_atlas_slot = sdfAtlasSlot_;
    push.sdf_sampler_slot = sdfSamplerSlot_;
    push.cascade_count = cascadeCount_;
    for (uint32_t i = 0; i < cascadeCount_; ++i) {
        push.cascades[i] = cascadeSlots_[i];
    }
    return push;
}

#else

struct Brixelizer::Impl {};

Brixelizer::Brixelizer(const Context& ctx, Bindless& bindless, const glm::vec3&, uint32_t cascadeCount, float)
    : ctx_(&ctx), bindless_(&bindless), cascadeCount_(cascadeCount) {}

Brixelizer::~Brixelizer() = default;

auto Brixelizer::setStaticScene(const std::vector<BrixelizerMeshDesc>&) -> bool {
    return false;
}

auto Brixelizer::update(gfx::CommandEncoder&, uint32_t, const glm::vec3&) -> bool {
    return false;
}

auto Brixelizer::tracePush(DeviceRef<GlobalData> globals) const -> BrixPgiTracePush {
    BrixPgiTracePush push{};
    push.globals = globals;
    return push;
}

#endif
