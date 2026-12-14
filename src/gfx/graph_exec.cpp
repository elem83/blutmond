#include "gfx/graph_exec.hpp"

#include <cassert>

#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/mapping.hpp"
#include "gfx/resources.hpp"
#include "vkwrapper.hpp"

#include <volk.h>

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rg {
namespace {

auto alignUp(uint64_t value, uint64_t alignment) -> uint64_t {
    return (value + alignment - 1) / alignment * alignment;
}

struct AliasBlock {
    VmaAllocator allocator = nullptr;
    VmaAllocation allocation = nullptr;
    VkDeviceSize size = 0;

    AliasBlock() = default;
    AliasBlock(VmaAllocator allocator_, VmaAllocation allocation_, VkDeviceSize size_)
        : allocator(allocator_), allocation(allocation_), size(size_) {}
    AliasBlock(const AliasBlock&) = delete;
    auto operator=(const AliasBlock&) -> AliasBlock& = delete;
    AliasBlock(AliasBlock&& other) noexcept
        : allocator(std::exchange(other.allocator, nullptr)),
          allocation(std::exchange(other.allocation, nullptr)),
          size(std::exchange(other.size, 0)) {}
    auto operator=(AliasBlock&& other) noexcept -> AliasBlock& {
        if (this != &other) {
            reset();
            allocator = std::exchange(other.allocator, nullptr);
            allocation = std::exchange(other.allocation, nullptr);
            size = std::exchange(other.size, 0);
        }
        return *this;
    }
    ~AliasBlock() {
        reset();
    }

    void reset() {
        if (allocation != nullptr) {
            vmaFreeMemory(allocator, allocation);
            allocation = nullptr;
        }
        allocator = nullptr;
        size = 0;
    }
};

struct CachedResource {
    std::shared_ptr<AliasBlock> block;
    ResourceKind kind = ResourceKind::Texture;
    TextureDesc textureDesc;
    BufferDesc bufferDesc;
    AccelerationStructureDesc accelerationStructureDesc;
    Image image;
    Buffer buffer;
    Buffer asStorage;
    gfx::AccelerationStructure accelerationStructure;
    uint32_t sampledSlot = kInvalidHandle;
    uint32_t storageSlot = kInvalidHandle;
    std::vector<gfx::ImageView> mipViews;
    std::vector<uint32_t> mipStorageSlots;
    uint64_t bytes = 0;

    CachedResource() = default;
    CachedResource(CachedResource&&) noexcept = default;
    CachedResource(const CachedResource&) = delete;
    auto operator=(const CachedResource&) -> CachedResource& = delete;
    auto operator=(CachedResource&& other) noexcept -> CachedResource& {
        if (this != &other) {
            image = std::move(other.image);
            buffer = std::move(other.buffer);
            asStorage = std::move(other.asStorage);
            accelerationStructure = std::move(other.accelerationStructure);
            block = std::move(other.block);
            kind = other.kind;
            textureDesc = std::move(other.textureDesc);
            bufferDesc = other.bufferDesc;
            accelerationStructureDesc = other.accelerationStructureDesc;
            sampledSlot = other.sampledSlot;
            storageSlot = other.storageSlot;
            mipViews = std::move(other.mipViews);
            mipStorageSlots = std::move(other.mipStorageSlots);
            bytes = other.bytes;
        }
        return *this;
    }
};

struct RetiredResource {
    uint64_t frame = 0;
    std::vector<CachedResource> entries;
};

struct GroupMember {
    std::string key;
    ResourceKind kind = ResourceKind::Texture;
    TextureDesc textureDesc;
    BufferDesc bufferDesc;
    uint32_t firstPass = 0;
    uint32_t lastPass = 0;

    auto operator==(const GroupMember&) const -> bool = default;
};

struct AliasGroupCache {
    gfx::Extent2D reference{};
    std::vector<GroupMember> members;
    std::shared_ptr<AliasBlock> block;
    std::unordered_map<std::string, CachedResource> entries;
    uint64_t bytes = 0;
};

struct AliasGroupInfo {
    std::vector<const CompiledResource*> resources;
    std::vector<GroupMember> members;
};

auto createMipView(const Context& ctx, const gfx::Image& image, const ImageDesc& desc, uint32_t mip)
    -> gfx::ImageView {
    gfx::Aspect viewAspect = aspectOf(desc.format);
    if ((viewAspect & gfx::Aspect::Depth) != gfx::Aspect::None) {
        viewAspect = gfx::Aspect::Depth;
    }
    const VkImageViewCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = gfx::backend::vulkan::vkImage(image),
        .viewType = gfx::backend::vulkan::toVkViewType(desc.viewType),
        .format = gfx::backend::vulkan::toVkFormat(desc.format),
        .subresourceRange = {.aspectMask = gfx::backend::vulkan::toVkAspect(viewAspect),
                             .baseMipLevel = mip,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = desc.layers},
    };
    return gfx::backend::vulkan::makeImageViewHandle(
        vkw::create<vkw::ImageView>(gfx::vulkanImpl(ctx).device.get(), ci, vkCreateImageView));
}

auto registerMipSlots(CachedResource& cached, const Context& ctx, Bindless& bindless) -> void {
    const ImageDesc& desc = cached.image.desc;
    if ((desc.usage & gfx::ImageUsage::Storage) == gfx::ImageUsage::None || desc.mips <= 1) {
        return;
    }
    cached.mipStorageSlots.resize(desc.mips);
    for (uint32_t mip = 0; mip < desc.mips; ++mip) {
        cached.mipViews.push_back(createMipView(ctx, cached.image, desc, mip));
        cached.mipStorageSlots[mip] = bindless.addStorage(cached.mipViews.back()).value_or(kInvalidHandle);
    }
}

struct FrameSlot {
    std::unordered_map<std::string, CachedResource> entries;
    std::unordered_map<uint32_t, AliasGroupCache> aliasGroups;
};

auto resourceKey(const CompiledResource& resource, uint32_t partition = 0) -> std::string {
    const std::string kind = std::to_string(static_cast<uint32_t>(resource.kind));
    const std::string prefix = partition == 0 ? std::string{} : std::to_string(partition) + ":";
    if (!resource.name.empty()) {
        return prefix + resource.name + "/" + kind;
    }
    return prefix + "#" + std::to_string(resource.id) + "/" + kind;
}

auto textureBytes(const Image& image) -> uint64_t {
    const ImageDesc& desc = image.desc;
    uint64_t width = std::max<uint64_t>(desc.extent.width, 1);
    uint64_t height = std::max<uint64_t>(desc.extent.height, 1);
    const uint64_t bytesPerPixel = formatPixelBytes(desc.format);
    uint64_t total = 0;
    for (uint32_t mip = 0; mip < desc.mips; ++mip) {
        total += width * height * bytesPerPixel;
        width = std::max<uint64_t>(width / 2, 1);
        height = std::max<uint64_t>(height / 2, 1);
    }
    total *= std::max<uint64_t>(desc.layers, 1);
    total *= static_cast<uint64_t>(desc.samples);
    return total;
}

auto resolvedExtent(const TextureDesc& desc, gfx::Extent2D reference) -> gfx::Extent2D {
    return desc.size.resolve(reference);
}

auto imageDescFor(const TextureDesc& desc, gfx::Extent2D reference) -> ImageDesc {
    const gfx::Extent2D extent = resolvedExtent(desc, reference);
    ImageDesc out{
        .format = desc.format,
        .extent = {.width = std::max(extent.width, 1u), .height = std::max(extent.height, 1u), .depth = 1},
        .mips = desc.mipLevels == 0 ? 1 : desc.mipLevels,
        .layers = desc.arrayLayers == 0 ? 1 : desc.arrayLayers,
        .samples = desc.samples,
        .usage = desc.usage,
        .viewType = gfx::ViewType::View2D,
    };
    if (out.mips > 1) {
        out.usage |= gfx::ImageUsage::TransferSrc | gfx::ImageUsage::TransferDst;
    }
    return out;
}

auto imageCreateInfo(const ImageDesc& desc) -> VkImageCreateInfo {
    const bool is3d = desc.viewType == gfx::ViewType::View3D;
    return {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = VK_IMAGE_CREATE_ALIAS_BIT,
        .imageType = is3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
        .format = gfx::backend::vulkan::toVkFormat(desc.format),
        .extent = {.width = desc.extent.width, .height = desc.extent.height, .depth = desc.extent.depth},
        .mipLevels = desc.mips,
        .arrayLayers = desc.layers,
        .samples = gfx::backend::vulkan::toVkSampleCount(desc.samples),
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = gfx::backend::vulkan::toVkImageUsage(desc.usage),
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
}

auto bufferCreateInfo(const BufferDesc& desc) -> VkBufferCreateInfo {
    return {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = std::max<gfx::DeviceSize>(desc.size, 1),
        .usage = gfx::backend::vulkan::toVkBufferUsage(desc.usage) | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    };
}

auto groupMembers(const std::vector<const CompiledResource*>& resources) -> std::vector<GroupMember> {
    std::vector<GroupMember> members;
    members.reserve(resources.size());
    for (const CompiledResource* resource : resources) {
        members.push_back({.key = resourceKey(*resource),
                           .kind = resource->kind,
                           .textureDesc = resource->texture,
                           .bufferDesc = resource->buffer,
                           .firstPass = resource->lifetime.firstPass,
                           .lastPass = resource->lifetime.lastPass});
    }
    std::ranges::sort(members, [](const GroupMember& a, const GroupMember& b) { return a.key < b.key; });
    return members;
}

auto groupMatches(const AliasGroupCache& group, const std::vector<GroupMember>& members, gfx::Extent2D reference) -> bool {
    if (group.reference.width != reference.width || group.reference.height != reference.height) {
        return false;
    }
    if (group.members != members) {
        return false;
    }
    return group.entries.size() == members.size();
}

auto matches(const CachedResource& cached, const CompiledResource& resource, gfx::Extent2D reference) -> bool {
    if (cached.kind != resource.kind) {
        return false;
    }
    switch (resource.kind) {
        case ResourceKind::Texture: {
            if (!(cached.textureDesc == resource.texture)) {
                return false;
            }
            const gfx::Extent2D extent = resolvedExtent(resource.texture, reference);
            return cached.image.desc.extent.width == extent.width && cached.image.desc.extent.height == extent.height;
        }
        case ResourceKind::Buffer:
            return cached.bufferDesc == resource.buffer;
        case ResourceKind::AccelerationStructure:
            return cached.accelerationStructureDesc == resource.accelerationStructure;
    }
    return false;
}

auto makeExecuted(const CompiledResource& resource, const CachedResource& cached) -> ExecutedResource {
    ExecutedResource out;
    out.id = resource.id;
    out.version = resource.version;
    out.kind = resource.kind;
    out.imported = false;
    switch (resource.kind) {
        case ResourceKind::Texture:
            out.image = &cached.image;
            out.view = cached.image.view;
            out.aspect = aspectOf(cached.image.desc.format);
            out.extent = {.width = cached.image.desc.extent.width, .height = cached.image.desc.extent.height};
            out.sampledSlot = cached.sampledSlot;
            out.storageSlot = cached.storageSlot;
            out.mipStorageSlots = cached.mipStorageSlots;
            break;
        case ResourceKind::Buffer:
            out.buffer = &cached.buffer;
            out.address = cached.buffer.addr;
            break;
        case ResourceKind::AccelerationStructure:
            out.accelerationStructure = cached.accelerationStructure;
            out.buffer = &cached.asStorage;
            out.address = cached.asStorage.addr;
            break;
    }
    return out;
}

auto makeImported(const CompiledResource& resource, const ImportBinding* binding, gfx::Extent2D reference)
    -> ExecutedResource {
    ExecutedResource out;
    out.id = resource.id;
    out.version = resource.version;
    out.kind = resource.kind;
    out.imported = true;
    switch (resource.kind) {
        case ResourceKind::Texture:
            out.image = binding != nullptr ? binding->image : resource.image;
            out.view = binding != nullptr ? binding->view : resource.view;
            out.aspect = aspectOf(resource.texture.format);
            out.extent = binding != nullptr && binding->extent.width != 0 && binding->extent.height != 0
                             ? binding->extent
                             : resolvedExtent(resource.texture, reference);
            out.sampledSlot = binding != nullptr ? binding->sampledSlot : resource.sampledSlot;
            out.storageSlot = binding != nullptr ? binding->storageSlot : resource.storageSlot;
            break;
        case ResourceKind::Buffer:
            out.buffer = binding != nullptr ? binding->buffer : resource.bufferObject;
            out.address = binding != nullptr ? binding->address : 0;
            if (out.address == 0 && out.buffer != nullptr) {
                out.address = out.buffer->addr;
            }
            break;
        case ResourceKind::AccelerationStructure:
            out.accelerationStructure =
                binding != nullptr ? binding->accelerationStructure : resource.accelerationStructureObject;
            out.buffer = binding != nullptr ? binding->buffer : resource.bufferObject;
            break;
    }
    return out;
}

auto bakedImportBindings(const CompiledGraph& graph) -> ImportBindings {
    ImportBindings bindings;
    for (const CompiledResource& resource : graph.resources()) {
        if (!resource.imported || !resource.used) {
            continue;
        }
        ImportBinding binding;
        binding.kind = resource.kind;
        binding.image = resource.image;
        binding.view = resource.view;
        binding.sampledSlot = resource.sampledSlot;
        binding.storageSlot = resource.storageSlot;
        binding.buffer = resource.bufferObject;
        binding.accelerationStructure = resource.accelerationStructureObject;
        binding.extent = resource.kind == ResourceKind::Texture
                             ? resolvedExtent(resource.texture, graph.referenceExtent())
                             : gfx::Extent2D{};
        binding.initialState = resource.initialState;
        bindings.emplace(resource.id, std::move(binding));
    }
    return bindings;
}

void emitBarriers(gfx::CommandEncoder& encoder, const PassBarriers& barriers,
                  const std::unordered_map<uint32_t, ExecutedResource>& resources) {
    std::vector<gfx::BufferBarrier> buffers;
    std::vector<gfx::ImageBarrier> images;
    buffers.reserve(barriers.buffers.size());
    images.reserve(barriers.images.size());

    for (const BufferBarrierDesc& barrier : barriers.buffers) {
        const auto it = resources.find(barrier.res);
        if (it == resources.end() || it->second.buffer == nullptr) {
            continue;
        }
        buffers.push_back(gfx::BufferBarrier{.buffer = it->second.buffer,
                                             .offset = 0,
                                             .size = gfx::kWholeSize,
                                             .srcStage = barrier.srcStage,
                                             .srcAccess = barrier.srcAccess,
                                             .dstStage = barrier.dstStage,
                                             .dstAccess = barrier.dstAccess});
    }

    for (const ImageBarrierDesc& barrier : barriers.images) {
        const auto it = resources.find(barrier.res);
        if (it == resources.end() || it->second.image == nullptr) {
            continue;
        }
        gfx::SubresourceRange range = barrier.range;
        range.aspect = it->second.aspect;
        images.push_back(gfx::ImageBarrier{.image = it->second.image,
                                           .range = range,
                                           .srcStage = barrier.srcStage,
                                           .srcAccess = barrier.srcAccess,
                                           .dstStage = barrier.dstStage,
                                           .dstAccess = barrier.dstAccess,
                                           .oldState = barrier.oldLayout,
                                           .newState = barrier.newLayout});
    }

    if (barriers.memory.empty() && buffers.empty() && images.empty()) {
        return;
    }
    encoder.pipelineBarriers(buffers, images, barriers.memory);
}

}  // namespace

struct GraphExecutor::Impl {
    const Context* ctx = nullptr;
    Bindless* bindless = nullptr;
    std::array<FrameSlot, gfx::kFramesInFlight> slots;
    std::vector<RetiredResource> retired;
    uint64_t transientBytes = 0;
    bool aliasing = false;
    uint32_t aliasBlockCount = 0;
    uint64_t aliasByteCount = 0;

    void removeSlots(CachedResource& cached) {
        for (const uint32_t slot : cached.mipStorageSlots) {
            if (slot != kInvalidHandle) {
                bindless->removeStorage(slot);
            }
        }
        cached.mipStorageSlots.clear();
        cached.mipViews.clear();
        if (cached.sampledSlot != kInvalidHandle) {
            bindless->remove(cached.sampledSlot);
            cached.sampledSlot = kInvalidHandle;
        }
        if (cached.storageSlot != kInvalidHandle) {
            bindless->removeStorage(cached.storageSlot);
            cached.storageSlot = kInvalidHandle;
        }
    }

    void collectRetired(uint64_t frame) {
        std::erase_if(retired, [&](const RetiredResource& resource) { return resource.frame + 8 <= frame; });
    }

    void retire(CachedResource& cached, uint64_t frame) {
        removeSlots(cached);
        const uint64_t bytes = cached.bytes;
        RetiredResource resource;
        resource.frame = frame + Bindless::kRetireDelay + 8;
        resource.entries.push_back(std::move(cached));
        retired.push_back(std::move(resource));
        transientBytes -= std::min(transientBytes, bytes);
        cached = CachedResource{};
    }

    void retireGroup(AliasGroupCache& group, uint64_t frame) {
        RetiredResource resource;
        resource.frame = frame + Bindless::kRetireDelay + 8;
        resource.entries.reserve(group.entries.size());
        for (auto& [key, cached] : group.entries) {
            (void)key;
            removeSlots(cached);
            resource.entries.push_back(std::move(cached));
        }
        retired.push_back(std::move(resource));
        transientBytes -= std::min(transientBytes, group.bytes);
        aliasBlockCount -= std::min(aliasBlockCount, 1u);
        aliasByteCount -= std::min(aliasByteCount, group.bytes);
        group = AliasGroupCache{};
    }

    auto createTransient(const CompiledResource& resource, gfx::Extent2D reference) -> CachedResource {
        CachedResource cached;
        cached.kind = resource.kind;
        switch (resource.kind) {
            case ResourceKind::Texture: {
                cached.textureDesc = resource.texture;
                const gfx::Extent2D extent = resolvedExtent(resource.texture, reference);
                const ImageDesc desc{
                    .format = resource.texture.format,
                    .extent = {.width = extent.width, .height = extent.height, .depth = 1},
                    .mips = resource.texture.mipLevels,
                    .layers = resource.texture.arrayLayers,
                    .samples = resource.texture.samples,
                    .usage = resource.texture.usage,
                    .viewType = gfx::ViewType::View2D,
                };
                cached.image = createImage(*ctx, desc);
                if ((resource.texture.usage & gfx::ImageUsage::Sampled) != gfx::ImageUsage::None) {
                    cached.sampledSlot = bindless->addSampled(cached.image.view).value_or(kInvalidHandle);
                }
                if ((resource.texture.usage & gfx::ImageUsage::Storage) != gfx::ImageUsage::None && desc.mips <= 1) {
                    cached.storageSlot = bindless->addStorage(cached.image.view).value_or(kInvalidHandle);
                }
                registerMipSlots(cached, *ctx, *bindless);
                cached.bytes = textureBytes(cached.image);
                break;
            }
            case ResourceKind::Buffer: {
                cached.bufferDesc = resource.buffer;
                assert(resource.buffer.size > 0 && "transient buffer has no size");
                cached.buffer = createBuffer(*ctx, std::max<gfx::DeviceSize>(resource.buffer.size, 1),
                                             resource.buffer.usage, MemKind::Device);
                cached.bytes = resource.buffer.size;
                break;
            }
            case ResourceKind::AccelerationStructure: {
                cached.accelerationStructureDesc = resource.accelerationStructure;
                assert(resource.accelerationStructure.size > 0 && "transient acceleration structure has no size");
                const gfx::DeviceSize size = std::max<gfx::DeviceSize>(resource.accelerationStructure.size, 1);
                cached.asStorage = createBuffer(*ctx, size, gfx::BufferUsage::AccelerationStructureStorage,
                                                MemKind::Device);
                cached.accelerationStructure = createAccelerationStructure(
                    *ctx, cached.asStorage, 0, size, resource.accelerationStructure.type);
                cached.bytes = size;
                break;
            }
        }
        return cached;
    }

    auto dedicatedTransient(const CompiledResource& resource, uint32_t partition, uint32_t frameSlot,
                            uint64_t frameIndex, gfx::Extent2D reference) -> ExecutedResource {
        FrameSlot& slot = slots[frameSlot % gfx::kFramesInFlight];
        const std::string key = resourceKey(resource, partition);
        auto it = slot.entries.find(key);
        if (it != slot.entries.end()) {
            if (matches(it->second, resource, reference)) {
                return makeExecuted(resource, it->second);
            }
            retire(it->second, frameIndex);
            slot.entries.erase(it);
        }
        CachedResource cached = createTransient(resource, reference);
        transientBytes += cached.bytes;
        ExecutedResource executed = makeExecuted(resource, cached);
        slot.entries.emplace(std::move(key), std::move(cached));
        return executed;
    }

    auto createAliasGroup(const AliasGroupInfo& info, gfx::Extent2D reference) -> AliasGroupCache {
        struct Pending {
            const CompiledResource* resource = nullptr;
            std::string key;
            VkImage image = VK_NULL_HANDLE;
            VkBuffer buffer = VK_NULL_HANDLE;
            VkMemoryRequirements requirements{};
            uint64_t offset = 0;
            ImageDesc imageDesc;
            BufferDesc bufferDesc;
        };

        std::vector<Pending> pending;
        pending.reserve(info.resources.size());
        for (const CompiledResource* resource : info.resources) {
            Pending item;
            item.resource = resource;
            item.key = resourceKey(*resource);
            switch (resource->kind) {
                case ResourceKind::Texture: {
                    item.imageDesc = imageDescFor(resource->texture, reference);
                    const VkImageCreateInfo create = imageCreateInfo(item.imageDesc);
                    vkw::chk(vkCreateImage(gfx::vulkanImpl(*ctx).device.get(), &create, nullptr, &item.image));
                    vkGetImageMemoryRequirements(gfx::vulkanImpl(*ctx).device.get(), item.image, &item.requirements);
                    break;
                }
                case ResourceKind::Buffer: {
                    item.bufferDesc = resource->buffer;
                    const VkBufferCreateInfo create = bufferCreateInfo(resource->buffer);
                    vkw::chk(vkCreateBuffer(gfx::vulkanImpl(*ctx).device.get(), &create, nullptr, &item.buffer));
                    vkGetBufferMemoryRequirements(gfx::vulkanImpl(*ctx).device.get(), item.buffer, &item.requirements);
                    break;
                }
                case ResourceKind::AccelerationStructure:
                    assert(false && "acceleration structures are dedicated");
                    break;
            }
            pending.push_back(std::move(item));
        }

        std::ranges::sort(pending, [](const Pending& a, const Pending& b) {
            if (a.resource->lifetime.firstPass != b.resource->lifetime.firstPass) {
                return a.resource->lifetime.firstPass < b.resource->lifetime.firstPass;
            }
            return a.resource->id < b.resource->id;
        });

        struct Placement {
            uint64_t offset = 0;
            uint64_t size = 0;
            uint32_t lastPass = 0;
        };
        std::vector<Placement> placements;
        uint64_t nextOffset = 0;
        uint64_t blockAlignment = 1;
        uint32_t memoryTypeBits = UINT32_MAX;
        for (Pending& item : pending) {
            const uint64_t size = item.requirements.size;
            const uint64_t alignment = item.requirements.alignment;
            std::optional<size_t> reuse;
            for (size_t i = 0; i < placements.size(); ++i) {
                const Placement& placement = placements[i];
                if (placement.lastPass < item.resource->lifetime.firstPass && placement.size >= size &&
                    placement.offset % alignment == 0) {
                    reuse = i;
                    break;
                }
            }
            if (reuse.has_value()) {
                Placement& placement = placements[*reuse];
                item.offset = placement.offset;
                placement.size = size;
                placement.lastPass = item.resource->lifetime.lastPass;
            } else {
                item.offset = alignUp(nextOffset, alignment);
                nextOffset = item.offset + size;
                placements.push_back(
                    {.offset = item.offset, .size = size, .lastPass = item.resource->lifetime.lastPass});
            }
            blockAlignment = std::max(blockAlignment, alignment);
            memoryTypeBits &= item.requirements.memoryTypeBits;
        }

        assert(memoryTypeBits != 0 && "alias group has no common memory type");
        const VkMemoryRequirements blockRequirements{
            .size = std::max<uint64_t>(nextOffset, 1),
            .alignment = blockAlignment,
            .memoryTypeBits = memoryTypeBits,
        };
        const VmaAllocationCreateInfo allocationInfo{
            .preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        };
        VmaAllocation allocation = nullptr;
        vkw::chk(vmaAllocateMemory(gfx::vulkanImpl(*ctx).vma.get(), &blockRequirements, &allocationInfo, &allocation, nullptr));
        auto block = std::make_shared<AliasBlock>(gfx::vulkanImpl(*ctx).vma.get(), allocation, blockRequirements.size);

        AliasGroupCache group;
        group.reference = reference;
        group.members = info.members;
        group.block = block;
        group.bytes = blockRequirements.size;

        for (Pending& item : pending) {
            CachedResource cached;
            cached.block = block;
            cached.kind = item.resource->kind;
            switch (item.resource->kind) {
                case ResourceKind::Texture: {
                    vkw::chk(vmaBindImageMemory2(gfx::vulkanImpl(*ctx).vma.get(), block->allocation, item.offset, item.image, nullptr));
                    cached.textureDesc = item.resource->texture;
                    cached.image = gfx::backend::vulkan::makeImageHandle(vkw::VmaImage{
                        item.image, block->allocation, gfx::vulkanImpl(*ctx).vma.get(), gfx::vulkanImpl(*ctx).device.get(), false});
                    cached.image.desc = item.imageDesc;
                    cached.image.view = createImageView(*ctx, cached.image, item.imageDesc);
                    if ((item.imageDesc.usage & gfx::ImageUsage::Sampled) != gfx::ImageUsage::None) {
                        cached.sampledSlot = bindless->addSampled(cached.image.view).value_or(kInvalidHandle);
                    }
                    if ((item.imageDesc.usage & gfx::ImageUsage::Storage) != gfx::ImageUsage::None && item.imageDesc.mips <= 1) {
                        cached.storageSlot = bindless->addStorage(cached.image.view).value_or(kInvalidHandle);
                    }
                    registerMipSlots(cached, *ctx, *bindless);
                    break;
                }
                case ResourceKind::Buffer: {
                    vkw::chk(
                        vmaBindBufferMemory2(gfx::vulkanImpl(*ctx).vma.get(), block->allocation, item.offset, item.buffer, nullptr));
                    cached.bufferDesc = item.bufferDesc;
                    cached.buffer = gfx::backend::vulkan::makeBufferHandle(vkw::VmaBuffer{
                        item.buffer, block->allocation, gfx::vulkanImpl(*ctx).vma.get(), gfx::vulkanImpl(*ctx).device.get(), false});
                    cached.buffer.size = std::max<gfx::DeviceSize>(item.bufferDesc.size, 1);
                    const VkBufferDeviceAddressInfo addressInfo{
                        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                        .buffer = item.buffer,
                    };
                    cached.buffer.addr = vkGetBufferDeviceAddress(gfx::vulkanImpl(*ctx).device.get(), &addressInfo);
                    break;
                }
                case ResourceKind::AccelerationStructure:
                    break;
            }
            group.entries.emplace(std::move(item.key), std::move(cached));
        }

        transientBytes += group.bytes;
        ++aliasBlockCount;
        aliasByteCount += group.bytes;
        return group;
    }

    auto aliasedTransient(const CompiledResource& resource, const AliasGroupInfo& info, uint32_t groupId,
                          uint32_t frameSlot, uint64_t frameIndex, gfx::Extent2D reference) -> ExecutedResource {
        FrameSlot& slot = slots[frameSlot % gfx::kFramesInFlight];
        const std::string key = resourceKey(resource);

        auto groupIt = slot.aliasGroups.find(groupId);
        if (groupIt != slot.aliasGroups.end()) {
            if (groupMatches(groupIt->second, info.members, reference)) {
                const auto entry = groupIt->second.entries.find(key);
                if (entry != groupIt->second.entries.end()) {
                    return makeExecuted(resource, entry->second);
                }
            }
            retireGroup(groupIt->second, frameIndex);
            slot.aliasGroups.erase(groupIt);
        }

        AliasGroupCache group = createAliasGroup(info, reference);
        const auto entry = group.entries.find(key);
        assert(entry != group.entries.end());
        ExecutedResource executed = makeExecuted(resource, entry->second);
        slot.aliasGroups.emplace(groupId, std::move(group));
        return executed;
    }
};

GraphExecutor::GraphExecutor(const Context& ctx, Bindless& bindless) : impl_(std::make_unique<Impl>()) {
    impl_->ctx = &ctx;
    impl_->bindless = &bindless;
}

void GraphExecutor::releaseCached() {
    if (!impl_) {
        return;
    }
    for (FrameSlot& slot : impl_->slots) {
        for (auto& [key, cached] : slot.entries) {
            (void)key;
            impl_->removeSlots(cached);
        }
        slot.entries.clear();
        for (auto& [groupId, group] : slot.aliasGroups) {
            (void)groupId;
            for (auto& [key, cached] : group.entries) {
                (void)key;
                impl_->removeSlots(cached);
            }
        }
        slot.aliasGroups.clear();
    }
    impl_->retired.clear();
}

GraphExecutor::~GraphExecutor() {
    releaseCached();
}

GraphExecutor::GraphExecutor(GraphExecutor&&) noexcept = default;
auto GraphExecutor::operator=(GraphExecutor&& other) noexcept -> GraphExecutor& {
    if (this != &other) {
        releaseCached();
        impl_ = std::move(other.impl_);
    }
    return *this;
}

void GraphExecutor::execute(const CompiledGraph& graph, gfx::CommandEncoder& cmd, uint32_t frameSlot,
                            uint64_t frameIndex) {
    (void)execute(graph, cmd, frameSlot, frameIndex, bakedImportBindings(graph), nullptr);
}

auto GraphExecutor::execute(const CompiledGraph& graph, gfx::CommandEncoder& cmd, uint32_t frameSlot,
                            uint64_t frameIndex,
                            const ImportBindings& imports, const void* runtime, const void* tooling, uint32_t partition)
    -> ExecuteResult {
    Impl& impl = *impl_;
    impl.collectRetired(frameIndex);
    ExecuteResult result;
    const std::vector<PassBarriers> barriers = solveFrameBarriers(graph, imports, result.finalStates);

    const gfx::Extent2D reference = graph.referenceExtent();
    std::unordered_map<uint32_t, AliasGroupInfo> aliasGroups;
    if (impl.aliasing) {
        for (const CompiledResource& resource : graph.resources()) {
            if (!resource.used || resource.imported || !resource.hasAlias || resource.alias.dedicated) {
                continue;
            }
            aliasGroups[resource.alias.group].resources.push_back(&resource);
        }
        for (auto& [groupId, info] : aliasGroups) {
            (void)groupId;
            info.members = groupMembers(info.resources);
        }
    }

    std::unordered_map<uint32_t, ExecutedResource> resources;
    std::unordered_set<std::string> liveTransients;
    liveTransients.reserve(graph.resources().size());
    resources.reserve(graph.resources().size());
    for (const CompiledResource& resource : graph.resources()) {
        if (!resource.used) {
            continue;
        }
        ExecutedResource executed;
        if (resource.imported) {
            const auto binding = imports.find(resource.id);
            assert(binding != imports.end() && "a used imported resource has no per-frame binding");
            executed = makeImported(resource, binding != imports.end() ? &binding->second : nullptr, reference);
        } else if (impl.aliasing && resource.hasAlias && !resource.alias.dedicated) {
            const auto groupIt = aliasGroups.find(resource.alias.group);
            assert(groupIt != aliasGroups.end());
            executed = impl.aliasedTransient(resource, groupIt->second, resource.alias.group, frameSlot, frameIndex,
                                             reference);
        } else {
            executed = impl.dedicatedTransient(resource, partition, frameSlot, frameIndex, reference);
            liveTransients.insert(resourceKey(resource, partition));
        }
        resources.emplace(resource.id, executed);
    }

    if (!impl.aliasing) {
        FrameSlot& slot = impl.slots[frameSlot % gfx::kFramesInFlight];
        for (auto it = slot.entries.begin(); it != slot.entries.end();) {
            if (liveTransients.contains(it->first)) {
                ++it;
                continue;
            }
            impl.retire(it->second, frameIndex);
            it = slot.entries.erase(it);
        }
    }

    if (impl.aliasing) {
        FrameSlot& slot = impl.slots[frameSlot % gfx::kFramesInFlight];
        std::vector<uint32_t> stale;
        for (const auto& [groupId, group] : slot.aliasGroups) {
            (void)group;
            if (!aliasGroups.contains(groupId)) {
                stale.push_back(groupId);
            }
        }
        for (uint32_t groupId : stale) {
            const auto it = slot.aliasGroups.find(groupId);
            if (it != slot.aliasGroups.end()) {
                impl.retireGroup(it->second, frameIndex);
                slot.aliasGroups.erase(it);
            }
        }
    }

    const PassContext context(cmd, frameIndex, frameSlot, &resources, runtime, tooling);
    for (size_t i = 0; i < graph.passes().size(); ++i) {
        emitBarriers(cmd, barriers[i], resources);
        const CompiledPass& pass = graph.passes()[i];
        if (pass.record) {
            pass.record(cmd, context);
        }
    }
    return result;
}

void GraphExecutor::flushRetired() {
    Impl& impl = *impl_;
    for (FrameSlot& slot : impl.slots) {
        for (auto& [key, cached] : slot.entries) {
            (void)key;
            impl.removeSlots(cached);
            impl.transientBytes -= std::min(impl.transientBytes, cached.bytes);
        }
        slot.entries.clear();
        for (auto& [groupId, group] : slot.aliasGroups) {
            (void)groupId;
            for (auto& [key, cached] : group.entries) {
                (void)key;
                impl.removeSlots(cached);
            }
            impl.transientBytes -= std::min(impl.transientBytes, group.bytes);
            impl.aliasBlockCount -= std::min(impl.aliasBlockCount, 1u);
            impl.aliasByteCount -= std::min(impl.aliasByteCount, group.bytes);
        }
        slot.aliasGroups.clear();
    }
    impl.retired.clear();
    impl.bindless->flushRetired();
}

void GraphExecutor::setAliasingEnabled(bool enabled) {
    impl_->aliasing = enabled;
}

auto GraphExecutor::aliasingEnabled() const -> bool {
    return impl_->aliasing;
}

auto GraphExecutor::transientBytes() const -> uint64_t {
    return impl_->transientBytes;
}

auto GraphExecutor::retiredCount() const -> uint32_t {
    uint32_t count = 0;
    for (const RetiredResource& resource : impl_->retired) {
        count += static_cast<uint32_t>(resource.entries.size());
    }
    return count;
}

auto GraphExecutor::aliasBlocks() const -> uint32_t {
    return impl_->aliasBlockCount;
}

auto GraphExecutor::aliasBytes() const -> uint64_t {
    return impl_->aliasByteCount;
}

}  // namespace rg
