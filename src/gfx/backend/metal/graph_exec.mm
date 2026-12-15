#include "gfx/graph_exec.hpp"

#include "gfx/backend/metal/command_encoder_metal.hpp"
#include "gfx/backend/metal/mapping.hpp"
#include "gfx/bindless.hpp"
#include "gfx/resources.hpp"

#include <array>
#include <print>
#include <unordered_map>

namespace rg {
namespace {

using namespace gfx::backend::metal;

auto textureBytes(const gfx::Image& image) -> uint64_t {
    const gfx::ImageDesc& desc = image.desc;
    uint64_t bytes = 0;
    for (uint32_t mip = 0; mip < desc.mips; ++mip) {
        const uint64_t w = std::max(1U, desc.extent.width >> mip);
        const uint64_t h = std::max(1U, desc.extent.height >> mip);
        const uint64_t d = std::max(1U, desc.extent.depth >> mip);
        bytes += w * h * d * desc.layers * gfx::formatPixelBytes(desc.format);
        if (desc.samples > 1) {
            bytes *= desc.samples;
        }
    }
    return bytes;
}

struct CachedResource {
    ResourceKind kind = ResourceKind::Texture;
    TextureDesc textureDesc;
    BufferDesc bufferDesc;
    gfx::Image image;
    gfx::ImageView view;
    gfx::Buffer buffer;
    uint32_t sampledSlot = kInvalidHandle;
    uint32_t storageSlot = kInvalidHandle;
    std::vector<gfx::ImageView> mipViews;
    std::vector<uint32_t> mipStorageSlots;
    uint64_t bytes = 0;
};

struct RetiredEntry {
    uint64_t frame = 0;
    CachedResource entry;
};

auto keyFor(const CompiledResource& resource, uint32_t partition, gfx::Extent2D reference) -> std::string {
    std::string key = std::to_string(partition) + "|" + std::to_string(resource.id) + "|" +
                      std::to_string(static_cast<uint32_t>(resource.kind));
    if (resource.kind == ResourceKind::Texture) {
        const gfx::Extent2D extent = resource.texture.size.resolve(reference);
        const auto& d = resource.texture;
        key += "|" + std::to_string(extent.width) + "x" + std::to_string(extent.height) + "|" +
               std::to_string(static_cast<uint32_t>(d.format)) + "|" + std::to_string(d.mipLevels) + "|" +
               std::to_string(d.arrayLayers) + "|" + std::to_string(d.samples) + "|" +
               std::to_string(static_cast<uint32_t>(d.usage));
    } else if (resource.kind == ResourceKind::Buffer) {
        key += "|" + std::to_string(resource.buffer.size) + "|" +
               std::to_string(static_cast<uint32_t>(resource.buffer.usage));
    }
    return key;
}

auto matches(const CachedResource& cached, const CompiledResource& resource, gfx::Extent2D reference) -> bool {
    if (cached.kind != resource.kind) {
        return false;
    }
    if (resource.kind == ResourceKind::Texture) {
        return cached.textureDesc == resource.texture &&
               cached.image.desc.extent.width == resource.texture.size.resolve(reference).width &&
               cached.image.desc.extent.height == resource.texture.size.resolve(reference).height;
    }
    if (resource.kind == ResourceKind::Buffer) {
        return cached.bufferDesc == resource.buffer;
    }
    return true;
}

}  // namespace

struct GraphExecutor::Impl {
    const gfx::Context* ctx = nullptr;
    Bindless* bindless = nullptr;
    std::array<std::unordered_map<std::string, CachedResource>, gfx::kFramesInFlight> slots;
    std::vector<RetiredEntry> retired;
    uint64_t transientBytes = 0;
    uint64_t lastFrame = 0;
    bool aliasing = false;

    auto retire(CachedResource&& entry, uint64_t frameIndex) -> void {
        if (entry.sampledSlot != kInvalidHandle) {
            bindless->remove(entry.sampledSlot);
        }
        if (entry.storageSlot != kInvalidHandle) {
            bindless->removeStorage(entry.storageSlot);
        }
        for (const uint32_t slot : entry.mipStorageSlots) {
            if (slot != kInvalidHandle) {
                bindless->removeStorage(slot);
            }
        }
        transientBytes -= entry.bytes;
        retired.push_back({.frame = frameIndex, .entry = std::move(entry)});
    }

    void collectRetired(uint64_t frameIndex) {
        std::erase_if(retired, [frameIndex](const RetiredEntry& entry) {
            return entry.frame + Bindless::kRetireDelay <= frameIndex;
        });
        bindless->advanceFrame(frameIndex);
    }

    void registerMipSlots(CachedResource& cached) {
        const gfx::ImageDesc& desc = cached.image.desc;
        if ((desc.usage & gfx::ImageUsage::Storage) == gfx::ImageUsage::None || desc.mips <= 1) {
            return;
        }
        cached.mipStorageSlots.resize(desc.mips);
        for (uint32_t mip = 0; mip < desc.mips; ++mip) {
            cached.mipViews.push_back(
                createImageViewRange(*ctx, cached.image, desc, mip, 1));
            cached.mipStorageSlots[mip] = bindless->addStorage(cached.mipViews.back()).value_or(kInvalidHandle);
        }
    }

};

auto makeExecuted(const CompiledResource& resource, const CachedResource& cached) -> ExecutedResource {
    ExecutedResource out;
    out.id = resource.id;
    out.version = resource.version;
    out.kind = resource.kind;
    out.imported = false;
    switch (resource.kind) {
        case ResourceKind::Texture:
            out.image = cached.image;
            out.view = cached.image.view;
            out.aspect = gfx::aspectOf(cached.image.desc.format);
            out.extent = {cached.image.desc.extent.width, cached.image.desc.extent.height};
            out.sampledSlot = cached.sampledSlot;
            out.storageSlot = cached.storageSlot;
            out.mipStorageSlots = cached.mipStorageSlots;
            break;
        case ResourceKind::Buffer:
            out.buffer = cached.buffer;
            out.address = cached.buffer.addr;
            break;
        case ResourceKind::AccelerationStructure:
            out.buffer = cached.buffer;
            out.address = cached.buffer.addr;
            break;
    }
    return out;
}

GraphExecutor::GraphExecutor(const gfx::Context& ctx, Bindless& bindless) : impl_(std::make_unique<Impl>()) {
    impl_->ctx = &ctx;
    impl_->bindless = &bindless;
}

GraphExecutor::~GraphExecutor() = default;
GraphExecutor::GraphExecutor(GraphExecutor&&) noexcept = default;
auto GraphExecutor::operator=(GraphExecutor&&) noexcept -> GraphExecutor& = default;

void GraphExecutor::releaseCached() {
    Impl& impl = *impl_;
    for (auto& slot : impl.slots) {
        for (auto& [key, entry] : slot) {
            if (entry.sampledSlot != kInvalidHandle) {
                impl.bindless->remove(entry.sampledSlot);
            }
            if (entry.storageSlot != kInvalidHandle) {
                impl.bindless->removeStorage(entry.storageSlot);
            }
            for (const uint32_t mipSlot : entry.mipStorageSlots) {
                if (mipSlot != kInvalidHandle) {
                    impl.bindless->removeStorage(mipSlot);
                }
            }
        }
        slot.clear();
    }
    impl.retired.clear();
    impl.transientBytes = 0;
    impl.bindless->flushRetired();
}

void GraphExecutor::flushRetired() {
    impl_->retired.clear();
    impl_->bindless->flushRetired();
}

void GraphExecutor::setAliasingEnabled(bool enabled) {
    impl_->aliasing = enabled;
}

auto GraphExecutor::aliasingEnabled() const -> bool {
    return false;
}

auto GraphExecutor::transientBytes() const -> uint64_t {
    return impl_->transientBytes;
}

auto GraphExecutor::retiredCount() const -> uint32_t {
    return static_cast<uint32_t>(impl_->retired.size());
}

auto GraphExecutor::aliasBlocks() const -> uint32_t {
    return 0;
}

auto GraphExecutor::aliasBytes() const -> uint64_t {
    return 0;
}

void GraphExecutor::execute(const CompiledGraph& graph, gfx::CommandEncoder& cmd, uint32_t frameSlot,
                            uint64_t frameIndex) {
    (void)execute(graph, cmd, frameSlot, frameIndex, ImportBindings{}, nullptr);
}

auto GraphExecutor::execute(const CompiledGraph& graph, gfx::CommandEncoder& cmd, uint32_t frameSlot,
                            uint64_t frameIndex, const ImportBindings& imports, const void* runtime,
                            const void* tooling, uint32_t partition) -> ExecuteResult {
    Impl& impl = *impl_;
    impl.lastFrame = frameIndex;
    impl.collectRetired(frameIndex);
    ExecuteResult result;
    (void)solveFrameBarriers(graph, imports, result.finalStates);

    const gfx::Extent2D reference = graph.referenceExtent();
    std::unordered_map<uint32_t, ExecutedResource> resources;
    auto& slotEntries = impl.slots[frameSlot % gfx::kFramesInFlight];

    for (const CompiledResource& resource : graph.resources()) {
        if (!resource.used) {
            continue;
        }
        ExecutedResource executed;
        if (resource.imported) {
            executed.id = resource.id;
            executed.version = resource.version;
            executed.kind = resource.kind;
            executed.imported = true;
            const auto it = imports.find(resource.id);
            if (it != imports.end()) {
                const ImportBinding& binding = it->second;
                executed.image = binding.image;
                executed.view = binding.view;
                executed.buffer = binding.buffer;
                executed.address = binding.address;
                executed.accelerationStructure = binding.accelerationStructure;
                executed.sampledSlot = binding.sampledSlot;
                executed.storageSlot = binding.storageSlot;
                executed.extent = binding.extent.width != 0 ? binding.extent
                                                           : gfx::Extent2D{binding.image.desc.extent.width,
                                                                             binding.image.desc.extent.height};
                executed.aspect = gfx::aspectOf(binding.image.desc.format);
            }
        } else {
            const std::string key = keyFor(resource, partition, reference);
            auto it = slotEntries.find(key);
            if (it != slotEntries.end() && !matches(it->second, resource, reference)) {
                impl.retire(std::move(it->second), frameIndex);
                slotEntries.erase(it);
                it = slotEntries.end();
            }
            if (it == slotEntries.end()) {
                CachedResource cached;
                cached.kind = resource.kind;
                switch (resource.kind) {
                    case ResourceKind::Texture: {
                        cached.textureDesc = resource.texture;
                        const gfx::Extent2D extent = resource.texture.size.resolve(reference);
                        gfx::ImageDesc desc{
                            .format = resource.texture.format,
                            .extent = {.width = std::max(extent.width, 1U), .height = std::max(extent.height, 1U), .depth = 1},
                            .mips = resource.texture.mipLevels == 0 ? 1U : resource.texture.mipLevels,
                            .layers = std::max(1U, resource.texture.arrayLayers),
                            .samples = std::max(1U, resource.texture.samples),
                            .usage = resource.texture.usage,
                            .viewType = gfx::ViewType::View2D,
                        };
                        if (desc.mips > 1) {
                            desc.usage |= gfx::ImageUsage::TransferSrc | gfx::ImageUsage::TransferDst;
                        }
                        cached.image = createImage(*impl.ctx, desc);
                        if ((resource.texture.usage & gfx::ImageUsage::Sampled) != gfx::ImageUsage::None) {
                            cached.sampledSlot = impl.bindless->addSampled(cached.image.view).value_or(kInvalidHandle);
                        }
                        if ((resource.texture.usage & gfx::ImageUsage::Storage) != gfx::ImageUsage::None && desc.mips <= 1) {
                            cached.storageSlot = impl.bindless->addStorage(cached.image.view).value_or(kInvalidHandle);
                        }
                        impl.registerMipSlots(cached);
                        cached.bytes = textureBytes(cached.image);
                        break;
                    }
                    case ResourceKind::Buffer: {
                        cached.bufferDesc = resource.buffer;
                        cached.buffer = createBuffer(*impl.ctx, std::max<gfx::DeviceSize>(resource.buffer.size, 1),
                                                     resource.buffer.usage, MemKind::Device);
                        cached.bytes = resource.buffer.size;
                        break;
                    }
                    case ResourceKind::AccelerationStructure: {
                        cached.buffer = createBuffer(*impl.ctx, std::max<gfx::DeviceSize>(resource.accelerationStructure.size, 1),
                                                     gfx::BufferUsage::AccelerationStructureStorage, MemKind::Device);
                        cached.bytes = resource.accelerationStructure.size;
                        break;
                    }
                }
                impl.transientBytes += cached.bytes;
                it = slotEntries.emplace(key, std::move(cached)).first;
            }
            executed = makeExecuted(resource, it->second);
        }
        resources.emplace(resource.id, executed);
    }

    bool first = true;
    for (const CompiledPass& pass : graph.passes()) {
        if (!first) {
            cmd.pipelineBarriers({}, {}, std::array{gfx::MemoryBarrier{.srcStage = gfx::Stage::AllCommands,
                                                             .srcAccess = gfx::Access::MemoryRead | gfx::Access::MemoryWrite,
                                                             .dstStage = gfx::Stage::AllCommands,
                                                             .dstAccess = gfx::Access::MemoryRead | gfx::Access::MemoryWrite}});
        }
        first = false;
        PassContext ctx(cmd, frameIndex, frameSlot, &resources, runtime, tooling);
        if (pass.record) {
            pass.record(cmd, ctx);
        }
    }
    return result;
}

}  // namespace rg
