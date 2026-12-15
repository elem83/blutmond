#include "scene/mesh_arena.hpp"

#include "vkwrapper.hpp"

#include <algorithm>
#include <cstring>
#include <print>

namespace {

auto alignUp(const uint64_t value, const uint64_t alignment) -> uint64_t {
    return (value + alignment - 1) / alignment * alignment;
}

}

MeshArena::MeshArena(const Context& ctx, UploadContext& upload, const uint64_t chunkBytes, Bindless* bindless)
    : ctx_(&ctx), upload_(&upload), bindless_(bindless), core_(256, chunkBytes, kFramesInFlight) {}

auto MeshArena::stats() const -> scene::runtime::ArenaCore::Stats {
    return core_.stats();
}

void MeshArena::ensureChunk(const uint32_t chunk) {
    while (chunks_.size() <= chunk) {
        const uint32_t index = static_cast<uint32_t>(chunks_.size());
        const uint64_t capacity = core_.chunkCapacity(index);
        const uint64_t bytes = capacity + core_.alignment();
        gfx::BufferUsage usage = gfx::BufferUsage::Storage;
        if (ctx_->features.accelerationStructure) {
            usage |= gfx::BufferUsage::AccelerationStructureBuildInput;
        }
        Buffer buffer = createBuffer(*ctx_, bytes, usage, MemKind::Device);
        const uint64_t pad = alignUp(buffer.addr, core_.alignment()) - buffer.addr;
        bases_.push_back(buffer.addr + pad);
        pads_.push_back(pad);
        std::array<uint32_t, static_cast<size_t>(BufferHeapKind::Count)> slots{};
        slots.fill(0xFFFFFFFFU);
        if (bindless_ != nullptr) {
            for (const BufferHeapKind kind :
                 {BufferHeapKind::Meshlet, BufferHeapKind::BoundingSphere, BufferHeapKind::Aabb, BufferHeapKind::Uint,
                  BufferHeapKind::Float3, BufferHeapKind::Float2, BufferHeapKind::Uint4, BufferHeapKind::Float4}) {
                slots[static_cast<size_t>(kind)] =
                    bindless_->addHeapBuffer(kind, buffer, pad).value_or(0xFFFFFFFFU);
            }
        }
        chunkSlots_.push_back(slots);
        chunks_.push_back(std::move(buffer));
    }
}

auto MeshArena::alloc(const uint64_t bytes) -> std::optional<Range> {
    const auto range = core_.alloc(bytes);
    if (!range) {
        return std::nullopt;
    }
    ensureChunk(range->chunk);
    return range;
}

auto MeshArena::address(const Range& range) const -> gfx::DeviceAddress {
    if (range.chunk >= bases_.size()) {
        return 0;
    }
    return bases_[range.chunk] + range.offset;
}

void MeshArena::free(const Range range) {
    core_.free(range, frameIndex_);
}

void MeshArena::beginFrame(const uint64_t frameIndex) {
    frameIndex_ = frameIndex;
    core_.release(frameIndex);
}

void MeshArena::upload(const Range& range, const std::span<const std::byte> data) {
    if (range.chunk >= chunks_.size() || data.size() > range.size) {
        return;
    }
    upload_->uploadBuffer(chunks_[range.chunk], pads_[range.chunk] + range.offset, data);
}

