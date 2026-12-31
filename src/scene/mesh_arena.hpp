#pragma once
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"
#include "scene/runtime/arena_core.hpp"
#include "shared/types.inl"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <vector>

class MeshArena {
   public:
    using Range = scene::runtime::ArenaCore::Range;

    MeshArena(const Context& ctx, UploadContext& upload, uint64_t chunkBytes, Bindless* bindless);

    auto alloc(uint64_t bytes) -> std::optional<Range>;
    auto address(const Range& range) const -> gfx::DeviceAddress;
    void free(Range range);
    void beginFrame(uint64_t frameIndex);
    void upload(const Range& range, std::span<const std::byte> data);
    auto stats() const -> scene::runtime::ArenaCore::Stats;

    template <typename T>
    auto refFor(const Range& range, const uint64_t sectionOffset, const BufferHeapKind kind) const
        -> DeviceRef<T> {
        const uint32_t index = static_cast<uint32_t>(kind);
        if (range.chunk >= chunkSlots_.size() || chunkSlots_[range.chunk][index] == 0xFFFFFFFFU) {
            return {};
        }
        return {.slot = chunkSlots_[range.chunk][index],
                .elem = static_cast<uint32_t>((range.offset + sectionOffset) / sizeof(T))};
    }

    template <typename T>
    auto addressFor(const DeviceRef<T>& ref, const BufferHeapKind kind) const -> gfx::DeviceAddress {
        if (ref.slot == 0xFFFFFFFFU) {
            return 0;
        }
        const uint32_t index = static_cast<uint32_t>(kind);
        for (size_t chunk = 0; chunk < chunkSlots_.size(); ++chunk) {
            if (chunkSlots_[chunk][index] == ref.slot) {
                return chunks_[chunk].addr + pads_[chunk] + static_cast<gfx::DeviceAddress>(ref.elem) * sizeof(T);
            }
        }
        return 0;
    }

    template <typename T>
    auto bufferFor(const DeviceRef<T>& ref, const BufferHeapKind kind) const -> std::pair<const Buffer*, uint64_t> {
        if (ref.slot == 0xFFFFFFFFU) {
            return {nullptr, 0};
        }
        const uint32_t index = static_cast<uint32_t>(kind);
        for (size_t chunk = 0; chunk < chunkSlots_.size(); ++chunk) {
            if (chunkSlots_[chunk][index] == ref.slot) {
                return {&chunks_[chunk], pads_[chunk] + static_cast<uint64_t>(ref.elem) * sizeof(T)};
            }
        }
        return {nullptr, 0};
    }

   private:
    void ensureChunk(uint32_t chunk);

    const Context* ctx_;
    UploadContext* upload_;
    Bindless* bindless_;
    scene::runtime::ArenaCore core_;
    std::vector<Buffer> chunks_;
    std::vector<gfx::DeviceAddress> bases_;
    std::vector<uint64_t> pads_;
    std::vector<std::array<uint32_t, static_cast<size_t>(BufferHeapKind::Count)>> chunkSlots_;
    uint64_t frameIndex_ = 0;
};
