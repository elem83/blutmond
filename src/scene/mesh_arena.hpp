#pragma once
#include "gfx/context.hpp"
#include "gfx/resources.hpp"
#include "scene/runtime/arena_core.hpp"

#include <memory>
#include <optional>
#include <span>
#include <vector>

class MeshArena {
   public:
    using Range = scene::runtime::ArenaCore::Range;

    explicit MeshArena(const Context& ctx, UploadContext& upload, uint64_t chunkBytes = 64ULL << 20);

    auto alloc(uint64_t bytes) -> std::optional<Range>;
    auto address(const Range& range) const -> gfx::DeviceAddress;
    void free(Range range);
    void beginFrame(uint64_t frameIndex);
    void upload(const Range& range, std::span<const std::byte> data);
    auto stats() const -> scene::runtime::ArenaCore::Stats;

   private:
    void ensureChunk(uint32_t chunk);

    const Context* ctx_;
    UploadContext* upload_;
    scene::runtime::ArenaCore core_;
    std::vector<Buffer> chunks_;
    std::vector<gfx::DeviceAddress> bases_;
    std::vector<uint64_t> pads_;
    uint64_t frameIndex_ = 0;
};
