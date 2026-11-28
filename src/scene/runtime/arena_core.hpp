#pragma once
#include <cstdint>
#include <optional>
#include <vector>

namespace scene::runtime {

class ArenaCore {
   public:
    static constexpr uint32_t kInvalidChunk = UINT32_MAX;

    struct Range {
        uint32_t chunk = kInvalidChunk;
        uint64_t offset = 0;
        uint64_t size = 0;
    };

    struct Stats {
        uint64_t capacityBytes = 0;
        uint64_t usedBytes = 0;
        uint64_t largestFreeRun = 0;
        uint32_t freeRuns = 0;
        uint32_t chunks = 0;
    };

    explicit ArenaCore(uint64_t alignment = 256, uint64_t chunkBytes = 64ULL << 20, uint32_t delayFrames = 2);

    auto alloc(uint64_t bytes) -> std::optional<Range>;
    void free(Range range, uint64_t frameIndex);
    void release(uint64_t frameIndex);

    auto chunkCount() const -> uint32_t {
        return static_cast<uint32_t>(free_.size());
    }
    auto chunkCapacity(uint32_t chunk) const -> uint64_t {
        return chunk < capacity_.size() ? capacity_[chunk] : 0;
    }
    auto alignment() const -> uint64_t {
        return alignment_;
    }
    auto stats() const -> Stats;

   private:
    struct Span {
        uint64_t offset = 0;
        uint64_t size = 0;
    };
    struct Pending {
        uint64_t frame = 0;
        uint32_t chunk = 0;
        Span span;
    };

    void insertFree(uint32_t chunk, Span span);

    uint64_t alignment_;
    uint64_t chunkBytes_;
    uint32_t delay_;
    std::vector<std::vector<Span>> free_;
    std::vector<uint64_t> capacity_;
    std::vector<Pending> pending_;
    uint64_t used_ = 0;
};

}
