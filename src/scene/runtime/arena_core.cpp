#include "scene/runtime/arena_core.hpp"

#include <algorithm>
#include <limits>

namespace scene::runtime {
namespace {

auto alignUp(const uint64_t value, const uint64_t alignment) -> uint64_t {
    return (value + alignment - 1) / alignment * alignment;
}

}

ArenaCore::ArenaCore(const uint64_t alignment, const uint64_t chunkBytes, const uint32_t delayFrames)
    : alignment_(std::max<uint64_t>(1, alignment)), chunkBytes_(std::max(alignment_, chunkBytes)),
      delay_(delayFrames) {}

auto ArenaCore::alloc(const uint64_t bytes) -> std::optional<Range> {
    if (bytes == 0) {
        return std::nullopt;
    }
    const uint64_t size = alignUp(bytes, alignment_);

    uint32_t bestChunk = kInvalidChunk;
    size_t bestSpan = 0;
    uint64_t bestSize = std::numeric_limits<uint64_t>::max();
    for (uint32_t c = 0; c < free_.size(); ++c) {
        for (size_t s = 0; s < free_[c].size(); ++s) {
            const uint64_t span = free_[c][s].size;
            if (span >= size && span < bestSize) {
                bestChunk = c;
                bestSpan = s;
                bestSize = span;
            }
        }
    }
    if (bestChunk == kInvalidChunk) {
        const uint64_t capacity = alignUp(std::max(chunkBytes_, size), alignment_);
        free_.push_back({{.offset = 0, .size = capacity}});
        capacity_.push_back(capacity);
        bestChunk = static_cast<uint32_t>(free_.size() - 1);
        bestSpan = 0;
    }

    Span& span = free_[bestChunk][bestSpan];
    const Range range{.chunk = bestChunk, .offset = span.offset, .size = size};
    span.offset += size;
    span.size -= size;
    if (span.size == 0) {
        free_[bestChunk].erase(free_[bestChunk].begin() + static_cast<std::ptrdiff_t>(bestSpan));
    }
    used_ += size;
    return range;
}

void ArenaCore::free(const Range range, const uint64_t frameIndex) {
    if (range.chunk == kInvalidChunk || range.size == 0 || range.chunk >= free_.size()) {
        return;
    }
    used_ -= std::min(used_, range.size);
    pending_.push_back({.frame = frameIndex, .chunk = range.chunk, .span = {.offset = range.offset, .size = range.size}});
}

void ArenaCore::release(const uint64_t frameIndex) {
    if (pending_.empty()) {
        return;
    }
    std::vector<Pending> keep;
    keep.reserve(pending_.size());
    for (const Pending& entry : pending_) {
        if (frameIndex >= entry.frame + delay_) {
            insertFree(entry.chunk, entry.span);
        } else {
            keep.push_back(entry);
        }
    }
    pending_ = std::move(keep);
}

void ArenaCore::insertFree(const uint32_t chunk, const Span span) {
    if (chunk >= free_.size() || span.size == 0) {
        return;
    }
    std::vector<Span>& spans = free_[chunk];
    const auto at = std::lower_bound(spans.begin(), spans.end(), span.offset,
                                     [](const Span& a, const uint64_t offset) { return a.offset < offset; });
    if (at != spans.end() && span.offset + span.size > at->offset) {
        return;
    }
    if (at != spans.begin() && (at - 1)->offset + (at - 1)->size > span.offset) {
        return;
    }
    const auto inserted = spans.insert(at, span);
    size_t i = static_cast<size_t>(std::distance(spans.begin(), inserted));
    if (i > 0 && spans[i - 1].offset + spans[i - 1].size == spans[i].offset) {
        spans[i - 1].size += spans[i].size;
        spans.erase(spans.begin() + static_cast<std::ptrdiff_t>(i));
        --i;
    }
    if (i + 1 < spans.size() && spans[i].offset + spans[i].size == spans[i + 1].offset) {
        spans[i].size += spans[i + 1].size;
        spans.erase(spans.begin() + static_cast<std::ptrdiff_t>(i + 1));
    }
}

auto ArenaCore::stats() const -> Stats {
    Stats out;
    out.chunks = static_cast<uint32_t>(free_.size());
    out.usedBytes = used_;
    for (uint32_t c = 0; c < free_.size(); ++c) {
        out.capacityBytes += capacity_[c];
        for (const Span& span : free_[c]) {
            out.largestFreeRun = std::max(out.largestFreeRun, span.size);
            ++out.freeRuns;
        }
    }
    return out;
}

}
