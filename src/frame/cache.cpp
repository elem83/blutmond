#include "frame/cache.hpp"

#include <format>
#include <utility>

namespace frame {

namespace {

auto mapKey(const FrameKey& key) -> std::string {
    return std::format("{}#{}@{}x{}", key.builderId, key.structuralHash, key.width, key.height);
}

}  // namespace

FrameGraphCache::FrameGraphCache(const size_t budgetEntries) : budget_(budgetEntries == 0 ? 1 : budgetEntries) {}

FrameGraphCache::~FrameGraphCache() = default;

void FrameGraphCache::evictIfNeeded() {
    while (entries_.size() > budget_ && !lru_.empty()) {
        const FrameKey oldest = lru_.back();
        lru_.pop_back();
        entries_.erase(mapKey(oldest));
    }
}

auto FrameGraphCache::get(const FrameKey& key) -> std::shared_ptr<const rg::CompiledGraph> {
    const auto it = entries_.find(mapKey(key));
    if (it == entries_.end()) {
        return nullptr;
    }
    lru_.erase(it->second.lru);
    lru_.push_front(key);
    it->second.lru = lru_.begin();
    return it->second.graph;
}

auto FrameGraphCache::put(const FrameKey& key, std::shared_ptr<const rg::CompiledGraph> graph)
    -> std::shared_ptr<const rg::CompiledGraph> {
    ++compileCount_;
    const std::string map = mapKey(key);
    if (const auto it = entries_.find(map); it != entries_.end()) {
        lru_.erase(it->second.lru);
        entries_.erase(it);
    }
    lru_.push_front(key);
    entries_.emplace(map, Entry{.graph = graph, .lru = lru_.begin()});
    evictIfNeeded();
    return graph;
}

void FrameGraphCache::erase(const FrameKey& key) {
    const auto it = entries_.find(mapKey(key));
    if (it == entries_.end()) {
        return;
    }
    lru_.erase(it->second.lru);
    entries_.erase(it);
}

void FrameGraphCache::clear() {
    entries_.clear();
    lru_.clear();
}

auto frameKeyString(const FrameKey& key) -> std::string {
    return std::format("{}#{:016x}@{}x{}", key.builderId, key.structuralHash, key.width, key.height);
}

}  // namespace frame
