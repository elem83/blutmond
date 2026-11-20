#pragma once
#include "gfx/graph.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>

namespace frame {

struct FrameKey {
    std::string builderId;
    uint64_t structuralHash = 0;
    uint32_t width = 0;
    uint32_t height = 0;

    auto operator==(const FrameKey&) const -> bool = default;
};

class FrameGraphCache {
   public:
    explicit FrameGraphCache(size_t budgetEntries = 4);
    ~FrameGraphCache();

    FrameGraphCache(const FrameGraphCache&) = delete;
    auto operator=(const FrameGraphCache&) -> FrameGraphCache& = delete;
    FrameGraphCache(FrameGraphCache&&) = delete;
    auto operator=(FrameGraphCache&&) -> FrameGraphCache& = delete;

    auto get(const FrameKey& key) -> std::shared_ptr<const rg::CompiledGraph>;
    auto put(const FrameKey& key, std::shared_ptr<const rg::CompiledGraph> graph)
        -> std::shared_ptr<const rg::CompiledGraph>;
    void erase(const FrameKey& key);
    // Size changes recompile into the same structural key; this drops only the cached copy.
    void eraseSize(const FrameKey& key) {
        erase(key);
    }
    void clear();
    [[nodiscard]] auto compileCount() const -> uint32_t {
        return compileCount_;
    }
    [[nodiscard]] auto size() const -> size_t {
        return entries_.size();
    }
    [[nodiscard]] auto budget() const -> size_t {
        return budget_;
    }

   private:
    struct Entry {
        std::shared_ptr<const rg::CompiledGraph> graph;
        std::list<FrameKey>::iterator lru;
    };

    void evictIfNeeded();

    size_t budget_;
    uint32_t compileCount_ = 0;
    std::list<FrameKey> lru_;  // front = most recently used
    std::unordered_map<std::string, Entry> entries_;
};

auto frameKeyString(const FrameKey& key) -> std::string;

}  // namespace frame
