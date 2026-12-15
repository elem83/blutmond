#include "gfx/bindless.hpp"

SlotAllocator::SlotAllocator(uint32_t cap, uint32_t reserved)
    : cap_(cap), reserved_(std::min(reserved, cap)), next_(reserved_), used_(cap, false), retiredFlag_(cap, false) {}

auto SlotAllocator::alloc() -> std::optional<uint32_t> {
    uint32_t slot = 0;
    if (!freed_.empty()) {
        slot = freed_.back();
        freed_.pop_back();
    } else if (next_ < cap_) {
        slot = next_++;
    } else {
        return std::nullopt;
    }
    used_[slot] = true;
    return slot;
}

void SlotAllocator::free(uint32_t slot) {
    if (slot < reserved_ || slot >= cap_ || !used_[slot] || retiredFlag_[slot]) {
        return;
    }
    used_[slot] = false;
    freed_.push_back(slot);
}

void SlotAllocator::retire(uint32_t slot, uint64_t frame) {
    if (slot < reserved_ || slot >= cap_ || !used_[slot] || retiredFlag_[slot]) {
        return;
    }
    retiredFlag_[slot] = true;
    retired_.push_back({.slot = slot, .frame = frame});
}

auto SlotAllocator::collect(uint64_t currentFrame, uint64_t delay) -> std::vector<uint32_t> {
    std::vector<uint32_t> released;
    size_t keep = 0;
    for (const Retired& r : retired_) {
        if (r.frame + delay <= currentFrame) {
            retiredFlag_[r.slot] = false;
            used_[r.slot] = false;
            freed_.push_back(r.slot);
            released.push_back(r.slot);
        } else {
            retired_[keep++] = r;
        }
    }
    retired_.resize(keep);
    return released;
}

auto SlotAllocator::collectAll() -> std::vector<uint32_t> {
    return collect(UINT64_MAX, 0);
}

