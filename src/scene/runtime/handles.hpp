#pragma once
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace scene::runtime {

inline constexpr uint32_t kInvalidIndex = UINT32_MAX;

struct AssetHandle {
    uint32_t index = kInvalidIndex;
    uint32_t generation = 0;
};
struct MeshHandle {
    uint32_t index = kInvalidIndex;
    uint32_t generation = 0;
};
struct MaterialHandle {
    uint32_t index = kInvalidIndex;
    uint32_t generation = 0;
};
struct InstanceHandle {
    uint32_t index = kInvalidIndex;
    uint32_t generation = 0;
};
struct LightHandle {
    uint32_t index = kInvalidIndex;
    uint32_t generation = 0;
};

template <typename H>
concept GenerationalHandle = requires(H h) {
    { h.index } -> std::convertible_to<uint32_t>;
    { h.generation } -> std::convertible_to<uint32_t>;
};

template <typename H>
[[nodiscard]] constexpr auto isValidHandle(const H& handle) -> bool {
    return handle.index != kInvalidIndex;
}

template <typename T, GenerationalHandle HandleT>
class SlotTable {
   public:
    struct Slot {
        T value{};
        uint32_t generation = 1;
        bool live = false;
    };

    [[nodiscard]] auto emplace(T&& value) -> HandleT {
        uint32_t index = kInvalidIndex;
        if (!free_.empty()) {
            index = free_.back();
            free_.pop_back();
        } else {
            index = static_cast<uint32_t>(slots_.size());
            slots_.emplace_back();
        }
        Slot& slot = slots_[index];
        slot.value = std::move(value);
        slot.live = true;
        ++liveCount_;
        return HandleT{.index = index, .generation = slot.generation};
    }

    [[nodiscard]] auto get(HandleT handle) -> T* {
        T* value = tryGet(handle);
        assert(value != nullptr && "stale runtime scene handle");
        return value;
    }
    [[nodiscard]] auto get(HandleT handle) const -> const T* {
        const T* value = tryGet(handle);
        assert(value != nullptr && "stale runtime scene handle");
        return value;
    }

    [[nodiscard]] auto tryGet(HandleT handle) -> T* {
        if (handle.index >= slots_.size()) {
            return nullptr;
        }
        Slot& slot = slots_[handle.index];
        return (slot.live && slot.generation == handle.generation) ? &slot.value : nullptr;
    }
    [[nodiscard]] auto tryGet(HandleT handle) const -> const T* {
        if (handle.index >= slots_.size()) {
            return nullptr;
        }
        const Slot& slot = slots_[handle.index];
        return (slot.live && slot.generation == handle.generation) ? &slot.value : nullptr;
    }

    void destroy(HandleT handle) {
        if (handle.index >= slots_.size()) {
            return;
        }
        Slot& slot = slots_[handle.index];
        if (!slot.live || slot.generation != handle.generation) {
            return;
        }
        slot.value = T{};
        slot.live = false;
        slot.generation = slot.generation == UINT32_MAX ? 1U : slot.generation + 1U;
        --liveCount_;
        free_.push_back(handle.index);
    }

    void clear() {
        slots_.clear();
        free_.clear();
        liveCount_ = 0;
    }

    [[nodiscard]] auto size() const -> size_t {
        return slots_.size();
    }
    [[nodiscard]] auto capacity() const -> size_t {
        return slots_.size();
    }
    [[nodiscard]] auto liveAt(const uint32_t index) const -> const T* {
        return index < slots_.size() && slots_[index].live ? &slots_[index].value : nullptr;
    }
    [[nodiscard]] auto liveAt(const uint32_t index) -> T* {
        return index < slots_.size() && slots_[index].live ? &slots_[index].value : nullptr;
    }
    [[nodiscard]] auto handleAt(const uint32_t index) const -> HandleT {
        if (index >= slots_.size() || !slots_[index].live) {
            return HandleT{};
        }
        return HandleT{.index = index, .generation = slots_[index].generation};
    }
    [[nodiscard]] auto liveCount() const -> size_t {
        return liveCount_;
    }

   private:
    std::vector<Slot> slots_;
    std::vector<uint32_t> free_;
    size_t liveCount_ = 0;
};

}
