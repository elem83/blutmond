#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "frame/frame.hpp"
#include "gfx/graph.hpp"

#include <volk.h>

namespace frame {

class HistoryTarget {
   public:
    struct Slot {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t sampledSlot = rg::kInvalidHandle;
        uint32_t storageSlot = rg::kInvalidHandle;
    };

    struct Frame {
        bool valid = false;
        rg::TextureHandle read{};
        rg::TextureHandle write{};

        auto operator==(const Frame&) const -> bool = default;
    };

    HistoryTarget(std::string name, const rg::TextureDesc& desc, VkExtent2D extent)
        : name_(std::move(name)), desc_(desc), extent_(extent) {
        desc_.size = rg::SizeSpec::absolute(extent.width, extent.height);
    }

    [[nodiscard]] auto name() const -> const std::string& {
        return name_;
    }
    [[nodiscard]] auto desc() const -> const rg::TextureDesc& {
        return desc_;
    }
    [[nodiscard]] auto extent() const -> VkExtent2D {
        return extent_;
    }
    // True while a completed frame left usable history in this frame's read slot.
    [[nodiscard]] auto valid() const -> bool {
        return valid_;
    }
    // Physical slot this frame's write role uses (read is the other one).
    [[nodiscard]] auto writeIndex() const -> uint32_t {
        return writeSlot_;
    }
    [[nodiscard]] auto readIndex() const -> uint32_t {
        return writeSlot_ ^ 1U;
    }
    [[nodiscard]] auto slot(uint32_t index) const -> const Slot& {
        return slots_[index % 2U];
    }
    // State tracked for one physical slot (the final state of the last commit).
    [[nodiscard]] auto state(uint32_t index) const -> const ResourceState& {
        return state_[index % 2U];
    }

    auto declare(GraphBuilder& builder) -> Frame {
        const uint32_t write = writeSlot_;
        const uint32_t read = writeSlot_ ^ 1U;
        const auto import = [&](const uint32_t index, const char* role) {
            const Slot& bound = slots_[index];
            rg::TextureImport binding;
            binding.view = bound.view;
            binding.sampledSlot = bound.sampledSlot;
            binding.storageSlot = bound.storageSlot;
            return builder.importTexture(bound.image, desc_, binding, state_[index], name_ + role);
        };
        declaredRead_ = import(read, ".read");
        declaredWrite_ = import(write, ".write");
        declaredReadSlot_ = read;
        declaredWriteSlot_ = write;
        declared_ = true;
        return {.valid = valid_, .read = declaredRead_, .write = declaredWrite_};
    }

    // Import alias so a history reads as a value at the call site: `auto h = history.import(g);`.
    auto import(GraphBuilder& builder) -> Frame {
        return declare(builder);
    }

    // Owner side: after creating (or re-creating) the images for one slot.
    void setSlot(uint32_t index, const Slot& bound) {
        slots_[index % 2U] = bound;
    }
    void setState(uint32_t index, const ResourceState& state) {
        state_[index % 2U] = state;
    }

    // The next declared frame ignores its history input (camera cut, scene change).
    void invalidate() {
        valid_ = false;
        declared_ = false;
        state_ = {};
    }

    // Test hooks: change the roles / the validity without a commit or an executed frame.
    void flipForTest() {
        writeSlot_ ^= 1U;
        valid_ = true;
        declared_ = false;
    }
    void setValidForTest(const bool valid) {
        valid_ = valid;
    }

    void resize(VkExtent2D extent) {
        extent_ = extent;
        desc_.size = rg::SizeSpec::absolute(extent.width, extent.height);
        slots_ = {};
        state_ = {};
        writeSlot_ = 0;
        declared_ = false;
        valid_ = false;
    }

    void commit(const rg::FinalStates& states) {
        if (!declared_) {
            return;
        }
        if (const ResourceState* state = rg::findFinalState(states, declaredRead_.id); state != nullptr) {
            state_[declaredReadSlot_] = *state;
        }
        if (const ResourceState* state = rg::findFinalState(states, declaredWrite_.id); state != nullptr) {
            state_[declaredWriteSlot_] = *state;
        }
        writeSlot_ ^= 1U;
        valid_ = true;
        declared_ = false;
    }

   private:
    std::string name_;
    rg::TextureDesc desc_;
    VkExtent2D extent_{};
    std::array<Slot, 2> slots_{};
    std::array<ResourceState, 2> state_{};
    uint32_t writeSlot_ = 0;
    bool valid_ = false;
    bool declared_ = false;
    rg::TextureHandle declaredRead_{};
    rg::TextureHandle declaredWrite_{};
    uint32_t declaredReadSlot_ = 0;
    uint32_t declaredWriteSlot_ = 0;
};

}  // namespace frame
