#pragma once

#include <cstddef>
#include <cstdint>

#include "gfx/context.hpp"
#include "gfx/resources.hpp"
#include "vkwrapper.hpp"

#include <optional>
#include <vector>
#include <volk.h>

class SlotAllocator {
   public:
    // Slots [0, reserved) are never handed out.
    explicit SlotAllocator(uint32_t cap, uint32_t reserved = 0);

    // nullopt when every slot is in use.
    auto alloc() -> std::optional<uint32_t>;
    void free(uint32_t slot);

    void retire(uint32_t slot, uint64_t frame);
    auto collect(uint64_t currentFrame, uint64_t delay) -> std::vector<uint32_t>;
    // collect() for everything, regardless of age (shutdown / device idle).
    auto collectAll() -> std::vector<uint32_t>;
    auto retiredCount() const -> size_t {
        return retired_.size();
    }
    [[nodiscard]] auto isActive(uint32_t slot) const -> bool {
        return slot < cap_ && used_[slot] && !retiredFlag_[slot];
    }

   private:
    struct Retired {
        uint32_t slot;
        uint64_t frame;
    };

    uint32_t cap_;
    uint32_t reserved_;
    uint32_t next_;                // first never-used slot
    std::vector<uint32_t> freed_;  // recycled slots
    std::vector<bool> used_;       // used_[slot]: allocated (retired slots stay allocated until collected)
    std::vector<bool> retiredFlag_;
    std::vector<Retired> retired_;  // in retirement order (frames are non-decreasing)
};

class Bindless {
   public:
    // Requested sizes (clamped down, with a log line, to what the device supports).
    static constexpr uint32_t kMaxSampled = 65536;
    static constexpr uint32_t kMaxSamplers = 64;
    static constexpr uint32_t kMaxStorage = 4096;
    static constexpr uint32_t kPushConstantBytes = 128;

    // Creates the set and uploads the 1x1 white fallback texture into sampled slot 0.
    Bindless(const Context& ctx, UploadContext& upload);

    static constexpr uint64_t kRetireDelay = kFramesInFlight + 8;

    auto addSampled(VkImageView view) -> std::optional<uint32_t>;
    // Writes `view` (storage, GENERAL) into a free slot. nullopt + error log when full.
    auto addStorage(VkImageView view) -> std::optional<uint32_t>;
    void removeStorage(uint32_t storageIdx);
    // Samplers are never freed. When full, logs an error and returns 0 (the first sampler).
    auto addSampler(VkSampler sampler) -> uint32_t;
    void setTlas(uint32_t slot, VkAccelerationStructureKHR tlas);
    void remove(uint32_t sampledIdx);

    void advanceFrame(uint64_t frame);

    void flushRetired();

    auto set() const -> VkDescriptorSet {
        return set_;
    }
    auto pipelineLayout() const -> VkPipelineLayout {
        return pipelineLayout_.get();
    }
    auto setLayout() const -> VkDescriptorSetLayout {
        return setLayout_.get();
    }
    // Device-clamped capacities.
    auto sampledCapacity() const -> uint32_t {
        return sampledCap_;
    }
    auto samplerCapacity() const -> uint32_t {
        return samplerCap_;
    }
    auto storageCapacity() const -> uint32_t {
        return storageCap_;
    }

   private:
    struct Caps {
        uint32_t sampled;
        uint32_t samplers;
        uint32_t storage;
    };
    Bindless(const Context& ctx, UploadContext& upload, Caps caps);  // delegated to; queries limits once
    void writeSampled(uint32_t slot, VkImageView view);
    void recycle(const std::vector<uint32_t>& slots);

    const Context* ctx_;
    uint32_t sampledCap_;
    uint32_t samplerCap_;
    uint32_t storageCap_;
    uint64_t currentFrame_ = 0;
    SlotAllocator sampled_;
    SlotAllocator samplers_;
    SlotAllocator storage_;
    Image fallback_;
    bool accelerationBinding_ = false;
    vkw::DescriptorSetLayout setLayout_;
    vkw::PipelineLayout pipelineLayout_;
    vkw::DescriptorPool pool_;
    VkDescriptorSet set_ = VK_NULL_HANDLE;  // freed with the pool
};
