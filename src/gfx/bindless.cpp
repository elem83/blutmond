#include "gfx/bindless.hpp"

#include <cstdlib>

#include <algorithm>
#include <array>
#include <print>

using vkw::chk;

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

namespace {

struct Limits {
    uint32_t sampled;
    uint32_t samplers;
    uint32_t storage;
};

auto clampedLimits(const Context& ctx) -> Limits {
    VkPhysicalDeviceVulkan12Properties v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceProperties2 props{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &v12};
    vkGetPhysicalDeviceProperties2(ctx.phys, &props);

    auto clamp = [](const char* what, uint32_t requested, uint32_t setLimit, uint32_t stageLimit) {
        const uint32_t cap = std::min({requested, setLimit, stageLimit});
        if (cap < requested) {
            std::println(stderr, "bindless: device supports only {} update-after-bind {} (requested {}), clamping", cap,
                         what, requested);
        }
        return cap;
    };
    return {
        .sampled = clamp("sampled images", Bindless::kMaxSampled, v12.maxDescriptorSetUpdateAfterBindSampledImages,
                         v12.maxPerStageDescriptorUpdateAfterBindSampledImages),
        .samplers = clamp("samplers", Bindless::kMaxSamplers, v12.maxDescriptorSetUpdateAfterBindSamplers,
                          v12.maxPerStageDescriptorUpdateAfterBindSamplers),
        .storage = clamp("storage images", Bindless::kMaxStorage, v12.maxDescriptorSetUpdateAfterBindStorageImages,
                         v12.maxPerStageDescriptorUpdateAfterBindStorageImages),
    };
}

[[noreturn]] void failDescriptorIndexing(const char* what, const VkResult result) {
    std::println(stderr,
                 "bindless: {} failed (VkResult {}): the device was not created with the descriptor-indexing "
                 "feature group (runtimeDescriptorArray, descriptorBindingPartiallyBound, "
                 "descriptorBindingSampledImageUpdateAfterBind, descriptorBindingStorageImageUpdateAfterBind, "
                 "descriptorBindingUpdateUnusedWhilePending). Enable allRequiredFeatures() at vkCreateDevice.",
                 what, static_cast<int>(result));
    std::exit(static_cast<int>(result));
}

}  // namespace

Bindless::Bindless(const Context& ctx, UploadContext& upload)
    : Bindless(ctx, upload, [&ctx] {
          const Limits l = clampedLimits(ctx);
          return Caps{.sampled = l.sampled, .samplers = l.samplers, .storage = l.storage};
      }()) {}

Bindless::Bindless(const Context& ctx, UploadContext& upload, Caps caps)
    : ctx_(&ctx),
      sampledCap_(caps.sampled),
      samplerCap_(caps.samplers),
      storageCap_(caps.storage),
      sampled_(sampledCap_, 1),  // slot 0 = white fallback
      samplers_(samplerCap_),
      storage_(storageCap_) {
    const VkDevice device = ctx.device.get();
    chk(ctx.props.properties.limits.maxPushConstantsSize >= kPushConstantBytes);

    // 1x1 white fallback texture (sampled slot 0).
    fallback_ = createImage(ctx, {.format = VK_FORMAT_R8G8B8A8_UNORM,
                                  .extent = {.width = 1, .height = 1, .depth = 1},
                                  .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT});
    constexpr std::array<std::byte, 4> kWhite{std::byte{0xFF}, std::byte{0xFF}, std::byte{0xFF}, std::byte{0xFF}};
    upload.uploadImage2D(fallback_, kWhite);
    upload.flush();

    constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_ALL;
    std::vector<VkDescriptorSetLayoutBinding> bindings{{
        {.binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = sampledCap_,
         .stageFlags = kStages},
        {.binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .descriptorCount = samplerCap_,
         .stageFlags = kStages},
        {.binding = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = storageCap_,
         .stageFlags = kStages},
    }};
    constexpr VkDescriptorBindingFlags kBindingFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                                       VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                                       VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
    std::vector<VkDescriptorBindingFlags> flags(bindings.size(), kBindingFlags);
    accelerationBinding_ =
        ctx.features.accelerationStructure && ctx.features.descriptorBindingAccelerationStructureUpdateAfterBind;
    if (accelerationBinding_) {
        bindings.push_back({.binding = 3,
                            .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                            .descriptorCount = kFramesInFlight,
                            .stageFlags = kStages});
        flags.push_back(kBindingFlags);
    }
    const VkDescriptorSetLayoutBindingFlagsCreateInfo flagsCI{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(flags.size()),
        .pBindingFlags = flags.data(),
    };
    const VkDescriptorSetLayoutCreateInfo layoutCI{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &flagsCI,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data(),
    };
    VkDescriptorSetLayout setLayoutRaw = VK_NULL_HANDLE;
    if (const VkResult result = vkCreateDescriptorSetLayout(device, &layoutCI, nullptr, &setLayoutRaw);
        result != VK_SUCCESS) {
        failDescriptorIndexing("vkCreateDescriptorSetLayout", result);
    }
    setLayout_ = vkw::DescriptorSetLayout{setLayoutRaw, vkw::DescriptorSetLayoutDeleter{.device = device}};

    const VkPushConstantRange pushRange{.stageFlags = VK_SHADER_STAGE_ALL, .offset = 0, .size = kPushConstantBytes};
    const VkDescriptorSetLayout setLayout = setLayout_.get();
    const VkPipelineLayoutCreateInfo pipelineLayoutCI{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &setLayout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushRange,
    };
    pipelineLayout_ = vkw::create<vkw::PipelineLayout>(device, pipelineLayoutCI, vkCreatePipelineLayout);

    std::vector<VkDescriptorPoolSize> poolSizes{{
        {.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = sampledCap_},
        {.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = samplerCap_},
        {.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = storageCap_},
    }};
    if (accelerationBinding_) {
        poolSizes.push_back(
            {.type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = kFramesInFlight});
    }
    const VkDescriptorPoolCreateInfo poolCI{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
        .maxSets = 1,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data(),
    };
    pool_ = vkw::create<vkw::DescriptorPool>(device, poolCI, vkCreateDescriptorPool);
    const VkDescriptorSetAllocateInfo allocInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool_.get(),
        .descriptorSetCount = 1,
        .pSetLayouts = &setLayout,
    };
    chk(vkAllocateDescriptorSets(device, &allocInfo, &set_));

    writeSampled(0, fallback_.view.get());
}

void Bindless::writeSampled(uint32_t slot, VkImageView view) {
    const VkDescriptorImageInfo info{.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set_,
        .dstBinding = 0,
        .dstArrayElement = slot,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &info,
    };
    vkUpdateDescriptorSets(ctx_->device.get(), 1, &write, 0, nullptr);
}

auto Bindless::addSampled(VkImageView view) -> std::optional<uint32_t> {
    const auto slot = sampled_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of sampled image slots ({})", sampledCap_);
        return std::nullopt;
    }
    writeSampled(*slot, view);
    return slot;
}

auto Bindless::addStorage(VkImageView view) -> std::optional<uint32_t> {
    const auto slot = storage_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of storage image slots ({})", storageCap_);
        return std::nullopt;
    }
    const VkDescriptorImageInfo info{.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set_,
        .dstBinding = 2,
        .dstArrayElement = *slot,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .pImageInfo = &info,
    };
    vkUpdateDescriptorSets(ctx_->device.get(), 1, &write, 0, nullptr);
    return slot;
}

auto Bindless::addSampler(VkSampler sampler) -> uint32_t {
    const auto slot = samplers_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of sampler slots ({}), using slot 0", samplerCap_);
        return 0;
    }
    const VkDescriptorImageInfo info{.sampler = sampler};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set_,
        .dstBinding = 1,
        .dstArrayElement = *slot,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .pImageInfo = &info,
    };
    vkUpdateDescriptorSets(ctx_->device.get(), 1, &write, 0, nullptr);
    return *slot;
}

void Bindless::setTlas(const uint32_t slot, VkAccelerationStructureKHR tlas) {
    if (!accelerationBinding_) {
        return;
    }
    const VkWriteDescriptorSetAccelerationStructureKHR asInfo{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1,
        .pAccelerationStructures = &tlas,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = &asInfo,
        .dstSet = set_,
        .dstBinding = 3,
        .dstArrayElement = slot % kFramesInFlight,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
    };
    vkUpdateDescriptorSets(ctx_->device.get(), 1, &write, 0, nullptr);
}

void Bindless::remove(uint32_t sampledIdx) {
    if (sampledIdx != 0 && sampled_.isActive(sampledIdx)) {
        writeSampled(sampledIdx, fallback_.view.get());
    }
    sampled_.retire(sampledIdx, currentFrame_);  // slot 0 / invalid / already retired: ignored
}

void Bindless::removeStorage(uint32_t storageIdx) {
    storage_.retire(storageIdx, currentFrame_);
}

void Bindless::recycle(const std::vector<uint32_t>& slots) {
    for (const uint32_t slot : slots) {
        writeSampled(slot, fallback_.view.get());
    }
}

void Bindless::advanceFrame(uint64_t frame) {
    currentFrame_ = std::max(currentFrame_, frame);
    recycle(sampled_.collect(currentFrame_, kRetireDelay));
    (void)storage_.collect(currentFrame_, kRetireDelay);
}

void Bindless::flushRetired() {
    recycle(sampled_.collectAll());
    (void)storage_.collectAll();
}
