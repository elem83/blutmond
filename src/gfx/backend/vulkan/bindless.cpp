#include "gfx/bindless.hpp"

#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/mapping.hpp"
#include "vkwrapper.hpp"

#include <volk.h>

#include <cstdlib>

#include <algorithm>
#include <array>
#include <print>

using vkw::chk;

namespace {

struct Limits {
    uint32_t sampled;
    uint32_t samplers;
    uint32_t storage;
};

auto clampedLimits(const gfx::Context& ctx) -> Limits {
    VkPhysicalDeviceVulkan12Properties v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceProperties2 props{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &v12};
    vkGetPhysicalDeviceProperties2(gfx::vulkanImpl(ctx).phys, &props);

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
                 "descriptorBindingStorageBufferUpdateAfterBind, "
                 "descriptorBindingUpdateUnusedWhilePending). Enable allRequiredFeatures() at vkCreateDevice.",
                 what, static_cast<int>(result));
    std::exit(static_cast<int>(result));
}

}  // namespace

Bindless::Bindless(const gfx::Context& ctx, UploadContext& upload)
    : Bindless(ctx, upload, [&ctx] {
          const auto l = clampedLimits(ctx);
          return Limits{.sampled = l.sampled, .samplers = l.samplers, .storage = l.storage};
      }()) {}

struct Bindless::Impl {
    vkw::DescriptorSetLayout setLayout;
    vkw::PipelineLayout pipelineLayout;
    vkw::DescriptorPool pool;
    VkDescriptorSet set = VK_NULL_HANDLE;
};

Bindless::~Bindless() = default;

Bindless::Bindless(const gfx::Context& ctx, UploadContext& upload, Limits caps)
    : impl_(std::make_unique<Impl>()),
      ctx_(&ctx),
      sampledCap_(caps.sampled),
      samplerCap_(caps.samplers),
      storageCap_(caps.storage),
      sampled_(sampledCap_, 1),  // slot 0 = white fallback
      samplers_(samplerCap_),
      storage_(storageCap_) {
    for (const uint32_t cap : kBufferHeapCaps) {
        heapBuffers_.emplace_back(cap);
    }
    const VkDevice device = gfx::vulkanImpl(ctx).device.get();
    chk(gfx::vulkanImpl(ctx).props.properties.limits.maxPushConstantsSize >= kPushConstantBytes);

    // 1x1 white fallback texture (sampled slot 0).
    fallback_ = createImage(ctx, {.format = gfx::Format::R8G8B8A8Unorm,
                                  .extent = {.width = 1, .height = 1, .depth = 1},
                                  .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst});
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
                            .descriptorCount = gfx::kFramesInFlight,
                            .stageFlags = kStages});
        flags.push_back(kBindingFlags);
    }
    for (uint32_t i = 0; i < static_cast<uint32_t>(BufferHeapKind::Count); ++i) {
        bindings.push_back({.binding = kBufferHeapBindingBase + i,
                            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            .descriptorCount = kBufferHeapCaps[i],
                            .stageFlags = kStages});
        flags.push_back(kBindingFlags);
    }
    bindings.push_back({.binding = kSampledCubeBinding,
                        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                        .descriptorCount = kMaxSampledCube,
                        .stageFlags = kStages});
    flags.push_back(kBindingFlags);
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
    impl_->setLayout = vkw::DescriptorSetLayout{setLayoutRaw, vkw::DescriptorSetLayoutDeleter{.device = device}};

    const VkPushConstantRange pushRange{.stageFlags = VK_SHADER_STAGE_ALL, .offset = 0, .size = kPushConstantBytes};
    const VkDescriptorSetLayout setLayout = impl_->setLayout.get();
    const VkPipelineLayoutCreateInfo pipelineLayoutCI{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &setLayout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushRange,
    };
    impl_->pipelineLayout = vkw::create<vkw::PipelineLayout>(device, pipelineLayoutCI, vkCreatePipelineLayout);

    std::vector<VkDescriptorPoolSize> poolSizes{{
        {.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = sampledCap_},
        {.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = samplerCap_},
        {.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = storageCap_},
    }};
    if (accelerationBinding_) {
        poolSizes.push_back(
            {.type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = gfx::kFramesInFlight});
    }
    for (uint32_t i = 0; i < static_cast<uint32_t>(BufferHeapKind::Count); ++i) {
        poolSizes.push_back({.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = kBufferHeapCaps[i]});
    }
    poolSizes.push_back({.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = kMaxSampledCube});
    const VkDescriptorPoolCreateInfo poolCI{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
        .maxSets = 1,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data(),
    };
    impl_->pool = vkw::create<vkw::DescriptorPool>(device, poolCI, vkCreateDescriptorPool);
    const VkDescriptorSetAllocateInfo allocInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = impl_->pool.get(),
        .descriptorSetCount = 1,
        .pSetLayouts = &setLayout,
    };
    chk(vkAllocateDescriptorSets(device, &allocInfo, &impl_->set));

    writeSampled(0, fallback_.view);
}

void Bindless::writeSampled(uint32_t slot, const gfx::ImageView& view) {
    const VkDescriptorImageInfo info{.imageView = gfx::backend::vulkan::vkImageView(view),
                                   .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = impl_->set,
        .dstBinding = 0,
        .dstArrayElement = slot,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &info,
    };
    vkUpdateDescriptorSets(gfx::vulkanImpl(*ctx_).device.get(), 1, &write, 0, nullptr);
}

auto Bindless::addSampled(const gfx::ImageView& view) -> std::optional<uint32_t> {
    const auto slot = sampled_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of sampled image slots ({})", sampledCap_);
        return std::nullopt;
    }
    writeSampled(*slot, view);
    return slot;
}

void Bindless::writeSampledCube(uint32_t slot, const gfx::ImageView& view) {
    const VkDescriptorImageInfo info{.imageView = gfx::backend::vulkan::vkImageView(view),
                                   .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = impl_->set,
        .dstBinding = kSampledCubeBinding,
        .dstArrayElement = slot,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &info,
    };
    vkUpdateDescriptorSets(gfx::vulkanImpl(*ctx_).device.get(), 1, &write, 0, nullptr);
}

auto Bindless::addSampledCube(const gfx::ImageView& view) -> std::optional<uint32_t> {
    const auto slot = sampledCube_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of sampled cube slots ({})", kMaxSampledCube);
        return std::nullopt;
    }
    writeSampledCube(*slot, view);
    return slot;
}

auto Bindless::addStorage(const gfx::ImageView& view) -> std::optional<uint32_t> {
    const auto slot = storage_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of storage image slots ({})", storageCap_);
        return std::nullopt;
    }
    const VkDescriptorImageInfo info{.imageView = gfx::backend::vulkan::vkImageView(view),
                                   .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = impl_->set,
        .dstBinding = 2,
        .dstArrayElement = *slot,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .pImageInfo = &info,
    };
    vkUpdateDescriptorSets(gfx::vulkanImpl(*ctx_).device.get(), 1, &write, 0, nullptr);
    return slot;
}

auto Bindless::addSampler(const gfx::Sampler& sampler) -> uint32_t {
    const auto slot = samplers_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of sampler slots ({}), using slot 0", samplerCap_);
        return 0;
    }
    const VkDescriptorImageInfo info{.sampler = gfx::backend::vulkan::vkSampler(sampler)};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = impl_->set,
        .dstBinding = 1,
        .dstArrayElement = *slot,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .pImageInfo = &info,
    };
    vkUpdateDescriptorSets(gfx::vulkanImpl(*ctx_).device.get(), 1, &write, 0, nullptr);
    return *slot;
}

auto Bindless::addHeapBuffer(const BufferHeapKind kind, const gfx::Buffer& buffer,
                             const uint64_t byteOffset) -> std::optional<uint32_t> {
    const uint32_t kindIndex = static_cast<uint32_t>(kind);
    const auto slot = heapBuffers_[kindIndex].alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of buffer heap slots kind {} ({})", kindIndex, kBufferHeapCaps[kindIndex]);
        return std::nullopt;
    }
    const VkDescriptorBufferInfo info{
        .buffer = gfx::backend::vulkan::vkBuffer(buffer),
        .offset = byteOffset,
        .range = buffer.size > byteOffset ? buffer.size - byteOffset : VK_WHOLE_SIZE};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = impl_->set,
        .dstBinding = kBufferHeapBindingBase + kindIndex,
        .dstArrayElement = *slot,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pImageInfo = nullptr,
        .pBufferInfo = &info,
    };
    vkUpdateDescriptorSets(gfx::vulkanImpl(*ctx_).device.get(), 1, &write, 0, nullptr);
    return slot;
}

void Bindless::removeHeapBuffer(const BufferHeapKind kind, const uint32_t slot) {
    heapBuffers_[static_cast<uint32_t>(kind)].retire(slot, currentFrame_);
}

void Bindless::setTlas(const uint32_t slot, const gfx::AccelerationStructure& tlasValue) {
    if (!accelerationBinding_) {
        return;
    }
    const VkAccelerationStructureKHR tlas = gfx::backend::vulkan::vkAccelerationStructure(tlasValue);
    const VkWriteDescriptorSetAccelerationStructureKHR asInfo{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1,
        .pAccelerationStructures = &tlas,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = &asInfo,
        .dstSet = impl_->set,
        .dstBinding = 3,
        .dstArrayElement = slot % gfx::kFramesInFlight,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
    };
    vkUpdateDescriptorSets(gfx::vulkanImpl(*ctx_).device.get(), 1, &write, 0, nullptr);
}

void Bindless::remove(uint32_t sampledIdx) {
    if (sampledIdx != 0 && sampled_.isActive(sampledIdx)) {
        writeSampled(sampledIdx, fallback_.view);
    }
    sampled_.retire(sampledIdx, currentFrame_);  // slot 0 / invalid / already retired: ignored
}

void Bindless::removeCube(uint32_t cubeIdx) {
    sampledCube_.retire(cubeIdx, currentFrame_);
}

void Bindless::removeStorage(uint32_t storageIdx) {
    storage_.retire(storageIdx, currentFrame_);
}

void Bindless::recycle(const std::vector<uint32_t>& slots) {
    for (const uint32_t slot : slots) {
        writeSampled(slot, fallback_.view);
    }
}

void Bindless::advanceFrame(uint64_t frame) {
    currentFrame_ = std::max(currentFrame_, frame);
    recycle(sampled_.collect(currentFrame_, kRetireDelay));
    (void)sampledCube_.collect(currentFrame_, kRetireDelay);
    (void)storage_.collect(currentFrame_, kRetireDelay);
    for (auto& allocator : heapBuffers_) {
        (void)allocator.collect(currentFrame_, kRetireDelay);
    }
}

void Bindless::flushRetired() {
    recycle(sampled_.collectAll());
    (void)sampledCube_.collectAll();
    (void)storage_.collectAll();
    for (auto& allocator : heapBuffers_) {
        (void)allocator.collectAll();
    }
}


namespace gfx::backend::vulkan {

auto vkBindlessSet(const Bindless& bindless) -> void* {
    return reinterpret_cast<void*>(bindless.impl_->set);
}

auto vkBindlessLayout(const Bindless& bindless) -> void* {
    return reinterpret_cast<void*>(bindless.impl_->pipelineLayout.get());
}

}
