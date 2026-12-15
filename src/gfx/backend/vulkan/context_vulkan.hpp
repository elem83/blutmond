#pragma once

#include "gfx/context.hpp"
#include "vkwrapper.hpp"

#include <memory>
#include <string>
#include <vector>
#include <volk.h>

namespace gfx {

struct DebugState {
    bool strict = false;
};

struct VulkanContextImpl {
    std::unique_ptr<DebugState> debugState;
    vkw::Instance instance;
    vkw::DebugMessenger messenger;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    vkw::Device device;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    vkw::VmaAllocatorHandle vma;
    VkPhysicalDeviceProperties2 props{};
    VkPhysicalDeviceAccelerationStructurePropertiesKHR asProps{};
    Caps features{};
    bool headless = false;
};

struct VulkanAdopted {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
};

auto vulkanImpl(const Context& ctx) -> VulkanContextImpl&;
auto vkDevice(const Context& ctx) -> VkDevice;
auto vkInstance(const Context& ctx) -> VkInstance;
auto vkQueue(const Context& ctx) -> VkQueue;
auto makeAdopted(VkInstance instance, VkPhysicalDevice phys, VkDevice device, VkQueue queue,
                 uint32_t queueFamily) -> std::shared_ptr<void>;
auto checkFeatures(VkPhysicalDevice phys, bool needSwapchain) -> std::vector<std::string>;

}
