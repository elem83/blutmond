#pragma once

#include <cstdint>

#include "vkwrapper.hpp"

#include <memory>
#include <string>
#include <vector>
#include <volk.h>

struct GLFWwindow;

struct FeatureSet {
    // Vulkan 1.0
    bool samplerAnisotropy = false;
    bool shaderInt64 = false;  // implied by shaderBufferInt64Atomics / device pointers in shaders
    bool geometryShader = false;
    bool independentBlend = false;
    // Vulkan 1.1
    bool shaderDrawParameters = false;
    // Vulkan 1.2
    bool bufferDeviceAddress = false;
    bool shaderBufferInt64Atomics = false;
    bool scalarBlockLayout = false;  // shaders are compiled with -fvk-use-scalar-layout
    bool runtimeDescriptorArray = false;
    bool descriptorBindingPartiallyBound = false;
    bool descriptorBindingSampledImageUpdateAfterBind = false;
    bool descriptorBindingStorageImageUpdateAfterBind = false;
    bool descriptorBindingUpdateUnusedWhilePending = false;
    bool shaderSampledImageArrayNonUniformIndexing = false;
    bool shaderStorageImageArrayNonUniformIndexing = false;
    // Vulkan 1.3
    bool dynamicRendering = false;
    bool synchronization2 = false;
    bool subgroupSizeControl = false;
    bool computeFullSubgroups = false;
    bool shaderDemoteToHelperInvocation = false;
    // VkPhysicalDeviceSubgroupSizeControlProperties: which sizes a pipeline may require.
    // Property values, not feature bits: only the bits above are affected by fromSet().
    uint32_t minSubgroupSize = 64;
    uint32_t maxSubgroupSize = 64;
    VkShaderStageFlags requiredSubgroupSizeStages = 0;
    // VK_EXT_mesh_shader
    bool meshShader = false;
    bool taskShader = false;
    // VK_KHR_ray_query / VK_KHR_acceleration_structure
    bool rayQuery = false;
    bool accelerationStructure = false;
    bool descriptorBindingAccelerationStructureUpdateAfterBind = false;  // TLAS binding of the bindless set
    // VK_EXT_shader_image_atomic_int64 (optional)
    bool shaderImageInt64Atomics = false;
};

auto missingFeatures(const FeatureSet& features) -> std::vector<std::string>;
// A FeatureSet with every required feature true and the optional ones false. Pure.
auto allRequiredFeatures() -> FeatureSet;
auto checkFeatures(VkPhysicalDevice phys, bool needSwapchain = true) -> std::vector<std::string>;

// State shared with the validation callback; heap allocated so its address is stable across moves.
struct DebugState {
    bool strict = false;
};

struct Context {
    std::unique_ptr<DebugState> debugState;  // must outlive `messenger`
    vkw::Instance instance;
    vkw::DebugMessenger messenger;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    vkw::Device device;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    vkw::VmaAllocatorHandle vma;
    VkPhysicalDeviceProperties2 props{};
    VkPhysicalDeviceAccelerationStructurePropertiesKHR asProps{};
    FeatureSet features{};
    bool headless = false;

    // Whether a compute pipeline may be created with this exact required subgroup size. Asking for a
    // size outside the device's range is undefined behaviour: RADV accepts the request and ACO then
    // emits wave32 instructions its gfx9 assembler cannot encode ("Unsupported opcode:
    // s_and_saveexec_b32") and aborts the process. Every requiredSubgroupSize request goes through here.
    [[nodiscard]] auto supportsSubgroupSize(uint32_t size) const -> bool {
        return features.subgroupSizeControl && size >= features.minSubgroupSize &&
               size <= features.maxSubgroupSize &&
               (features.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    }
};

// Context creation options; deliberately free of app/CLI types.
struct ContextConfig {
    bool validationStrict = false;
    bool headless = false;
    bool needSwapchain = false;  // false: the host presents, so VK_KHR_swapchain is not required

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    bool disableRayTracing = false;
};

auto createContext(const ContextConfig& config, GLFWwindow* windowOrNull) -> Context;
