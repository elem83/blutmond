#include "gfx/context.hpp"

#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/mapping.hpp"

#include <cstdlib>

#include "gfx/backend/vulkan/device_creation.hpp"

#include <GLFW/glfw3.h>
#include <algorithm>
#include <array>
#include <format>
#include <memory>
#include <print>
#include <string_view>
#include <utility>
#include <vector>
#include <volk.h>

namespace gfx {

namespace {

#ifdef BLUTMOND_VALIDATION
constexpr bool kValidation = true;
#else
constexpr bool kValidation = false;
#endif

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

constexpr std::array<const char*, 3> kRayTracingExtensions{
    VK_KHR_RAY_QUERY_EXTENSION_NAME,
    VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
    VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
};
constexpr const char* kOptionalImageAtomicExt = VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME;

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        std::println(stderr, "validation: {}", data->pMessage);
        const auto* state = static_cast<const DebugState*>(user);
        if (state != nullptr && state->strict) {
            std::println(stderr, "--validation-strict: aborting on first warning/error");
            std::abort();
        }
    }
    return VK_FALSE;
}

// The pNext chain used both to query and to enable features. Self-referential, hence immovable.
struct FeatureChain {
    VkPhysicalDeviceFeatures2 f2{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features v11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features v13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceMeshShaderFeaturesEXT mesh{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceRayQueryFeaturesKHR rayQuery{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT imageAtomic{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR computeDerivatives{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperativeMatrix{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
    VkPhysicalDeviceShaderFloat8FeaturesEXT float8{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
#endif

    FeatureChain() = default;
    FeatureChain(const FeatureChain&) = delete;
    auto operator=(const FeatureChain&) -> FeatureChain& = delete;

    void link(bool haveMesh, bool haveRayQuery, bool haveAs, bool haveImageAtomic, bool haveComputeDerivatives = false,
              bool haveCooperativeMatrix = false, bool haveFloat8 = false) {
        void** tail = &f2.pNext;
        auto append = [&tail](auto& s) {
            *tail = &s;
            tail = &s.pNext;
        };
        append(v11);
        append(v12);
        append(v13);
        if (haveMesh) {
            append(mesh);
        }
        if (haveRayQuery) {
            append(rayQuery);
        }
        if (haveAs) {
            append(as);
        }
        if (haveImageAtomic) {
            append(imageAtomic);
        }
        if (haveComputeDerivatives) {
            append(computeDerivatives);
        }
        if (haveCooperativeMatrix) {
            append(cooperativeMatrix);
        }
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
        if (haveFloat8) {
            append(float8);
        }
#else
        (void)haveFloat8;
#endif
    }

    auto toSet() const -> Caps {
        Caps s;
        s.samplerAnisotropy = f2.features.samplerAnisotropy != VK_FALSE;
        s.shaderInt64 = f2.features.shaderInt64 != VK_FALSE;
        s.geometryShader = f2.features.geometryShader != VK_FALSE;
        s.independentBlend = f2.features.independentBlend != VK_FALSE;
        s.shaderDrawParameters = v11.shaderDrawParameters != VK_FALSE;
        s.bufferDeviceAddress = v12.bufferDeviceAddress != VK_FALSE;
        s.shaderBufferInt64Atomics = v12.shaderBufferInt64Atomics != VK_FALSE;
        s.scalarBlockLayout = v12.scalarBlockLayout != VK_FALSE;
        s.runtimeDescriptorArray = v12.runtimeDescriptorArray != VK_FALSE;
        s.descriptorBindingPartiallyBound = v12.descriptorBindingPartiallyBound != VK_FALSE;
        s.descriptorBindingSampledImageUpdateAfterBind = v12.descriptorBindingSampledImageUpdateAfterBind != VK_FALSE;
        s.descriptorBindingStorageImageUpdateAfterBind = v12.descriptorBindingStorageImageUpdateAfterBind != VK_FALSE;
        s.descriptorBindingStorageBufferUpdateAfterBind =
            v12.descriptorBindingStorageBufferUpdateAfterBind != VK_FALSE;
        s.descriptorBindingUpdateUnusedWhilePending = v12.descriptorBindingUpdateUnusedWhilePending != VK_FALSE;
        s.fragmentStoresAndAtomics = f2.features.fragmentStoresAndAtomics != VK_FALSE;
        s.shaderSampledImageArrayNonUniformIndexing = v12.shaderSampledImageArrayNonUniformIndexing != VK_FALSE;
        s.shaderStorageImageArrayNonUniformIndexing = v12.shaderStorageImageArrayNonUniformIndexing != VK_FALSE;
        s.shaderStorageBufferArrayNonUniformIndexing = v12.shaderStorageBufferArrayNonUniformIndexing != VK_FALSE;
        s.dynamicRendering = v13.dynamicRendering != VK_FALSE;
        s.synchronization2 = v13.synchronization2 != VK_FALSE;
        s.subgroupSizeControl = v13.subgroupSizeControl != VK_FALSE;
        s.computeFullSubgroups = v13.computeFullSubgroups != VK_FALSE;
        s.shaderDemoteToHelperInvocation = v13.shaderDemoteToHelperInvocation != VK_FALSE;
        s.meshShader = mesh.meshShader != VK_FALSE;
        s.taskShader = mesh.taskShader != VK_FALSE;
        s.rayQuery = rayQuery.rayQuery != VK_FALSE;
        s.accelerationStructure = as.accelerationStructure != VK_FALSE;
        s.descriptorBindingAccelerationStructureUpdateAfterBind =
            as.descriptorBindingAccelerationStructureUpdateAfterBind != VK_FALSE;
        s.shaderImageInt64Atomics = imageAtomic.shaderImageInt64Atomics != VK_FALSE;
        s.shaderFloat16 = v12.shaderFloat16 != VK_FALSE;
        s.shaderInt8 = v12.shaderInt8 != VK_FALSE;
        s.shaderInt16 = f2.features.shaderInt16 != VK_FALSE;
        s.storageBuffer16BitAccess = v11.storageBuffer16BitAccess != VK_FALSE;
        s.vulkanMemoryModel = v12.vulkanMemoryModel != VK_FALSE;
        s.vulkanMemoryModelDeviceScope = v12.vulkanMemoryModelDeviceScope != VK_FALSE;
        s.variablePointers = v11.variablePointers != VK_FALSE;
        s.variablePointersStorageBuffer = v11.variablePointersStorageBuffer != VK_FALSE;
        s.shaderStorageImageWriteWithoutFormat = f2.features.shaderStorageImageWriteWithoutFormat != VK_FALSE;
        s.shaderStorageImageExtendedFormats = f2.features.shaderStorageImageExtendedFormats != VK_FALSE;
        s.shaderIntegerDotProduct = v13.shaderIntegerDotProduct != VK_FALSE;
        s.computeDerivativeGroupLinear = computeDerivatives.computeDerivativeGroupLinear != VK_FALSE;
        s.cooperativeMatrix = cooperativeMatrix.cooperativeMatrix != VK_FALSE;
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
        s.shaderFloat8 = float8.shaderFloat8 != VK_FALSE;
        s.shaderFloat8CooperativeMatrix = float8.shaderFloat8CooperativeMatrix != VK_FALSE;
#endif
        return s;
    }

    void fromSet(const Caps& s) {
        auto b = [](bool v) { return v ? VK_TRUE : VK_FALSE; };
        f2.features.samplerAnisotropy = b(s.samplerAnisotropy);
        f2.features.shaderInt64 = b(s.shaderInt64);
        f2.features.geometryShader = b(s.geometryShader);
        f2.features.independentBlend = b(s.independentBlend);
        v11.shaderDrawParameters = b(s.shaderDrawParameters);
        v12.bufferDeviceAddress = b(s.bufferDeviceAddress);
        v12.shaderBufferInt64Atomics = b(s.shaderBufferInt64Atomics);
        v12.scalarBlockLayout = b(s.scalarBlockLayout);
        v12.runtimeDescriptorArray = b(s.runtimeDescriptorArray);
        v12.descriptorBindingPartiallyBound = b(s.descriptorBindingPartiallyBound);
        v12.descriptorBindingSampledImageUpdateAfterBind = b(s.descriptorBindingSampledImageUpdateAfterBind);
        v12.descriptorBindingStorageImageUpdateAfterBind = b(s.descriptorBindingStorageImageUpdateAfterBind);
        v12.descriptorBindingStorageBufferUpdateAfterBind = b(s.descriptorBindingStorageBufferUpdateAfterBind);
        v12.descriptorBindingUpdateUnusedWhilePending = b(s.descriptorBindingUpdateUnusedWhilePending);
        f2.features.fragmentStoresAndAtomics = b(s.fragmentStoresAndAtomics);
        v12.shaderSampledImageArrayNonUniformIndexing = b(s.shaderSampledImageArrayNonUniformIndexing);
        v12.shaderStorageImageArrayNonUniformIndexing = b(s.shaderStorageImageArrayNonUniformIndexing);
        v12.shaderStorageBufferArrayNonUniformIndexing = b(s.shaderStorageBufferArrayNonUniformIndexing);
        v13.dynamicRendering = b(s.dynamicRendering);
        v13.synchronization2 = b(s.synchronization2);
        v13.subgroupSizeControl = b(s.subgroupSizeControl);
        v13.computeFullSubgroups = b(s.computeFullSubgroups);
        v13.shaderDemoteToHelperInvocation = b(s.shaderDemoteToHelperInvocation);
        mesh.meshShader = b(s.meshShader);
        mesh.taskShader = b(s.taskShader);
        rayQuery.rayQuery = b(s.rayQuery);
        as.accelerationStructure = b(s.accelerationStructure);
        as.descriptorBindingAccelerationStructureUpdateAfterBind =
            b(s.descriptorBindingAccelerationStructureUpdateAfterBind);
        imageAtomic.shaderImageInt64Atomics = b(s.shaderImageInt64Atomics);
        v12.shaderFloat16 = b(s.shaderFloat16);
        v12.shaderInt8 = b(s.shaderInt8);
        f2.features.shaderInt16 = b(s.shaderInt16);
        v11.storageBuffer16BitAccess = b(s.storageBuffer16BitAccess);
        v12.vulkanMemoryModel = b(s.vulkanMemoryModel);
        v12.vulkanMemoryModelDeviceScope = b(s.vulkanMemoryModelDeviceScope);
        v11.variablePointers = b(s.variablePointers);
        v11.variablePointersStorageBuffer = b(s.variablePointersStorageBuffer);
        f2.features.shaderStorageImageWriteWithoutFormat = b(s.shaderStorageImageWriteWithoutFormat);
        f2.features.shaderStorageImageExtendedFormats = b(s.shaderStorageImageExtendedFormats);
        v13.shaderIntegerDotProduct = b(s.shaderIntegerDotProduct);
        computeDerivatives.computeDerivativeGroupLinear = b(s.computeDerivativeGroupLinear);
        cooperativeMatrix.cooperativeMatrix = b(s.cooperativeMatrix);
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
        float8.shaderFloat8 = b(s.shaderFloat8);
        float8.shaderFloat8CooperativeMatrix = b(s.shaderFloat8CooperativeMatrix);
#endif
    }
};

auto requiredDeviceExtensions(bool needSwapchain) -> std::vector<const char*> {
    std::vector<const char*> extensions;
    if (needSwapchain) {
        extensions.emplace_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }
    return extensions;
}

auto enumerateDeviceExtensions(VkPhysicalDevice phys) -> std::vector<std::string> {
    uint32_t count = 0;
    vkw::chk(vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, nullptr));
    std::vector<VkExtensionProperties> props(count);
    vkw::chk(vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, props.data()));
    std::vector<std::string> names;
    names.reserve(count);
    for (const auto& p : props) {
        names.emplace_back(&p.extensionName[0]);
    }
    return names;
}

auto hasName(const std::vector<std::string>& names, std::string_view n) -> bool {
    return std::ranges::find(names, n) != names.end();
}

}  // namespace

// Wave32 is what s_and_saveexec_b32 and friends need; gfx9 (Vega/Renoir/Polaris) cannot encode it.
auto wave32Available(const Caps& f) -> bool {
    return f.subgroupSizeControl && f.minSubgroupSize <= 32 && f.maxSubgroupSize >= 32 &&
           (f.requiredSubgroupSizeStages & Stage::ComputeShader) != Stage::None;
}

auto queryDeviceCaps(VkPhysicalDevice phys, bool needSwapchain, bool disableRayTracing) -> DeviceCaps {
    const auto exts = enumerateDeviceExtensions(phys);
    DeviceCaps caps;
    for (const char* e : requiredDeviceExtensions(needSwapchain)) {
        if (!hasName(exts, e)) {
            caps.missingExtensions.emplace_back(e);
        }
    }
    caps.hasMeshExt = hasName(exts, VK_EXT_MESH_SHADER_EXTENSION_NAME);
    caps.hasRayQueryExt = hasName(exts, VK_KHR_RAY_QUERY_EXTENSION_NAME);
    caps.hasAccelerationStructureExt = hasName(exts, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    caps.hasDeferredHostOperationsExt = hasName(exts, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    caps.imageAtomicExt = hasName(exts, kOptionalImageAtomicExt);
    caps.hasComputeDerivativesExt = hasName(exts, VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
    caps.hasCooperativeMatrixExt = hasName(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
    caps.hasFloat8Ext = hasName(exts, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
#endif

    FeatureChain chain;
    chain.link(caps.hasMeshExt, caps.hasRayQueryExt, caps.hasAccelerationStructureExt, caps.imageAtomicExt,
               caps.hasComputeDerivativesExt, caps.hasCooperativeMatrixExt, caps.hasFloat8Ext);
    vkGetPhysicalDeviceFeatures2(phys, &chain.f2);
    caps.features = chain.toSet();

    // Propagate the subgroup size range: properties, so read separately from the feature chain.
    VkPhysicalDeviceSubgroupSizeControlProperties subgroupProps{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceProperties2 props{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(phys, &props);
    caps.features.minSubgroupSize = subgroupProps.minSubgroupSize;
    caps.features.maxSubgroupSize = subgroupProps.maxSubgroupSize;
    caps.features.requiredSubgroupSizeStages =
        (subgroupProps.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 ? Stage::ComputeShader : Stage::None;
    caps.meshSupported = caps.hasMeshExt && caps.features.meshShader;
    caps.rayTracingSupported = caps.hasRayQueryExt && caps.hasAccelerationStructureExt &&
                               caps.hasDeferredHostOperationsExt && caps.features.rayQuery &&
                               caps.features.accelerationStructure &&
                               caps.features.descriptorBindingAccelerationStructureUpdateAfterBind;
    const bool hasFsr4Base = caps.features.shaderFloat16 && caps.features.shaderInt8 &&
                             caps.features.shaderIntegerDotProduct &&
                             caps.features.shaderStorageImageWriteWithoutFormat &&
                             caps.features.shaderStorageImageExtendedFormats &&
                             caps.features.computeDerivativeGroupLinear &&
                             wave32Available(caps.features);
    caps.fsr4Supported = hasFsr4Base;
    caps.features.fsr4Supported = hasFsr4Base;
    if (disableRayTracing) {
        caps.rayTracingSupported = false;
        caps.features.rayQuery = false;
        caps.features.accelerationStructure = false;
        caps.features.descriptorBindingAccelerationStructureUpdateAfterBind = false;
    }
    return caps;
}

auto createDeviceFromCaps(VkPhysicalDevice phys, uint32_t queueFamily, const DeviceCaps& caps, bool needSwapchain)
    -> EnabledDevice {
    std::vector<const char*> deviceExtensions = requiredDeviceExtensions(needSwapchain);
    if (caps.meshSupported) {
        deviceExtensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
    }
    if (caps.rayTracingSupported) {
        deviceExtensions.insert(deviceExtensions.end(), kRayTracingExtensions.begin(), kRayTracingExtensions.end());
    }
    if (caps.imageAtomicExt) {
        deviceExtensions.push_back(kOptionalImageAtomicExt);
    }
    if (caps.hasComputeDerivativesExt) {
        deviceExtensions.push_back(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
    }
    if (caps.hasCooperativeMatrixExt) {
        deviceExtensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
#ifdef VK_EXT_SHADER_FLOAT8_EXTENSION_NAME
    if (caps.hasFloat8Ext) {
        deviceExtensions.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
    }
#endif

    FeatureChain enabled;
    enabled.link(caps.meshSupported, caps.rayTracingSupported, caps.rayTracingSupported, caps.imageAtomicExt,
                 caps.hasComputeDerivativesExt, caps.hasCooperativeMatrixExt, caps.hasFloat8Ext);
    enabled.fromSet(caps.features);
    Caps features = caps.features;
    if (!caps.meshSupported) {
        features.meshShader = false;
        features.taskShader = false;
    }
    if (!caps.rayTracingSupported) {
        features.rayQuery = false;
        features.accelerationStructure = false;
        features.descriptorBindingAccelerationStructureUpdateAfterBind = false;
    }

    const float priority = 1.0F;
    const VkDeviceQueueCreateInfo queueCI{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = queueFamily,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    const VkDeviceCreateInfo deviceCI{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &enabled.f2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queueCI,
        .enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size()),
        .ppEnabledExtensionNames = deviceExtensions.data(),
    };
    VkDevice raw = VK_NULL_HANDLE;
    vkw::chk(vkCreateDevice(phys, &deviceCI, nullptr, &raw));
    return EnabledDevice{.device = vkw::Device{raw}, .features = features};
}

namespace {

auto hasInstanceExtension(const std::vector<VkExtensionProperties>& exts, std::string_view name) -> bool {
    return std::ranges::any_of(
        exts, [&](const VkExtensionProperties& e) { return std::string_view{&e.extensionName[0]} == name; });
}

auto enumerateInstanceExtensions(const char* layer) -> std::vector<VkExtensionProperties> {
    uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(layer, &count, nullptr) != VK_SUCCESS) {
        return {};
    }
    std::vector<VkExtensionProperties> props(count);
    if (vkEnumerateInstanceExtensionProperties(layer, &count, props.data()) != VK_SUCCESS) {
        return {};
    }
    return props;
}

[[noreturn]] void fatal(std::string_view msg) {
    std::println(stderr, "{}", msg);
    std::exit(1);
}

}  // namespace

auto findQueueFamily(VkInstance instance, VkPhysicalDevice phys, bool needPresent) -> int64_t {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, families.data());
    constexpr VkQueueFlags kWanted = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    for (uint32_t i = 0; i < count; ++i) {
        if ((families[i].queueFlags & kWanted) != kWanted) {
            continue;
        }
        if (needPresent && glfwGetPhysicalDevicePresentationSupport(instance, phys, i) == GLFW_FALSE) {
            continue;
        }
        return i;
    }
    return -1;
}

auto allRequiredFeatures() -> Caps {
    Caps s;
    s.samplerAnisotropy = true;
    s.shaderInt64 = true;
    s.geometryShader = true;
    s.shaderDrawParameters = true;
    s.bufferDeviceAddress = true;
    s.shaderBufferInt64Atomics = true;
    s.scalarBlockLayout = true;
    s.runtimeDescriptorArray = true;
    s.descriptorBindingPartiallyBound = true;
    s.descriptorBindingSampledImageUpdateAfterBind = true;
    s.descriptorBindingStorageImageUpdateAfterBind = true;
    s.descriptorBindingStorageBufferUpdateAfterBind = true;
    s.descriptorBindingUpdateUnusedWhilePending = true;
    s.fragmentStoresAndAtomics = true;
    s.shaderSampledImageArrayNonUniformIndexing = true;
    s.shaderStorageImageArrayNonUniformIndexing = true;
    s.shaderStorageBufferArrayNonUniformIndexing = true;
    s.dynamicRendering = true;
    s.synchronization2 = true;
    s.subgroupSizeControl = true;
    s.computeFullSubgroups = true;
    s.shaderDemoteToHelperInvocation = true;
    return s;
}

auto missingFeatures(const Caps& f) -> std::vector<std::string> {
    std::vector<std::string> missing;
    auto need = [&missing](bool have, const char* name) {
        if (!have) {
            missing.emplace_back(name);
        }
    };
    need(f.samplerAnisotropy, "samplerAnisotropy");
    need(f.shaderInt64, "shaderInt64");
    need(f.shaderDrawParameters, "shaderDrawParameters");
    need(f.bufferDeviceAddress, "bufferDeviceAddress");
    need(f.scalarBlockLayout, "scalarBlockLayout");
    need(f.runtimeDescriptorArray, "runtimeDescriptorArray");
    need(f.descriptorBindingPartiallyBound, "descriptorBindingPartiallyBound");
    need(f.descriptorBindingSampledImageUpdateAfterBind, "descriptorBindingSampledImageUpdateAfterBind");
    need(f.descriptorBindingStorageImageUpdateAfterBind, "descriptorBindingStorageImageUpdateAfterBind");
    need(f.descriptorBindingStorageBufferUpdateAfterBind, "descriptorBindingStorageBufferUpdateAfterBind");
    need(f.descriptorBindingUpdateUnusedWhilePending, "descriptorBindingUpdateUnusedWhilePending");
    need(f.fragmentStoresAndAtomics, "fragmentStoresAndAtomics");
    need(f.shaderSampledImageArrayNonUniformIndexing, "shaderSampledImageArrayNonUniformIndexing");
    need(f.shaderStorageImageArrayNonUniformIndexing, "shaderStorageImageArrayNonUniformIndexing");
    need(f.shaderStorageBufferArrayNonUniformIndexing, "shaderStorageBufferArrayNonUniformIndexing");
    need(f.dynamicRendering, "dynamicRendering");
    need(f.synchronization2, "synchronization2");
    need(f.subgroupSizeControl, "subgroupSizeControl");
    need(f.computeFullSubgroups, "computeFullSubgroups");
    need(f.shaderDemoteToHelperInvocation, "shaderDemoteToHelperInvocation");
    return missing;
}

auto checkFeatures(VkPhysicalDevice phys, const bool needSwapchain) -> std::vector<std::string> {
    const DeviceCaps caps = queryDeviceCaps(phys, needSwapchain);
    auto missing = missingFeatures(caps.features);
    missing.insert(missing.end(), caps.missingExtensions.begin(), caps.missingExtensions.end());
    return missing;
}

auto createOwnedContext(const ContextConfig& config, GLFWwindow* windowOrNull) -> Context {
    auto raw = std::make_shared<VulkanContextImpl>();
    VulkanContextImpl& ctx = *raw;
    ctx.headless = windowOrNull == nullptr;

    vkw::chk(volkInitialize() == VK_SUCCESS);

    if (const uint32_t apiVersion = volkGetInstanceVersion(); apiVersion < VK_API_VERSION_1_3) {
        fatal(std::format("Vulkan 1.3 required, loader reports {}.{}", VK_API_VERSION_MAJOR(apiVersion),
                          VK_API_VERSION_MINOR(apiVersion)));
    }

    const auto availableInstanceExts = enumerateInstanceExtensions(nullptr);

    std::vector<const char*> instanceExtensions;
    if (ctx.headless) {
        for (const char* e : {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME}) {
            if (!hasInstanceExtension(availableInstanceExts, e)) {
                fatal(std::format("--headless needs instance extension {}, which is not available", e));
            }
            instanceExtensions.push_back(e);
        }
    } else {
        uint32_t glfwCount = 0;
        const char** glfwExts = glfwGetRequiredInstanceExtensions(&glfwCount);
        if (glfwExts == nullptr) {
            fatal("GLFW could not determine the required Vulkan instance extensions");
        }
        instanceExtensions.assign(glfwExts, glfwExts + glfwCount);
    }

    std::vector<const char*> layers;
    bool syncValidation = false;
    if (config.validationStrict && !kValidation) {
        std::println(stderr, "warning: --validation-strict has no effect in a build without BLUTMOND_VALIDATION");
    }
    if (kValidation) {
        instanceExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        const auto layerExts = enumerateInstanceExtensions(kValidationLayer);
        uint32_t layerCount = 0;
        vkw::chk(vkEnumerateInstanceLayerProperties(&layerCount, nullptr));
        std::vector<VkLayerProperties> haveLayers(layerCount);
        vkw::chk(vkEnumerateInstanceLayerProperties(&layerCount, haveLayers.data()));
        const bool haveLayer = std::ranges::any_of(haveLayers, [](const VkLayerProperties& l) {
            return std::string_view{&l.layerName[0]} == kValidationLayer;
        });
        if (haveLayer) {
            layers.push_back(kValidationLayer);
            if (hasInstanceExtension(layerExts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)) {
                instanceExtensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
                syncValidation = true;
            } else {
                std::println(stderr, "warning: {} lacks {}; synchronization validation is disabled", kValidationLayer,
                             VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
            }
        } else if (config.validationStrict) {
            fatal(std::format("--validation-strict: layer {} is not installed", kValidationLayer));
        } else {
            std::println(stderr, "warning: layer {} not installed, running without validation", kValidationLayer);
        }
    }

    ctx.debugState = std::make_unique<DebugState>();
    ctx.debugState->strict = config.validationStrict;

    const VkDebugUtilsMessengerCreateInfoEXT debugInfo{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        .pfnUserCallback = debugCallback,
        .pUserData = ctx.debugState.get(),
    };
    const std::array<VkValidationFeatureEnableEXT, 1> enabledValidation{
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT};
    const VkValidationFeaturesEXT validationFeatures{
        .sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT,
        .pNext = &debugInfo,
        .enabledValidationFeatureCount = static_cast<uint32_t>(enabledValidation.size()),
        .pEnabledValidationFeatures = enabledValidation.data(),
    };

    VkInstanceCreateFlags instanceFlags = 0;
    if (hasInstanceExtension(availableInstanceExts, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        instanceExtensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        instanceFlags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }

    const VkApplicationInfo appInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "blutmond",
        .applicationVersion = VK_MAKE_VERSION(0, 0, 1),
        .pEngineName = "blutmond",
        .engineVersion = VK_MAKE_VERSION(0, 0, 1),
        .apiVersion = VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo instanceCI{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext = !kValidation ? nullptr
                              : (syncValidation ? static_cast<const void*>(&validationFeatures)
                                                : static_cast<const void*>(&debugInfo)),
        .flags = instanceFlags,
        .pApplicationInfo = &appInfo,
        .enabledLayerCount = static_cast<uint32_t>(layers.size()),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(instanceExtensions.size()),
        .ppEnabledExtensionNames = instanceExtensions.data(),
    };
    ctx.instance = vkw::create<vkw::Instance>(instanceCI, vkCreateInstance);
    volkLoadInstance(ctx.instance.get());

    if (kValidation) {
        ctx.messenger = vkw::create<vkw::DebugMessenger>(ctx.instance.get(), debugInfo, vkCreateDebugUtilsMessengerEXT);
    }

    uint32_t deviceCount = 0;
    vkw::chk(vkEnumeratePhysicalDevices(ctx.instance.get(), &deviceCount, nullptr));
    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkw::chk(vkEnumeratePhysicalDevices(ctx.instance.get(), &deviceCount, devices.data()));

    int64_t chosenFamily = -1;
    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    bool chosenDiscrete = false;
    for (VkPhysicalDevice d : devices) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.apiVersion < VK_API_VERSION_1_3) {
            continue;
        }
        const int64_t family = findQueueFamily(ctx.instance.get(), d, !ctx.headless);
        if (family < 0) {
            continue;
        }
        const bool discrete = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        if (chosen == VK_NULL_HANDLE || (discrete && !chosenDiscrete)) {
            chosen = d;
            chosenFamily = family;
            chosenDiscrete = discrete;
        }
    }
    if (chosen == VK_NULL_HANDLE) {
        fatal("no Vulkan 1.3 GPU with a graphics+compute queue (and presentation support) found");
    }
    ctx.phys = chosen;
    ctx.queueFamily = static_cast<uint32_t>(chosenFamily);

    const DeviceCaps caps = queryDeviceCaps(ctx.phys, config.needSwapchain, config.disableRayTracing);
    auto missing = missingFeatures(caps.features);
    for (const auto& m : missing) {
        std::println(stderr, "missing GPU feature: {}", m);
    }
    for (const auto& m : caps.missingExtensions) {
        std::println(stderr, "missing GPU extension: {}", m);
    }
    if (!missing.empty() || !caps.missingExtensions.empty()) {
        std::exit(1);
    }

    ctx.asProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    ctx.props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    if (caps.rayTracingSupported) {
        ctx.props.pNext = &ctx.asProps;
    }
    vkGetPhysicalDeviceProperties2(ctx.phys, &ctx.props);
    ctx.props.pNext = nullptr;
    ctx.asProps.pNext = nullptr;
    std::println("Selected device: {}", &ctx.props.properties.deviceName[0]);
    std::println("  subgroup size: {}-{}{}", caps.features.minSubgroupSize, caps.features.maxSubgroupSize,
                 wave32Available(caps.features) ? " (wave32 available)" : " (wave32 unavailable)");

    if (!caps.rayTracingSupported) {
        if (config.disableRayTracing) {
            std::println(stderr,
                         "warning: --no-rt: ray tracing disabled by request: probe GI uses Brixelizer SDF, "
                         "shadows use CSM, and reflections / glass refraction fall back to raster / SSR");
        } else {
            std::println(stderr,
                         "warning: ray tracing unavailable on this device: probe GI uses Brixelizer SDF, "
                         "shadows use CSM, and reflections / glass refraction fall back to raster / SSR");
        }
    }
    if (!caps.meshSupported) {
        std::println(stderr,
                     "warning: mesh shaders unavailable on this device: using the vertex-shader raster "
                     "fallback for visibility");
    }

    EnabledDevice created = createDeviceFromCaps(ctx.phys, ctx.queueFamily, caps, config.needSwapchain);
    ctx.device = std::move(created.device);
    ctx.features = created.features;
    // createDeviceFromCaps only round-trips the feature bits; the subgroup size range is a property.
    ctx.features.minSubgroupSize = caps.features.minSubgroupSize;
    ctx.features.maxSubgroupSize = caps.features.maxSubgroupSize;
    ctx.features.requiredSubgroupSizeStages = caps.features.requiredSubgroupSizeStages;
    volkLoadDevice(ctx.device.get());
    vkGetDeviceQueue(ctx.device.get(), ctx.queueFamily, 0, &ctx.queue);

    VmaAllocatorCreateInfo allocatorCI{
        .flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
        .physicalDevice = ctx.phys,
        .device = ctx.device.get(),
        .instance = ctx.instance.get(),
        .vulkanApiVersion = VK_API_VERSION_1_3,
    };
    VmaVulkanFunctions vkFunctions{};
    vkw::chk(vmaImportVulkanFunctionsFromVolk(&allocatorCI, &vkFunctions));
    allocatorCI.pVulkanFunctions = &vkFunctions;
    VmaAllocator allocator = VK_NULL_HANDLE;
    vkw::chk(vmaCreateAllocator(&allocatorCI, &allocator));
    ctx.vma = vkw::VmaAllocatorHandle{allocator};

    return Context{.impl = raw, .features = ctx.features, .headless = ctx.headless};
}

namespace {

auto probeDescriptorIndexing(VkDevice device) -> VkResult {
    const VkDescriptorSetLayoutBinding binding{
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_ALL,
    };
    constexpr VkDescriptorBindingFlags kBindingFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                                       VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                                       VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
    const VkDescriptorSetLayoutBindingFlagsCreateInfo flagsCI{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = 1,
        .pBindingFlags = &kBindingFlags,
    };
    const VkDescriptorSetLayoutCreateInfo layoutCI{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &flagsCI,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    const VkResult result = vkCreateDescriptorSetLayout(device, &layoutCI, nullptr, &layout);
    if (result == VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(device, layout, nullptr);
    }
    return result;
}

}  // namespace

auto adoptContext(const ContextConfig& config) -> Context {
    auto raw = std::make_shared<VulkanContextImpl>();
    VulkanContextImpl& ctx = *raw;
    const auto adopted = *std::static_pointer_cast<VulkanAdopted>(config.adopted);
    ctx.headless = config.headless;
    ctx.phys = adopted.phys;
    ctx.queueFamily = adopted.queueFamily;
    ctx.instance = vkw::Instance{adopted.instance, vkw::InstanceDeleter{.own = false}};
    ctx.device = vkw::Device{adopted.device, vkw::DeviceDeleter{.own = false}};

    vkw::chk(volkInitialize() == VK_SUCCESS);
    if (const uint32_t apiVersion = volkGetInstanceVersion(); apiVersion < VK_API_VERSION_1_3) {
        fatal(std::format("Vulkan 1.3 required, the adopted instance reports {}.{}", VK_API_VERSION_MAJOR(apiVersion),
                          VK_API_VERSION_MINOR(apiVersion)));
    }
    volkLoadInstance(adopted.instance);

    const auto missing = checkFeatures(adopted.phys, config.needSwapchain);
    for (const auto& m : missing) {
        std::println(stderr, "missing GPU feature or extension: {}", m);
    }
    if (!missing.empty()) {
        fatal("adopt: the adopted physical device does not have every feature blutmond requires");
    }

    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(adopted.phys, &familyCount, nullptr);
    if (adopted.queueFamily >= familyCount) {
        fatal(std::format("adopt: queue family {} does not exist on the adopted device ({} families)",
                          adopted.queueFamily, familyCount));
    }
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(adopted.phys, &familyCount, families.data());
    constexpr VkQueueFlags kWanted = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    if ((families[adopted.queueFamily].queueFlags & kWanted) != kWanted) {
        fatal(std::format("adopt: queue family {} lacks graphics + compute + transfer", adopted.queueFamily));
    }

    volkLoadDevice(ctx.device.get());
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(ctx.device.get(), adopted.queueFamily, 0, &queue);
    if (queue == VK_NULL_HANDLE) {
        fatal(
            std::format("adopt: vkGetDeviceQueue returned no queue for family {} (the host may have created the "
                        "device with queueCount 0 for it)",
                        adopted.queueFamily));
    }
    if (adopted.queue != VK_NULL_HANDLE && queue != adopted.queue) {
        fatal("adopt: config.queue is not the queue vkGetDeviceQueue returns for adopted.queueFamily");
    }
    ctx.queue = queue;

    VmaAllocatorCreateInfo allocatorCI{
        .flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
        .physicalDevice = ctx.phys,
        .device = ctx.device.get(),
        .instance = ctx.instance.get(),
        .vulkanApiVersion = VK_API_VERSION_1_3,
    };
    VmaVulkanFunctions vkFunctions{};
    vkw::chk(vmaImportVulkanFunctionsFromVolk(&allocatorCI, &vkFunctions));
    allocatorCI.pVulkanFunctions = &vkFunctions;
    VmaAllocator allocator = VK_NULL_HANDLE;
    vkw::chk(vmaCreateAllocator(&allocatorCI, &allocator));
    ctx.vma = vkw::VmaAllocatorHandle{allocator};

    if (const VkResult probed = probeDescriptorIndexing(ctx.device.get()); probed != VK_SUCCESS) {
        fatal(
            std::format("adopt: the adopted device was not created with the descriptor-indexing feature "
                        "group (runtimeDescriptorArray, descriptorBindingPartiallyBound, "
                        "descriptorBindingSampledImageUpdateAfterBind, "
                        "descriptorBindingStorageImageUpdateAfterBind, "
                        "descriptorBindingStorageBufferUpdateAfterBind, "
                        "descriptorBindingUpdateUnusedWhilePending); vkCreateDescriptorSetLayout returned "
                        "{}. Enable allRequiredFeatures() at vkCreateDevice.",
                        static_cast<int>(probed)));
    }

    ctx.debugState = std::make_unique<DebugState>();
    ctx.debugState->strict = config.validationStrict;
    if (config.validationStrict && !kValidation) {
        std::println(stderr, "warning: --validation-strict has no effect in a build without BLUTMOND_VALIDATION");
    }
    if ((kValidation || config.validationStrict) && vkCreateDebugUtilsMessengerEXT != nullptr) {
        const VkDebugUtilsMessengerCreateInfoEXT debugInfo{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            .messageSeverity =
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
            .pfnUserCallback = debugCallback,
            .pUserData = ctx.debugState.get(),
        };
        ctx.messenger = vkw::create<vkw::DebugMessenger>(ctx.instance.get(), debugInfo, vkCreateDebugUtilsMessengerEXT);
    } else if (config.validationStrict) {
        std::println(stderr, "warning: --validation-strict: the adopted instance did not enable {}",
                     VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    const DeviceCaps caps = queryDeviceCaps(ctx.phys, config.needSwapchain, config.disableRayTracing);
    ctx.features = caps.features;
    if (!caps.meshSupported) {
        ctx.features.meshShader = false;
        ctx.features.taskShader = false;
    }
    if (!caps.rayTracingSupported) {
        ctx.features.rayQuery = false;
        ctx.features.accelerationStructure = false;
        ctx.features.descriptorBindingAccelerationStructureUpdateAfterBind = false;
    }

    ctx.asProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    ctx.props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    if (caps.rayTracingSupported) {
        ctx.props.pNext = &ctx.asProps;
    }
    vkGetPhysicalDeviceProperties2(ctx.phys, &ctx.props);
    ctx.props.pNext = nullptr;
    ctx.asProps.pNext = nullptr;
    std::println("Adopted device: {}", &ctx.props.properties.deviceName[0]);

    if (!caps.rayTracingSupported) {
        if (config.disableRayTracing) {
            std::println(stderr,
                         "warning: --no-rt: ray tracing disabled by request: probe GI uses Brixelizer SDF, "
                         "shadows use CSM, and reflections / glass refraction fall back to raster / SSR");
        } else {
            std::println(stderr,
                         "warning: ray tracing unavailable on this device: probe GI uses Brixelizer SDF, "
                         "shadows use CSM, and reflections / glass refraction fall back to raster / SSR");
        }
    }
    if (!caps.meshSupported) {
        std::println(stderr,
                     "warning: mesh shaders unavailable on this device: using the vertex-shader raster "
                     "fallback for visibility");
    }

    return Context{.impl = raw, .features = ctx.features, .headless = ctx.headless};
}

auto createContext(const ContextConfig& config, GLFWwindow* windowOrNull) -> Context {
    if (config.adopted != nullptr) {
        if (windowOrNull != nullptr) {
            std::println(stderr, "adopt: the window is ignored, the host presents");
        }
        return adoptContext(config);
    }
    return createOwnedContext(config, windowOrNull);
}

auto vulkanImpl(const Context& ctx) -> VulkanContextImpl& {
    return *std::static_pointer_cast<VulkanContextImpl>(ctx.impl);
}

auto vkDevice(const Context& ctx) -> VkDevice {
    return vulkanImpl(ctx).device.get();
}

auto vkInstance(const Context& ctx) -> VkInstance {
    return vulkanImpl(ctx).instance.get();
}

auto vkQueue(const Context& ctx) -> VkQueue {
    return vulkanImpl(ctx).queue;
}

auto makeAdopted(VkInstance instance, VkPhysicalDevice phys, VkDevice device, VkQueue queue,
                 uint32_t queueFamily) -> std::shared_ptr<void> {
    return std::make_shared<VulkanAdopted>(
        VulkanAdopted{.instance = instance, .phys = phys, .device = device, .queue = queue, .queueFamily = queueFamily});
}

void waitIdle(const Context& ctx) {
    vkw::chk(vkDeviceWaitIdle(vkDevice(ctx)));
}

auto tryWaitIdle(const Context& ctx) -> bool {
    return vkDeviceWaitIdle(vkDevice(ctx)) == VK_SUCCESS;
}

auto maxSamplerAnisotropy(const Context& ctx) -> float {
    return vulkanImpl(ctx).props.properties.limits.maxSamplerAnisotropy;
}

auto timestampPeriod(const Context& ctx) -> float {
    return vulkanImpl(ctx).props.properties.limits.timestampPeriod;
}

auto formatSupportsStorageSampled(const Context& ctx, Format format) -> bool {
    VkFormatProperties2 props{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
    vkGetPhysicalDeviceFormatProperties2(vulkanImpl(ctx).phys, backend::vulkan::toVkFormat(format), &props);
    const VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    return (props.formatProperties.optimalTilingFeatures & needed) == needed;
}

auto meshShaderLimits(const Context& ctx) -> MeshShaderLimits {
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &mesh};
    vkGetPhysicalDeviceProperties2(vulkanImpl(ctx).phys, &props);
    MeshShaderLimits limits;
    limits.maxWorkGroupCount[0] = mesh.maxMeshWorkGroupCount[0];
    limits.maxWorkGroupCount[1] = mesh.maxMeshWorkGroupCount[1];
    limits.maxWorkGroupCount[2] = mesh.maxMeshWorkGroupCount[2];
    limits.maxWorkGroupTotalCount = mesh.maxMeshWorkGroupTotalCount;
    limits.maxWorkGroupSize[0] = mesh.maxMeshWorkGroupSize[0];
    limits.maxWorkGroupSize[1] = mesh.maxMeshWorkGroupSize[1];
    limits.maxWorkGroupSize[2] = mesh.maxMeshWorkGroupSize[2];
    limits.maxOutputVertices = mesh.maxMeshOutputVertices;
    limits.maxOutputPrimitives = mesh.maxMeshOutputPrimitives;
    return limits;
}

}
