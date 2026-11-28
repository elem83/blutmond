#include "gfx/context.hpp"

#include <cstdlib>
#include <cstring>

#include <GLFW/glfw3.h>
#include <algorithm>
#include <array>
#include <format>
#include <print>
#include <string_view>
#include <volk.h>

namespace {

#ifdef BLUTMOND_VALIDATION
constexpr bool kValidation = true;
#else
constexpr bool kValidation = false;
#endif

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

constexpr std::array<const char*, 1> kRequiredDeviceExtensions{
    VK_KHR_SWAPCHAIN_EXTENSION_NAME,
};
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

    FeatureChain() = default;
    FeatureChain(const FeatureChain&) = delete;
    auto operator=(const FeatureChain&) -> FeatureChain& = delete;

    // Only chain structs whose extension is available: querying others is invalid usage.
    void link(bool haveMesh, bool haveRayQuery, bool haveAs, bool haveImageAtomic) {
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
    }

    auto toSet() const -> FeatureSet {
        FeatureSet s;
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
        s.descriptorBindingUpdateUnusedWhilePending = v12.descriptorBindingUpdateUnusedWhilePending != VK_FALSE;
        s.shaderSampledImageArrayNonUniformIndexing = v12.shaderSampledImageArrayNonUniformIndexing != VK_FALSE;
        s.shaderStorageImageArrayNonUniformIndexing = v12.shaderStorageImageArrayNonUniformIndexing != VK_FALSE;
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
        return s;
    }

    void fromSet(const FeatureSet& s) {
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
        v12.descriptorBindingUpdateUnusedWhilePending = b(s.descriptorBindingUpdateUnusedWhilePending);
        v12.shaderSampledImageArrayNonUniformIndexing = b(s.shaderSampledImageArrayNonUniformIndexing);
        v12.shaderStorageImageArrayNonUniformIndexing = b(s.shaderStorageImageArrayNonUniformIndexing);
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
    }
};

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

struct DeviceCaps {
    FeatureSet features;
    std::vector<std::string> missingExtensions;
    bool hasMeshExt = false;
    bool hasRayQueryExt = false;
    bool hasAccelerationStructureExt = false;
    bool hasDeferredHostOperationsExt = false;
    bool imageAtomicExt = false;
    bool meshSupported = false;
    bool rayTracingSupported = false;
};

auto queryDeviceCaps(VkPhysicalDevice phys) -> DeviceCaps {
    const auto exts = enumerateDeviceExtensions(phys);
    DeviceCaps caps;
    for (const char* e : kRequiredDeviceExtensions) {
        if (!hasName(exts, e)) {
            caps.missingExtensions.emplace_back(e);
        }
    }
    caps.hasMeshExt = hasName(exts, VK_EXT_MESH_SHADER_EXTENSION_NAME);
    caps.hasRayQueryExt = hasName(exts, VK_KHR_RAY_QUERY_EXTENSION_NAME);
    caps.hasAccelerationStructureExt = hasName(exts, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    caps.hasDeferredHostOperationsExt = hasName(exts, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    caps.imageAtomicExt = hasName(exts, kOptionalImageAtomicExt);

    FeatureChain chain;
    chain.link(caps.hasMeshExt, caps.hasRayQueryExt, caps.hasAccelerationStructureExt, caps.imageAtomicExt);
    vkGetPhysicalDeviceFeatures2(phys, &chain.f2);
    caps.features = chain.toSet();
    caps.meshSupported = caps.hasMeshExt && caps.features.meshShader;
    caps.rayTracingSupported = caps.hasRayQueryExt && caps.hasAccelerationStructureExt &&
                               caps.hasDeferredHostOperationsExt && caps.features.rayQuery &&
                               caps.features.accelerationStructure &&
                               caps.features.descriptorBindingAccelerationStructureUpdateAfterBind;
    return caps;
}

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

}  // namespace

auto allRequiredFeatures() -> FeatureSet {
    FeatureSet s;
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
    s.descriptorBindingUpdateUnusedWhilePending = true;
    s.shaderSampledImageArrayNonUniformIndexing = true;
    s.shaderStorageImageArrayNonUniformIndexing = true;
    s.dynamicRendering = true;
    s.synchronization2 = true;
    s.subgroupSizeControl = true;
    s.computeFullSubgroups = true;
    s.shaderDemoteToHelperInvocation = true;
    return s;
}

auto missingFeatures(const FeatureSet& f) -> std::vector<std::string> {
    std::vector<std::string> missing;
    auto need = [&missing](bool have, const char* name) {
        if (!have) {
            missing.emplace_back(name);
        }
    };
    need(f.samplerAnisotropy, "samplerAnisotropy");
    need(f.shaderInt64, "shaderInt64");
    need(f.geometryShader, "geometryShader");
    need(f.shaderDrawParameters, "shaderDrawParameters");
    need(f.bufferDeviceAddress, "bufferDeviceAddress");
    need(f.shaderBufferInt64Atomics, "shaderBufferInt64Atomics");
    need(f.scalarBlockLayout, "scalarBlockLayout");
    need(f.runtimeDescriptorArray, "runtimeDescriptorArray");
    need(f.descriptorBindingPartiallyBound, "descriptorBindingPartiallyBound");
    need(f.descriptorBindingSampledImageUpdateAfterBind, "descriptorBindingSampledImageUpdateAfterBind");
    need(f.descriptorBindingStorageImageUpdateAfterBind, "descriptorBindingStorageImageUpdateAfterBind");
    need(f.descriptorBindingUpdateUnusedWhilePending, "descriptorBindingUpdateUnusedWhilePending");
    need(f.shaderSampledImageArrayNonUniformIndexing, "shaderSampledImageArrayNonUniformIndexing");
    need(f.shaderStorageImageArrayNonUniformIndexing, "shaderStorageImageArrayNonUniformIndexing");
    need(f.dynamicRendering, "dynamicRendering");
    need(f.synchronization2, "synchronization2");
    need(f.subgroupSizeControl, "subgroupSizeControl");
    need(f.computeFullSubgroups, "computeFullSubgroups");
    need(f.shaderDemoteToHelperInvocation, "shaderDemoteToHelperInvocation");
    return missing;
}

auto checkFeatures(VkPhysicalDevice phys) -> std::vector<std::string> {
    const DeviceCaps caps = queryDeviceCaps(phys);
    auto missing = missingFeatures(caps.features);
    missing.insert(missing.end(), caps.missingExtensions.begin(), caps.missingExtensions.end());
    return missing;
}

auto createContext(const ContextConfig& config, GLFWwindow* windowOrNull) -> Context {
    Context ctx;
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

    const DeviceCaps caps = queryDeviceCaps(ctx.phys);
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

    if (!caps.rayTracingSupported) {
        std::println(stderr,
                     "warning: ray tracing unavailable on this device: shadows, probe GI, glass refraction and RT "
                     "reflections fall back to raster / SSR");
    }
    if (!caps.meshSupported) {
        std::println(stderr, "warning: mesh shaders unavailable on this device: using the vertex-shader raster "
                             "fallback for visibility");
    }

    std::vector<const char*> deviceExtensions(kRequiredDeviceExtensions.begin(), kRequiredDeviceExtensions.end());
    if (caps.meshSupported) {
        deviceExtensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
    }
    if (caps.rayTracingSupported) {
        deviceExtensions.insert(deviceExtensions.end(), kRayTracingExtensions.begin(), kRayTracingExtensions.end());
    }
    if (caps.imageAtomicExt) {
        deviceExtensions.push_back(kOptionalImageAtomicExt);
    }

    FeatureChain enabled;
    enabled.link(caps.meshSupported, caps.rayTracingSupported, caps.rayTracingSupported, caps.imageAtomicExt);
    enabled.fromSet(caps.features);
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

    const float priority = 1.0F;
    const VkDeviceQueueCreateInfo queueCI{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx.queueFamily,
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
    ctx.device = vkw::create<vkw::Device>(ctx.phys, deviceCI, vkCreateDevice);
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

    return ctx;
}
