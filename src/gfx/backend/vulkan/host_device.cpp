#include "gfx/backend/vulkan/host_device.hpp"

#include <cstdlib>

#include "gfx/context.hpp"
#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/device_creation.hpp"

#include <algorithm>
#include <format>
#include <print>
#include <string_view>
#include <utility>
#include <vector>

namespace {

#ifdef BLUTMOND_VALIDATION
constexpr bool kValidation = true;
#else
constexpr bool kValidation = false;
#endif

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

[[noreturn]] void fatal(const std::string_view msg) {
    std::println(stderr, "{}", msg);
    std::exit(1);
}

}  // namespace

auto createHostDevice(const bool validationStrict, const bool disableRayTracing) -> HostDevice {
    HostDevice host;
    vkw::chk(volkInitialize() == VK_SUCCESS);
    if (const uint32_t apiVersion = volkGetInstanceVersion(); apiVersion < VK_API_VERSION_1_3) {
        fatal(std::format("Vulkan 1.3 required, loader reports {}.{}", VK_API_VERSION_MAJOR(apiVersion),
                          VK_API_VERSION_MINOR(apiVersion)));
    }

    const bool validation = kValidation || validationStrict;
    std::vector<const char*> instanceExtensions;
    if (validation) {
        instanceExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    std::vector<const char*> layers;
    if (validation) {
        uint32_t layerCount = 0;
        vkw::chk(vkEnumerateInstanceLayerProperties(&layerCount, nullptr));
        std::vector<VkLayerProperties> haveLayers(layerCount);
        vkw::chk(vkEnumerateInstanceLayerProperties(&layerCount, haveLayers.data()));
        const bool haveLayer = std::ranges::any_of(haveLayers, [](const VkLayerProperties& l) {
            return std::string_view{&l.layerName[0]} == kValidationLayer;
        });
        if (haveLayer) {
            layers.push_back(kValidationLayer);
        } else if (validationStrict) {
            fatal(std::format("--validation-strict: layer {} is not installed", kValidationLayer));
        } else {
            std::println(stderr, "warning: layer {} not installed, running without validation", kValidationLayer);
        }
    }

    const VkApplicationInfo appInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "blutmond-host",
        .applicationVersion = VK_MAKE_VERSION(0, 0, 1),
        .pEngineName = "blutmond",
        .engineVersion = VK_MAKE_VERSION(0, 0, 1),
        .apiVersion = VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo instanceCI{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &appInfo,
        .enabledLayerCount = static_cast<uint32_t>(layers.size()),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(instanceExtensions.size()),
        .ppEnabledExtensionNames = instanceExtensions.data(),
    };
    host.instance = vkw::create<vkw::Instance>(instanceCI, vkCreateInstance);
    volkLoadInstance(host.instance.get());

    uint32_t deviceCount = 0;
    vkw::chk(vkEnumeratePhysicalDevices(host.instance.get(), &deviceCount, nullptr));
    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkw::chk(vkEnumeratePhysicalDevices(host.instance.get(), &deviceCount, devices.data()));

    int64_t chosenFamily = -1;
    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    bool chosenDiscrete = false;
    for (VkPhysicalDevice d : devices) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.apiVersion < VK_API_VERSION_1_3) {
            continue;
        }
        const int64_t family = gfx::findQueueFamily(host.instance.get(), d, false);
        if (family < 0 || !gfx::checkFeatures(d, false).empty()) {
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
        fatal("--adopt-own-device: no Vulkan 1.3 GPU with a graphics+compute queue and every required feature found");
    }
    host.phys = chosen;
    host.queueFamily = static_cast<uint32_t>(chosenFamily);

    const gfx::DeviceCaps caps = gfx::queryDeviceCaps(host.phys, false, disableRayTracing);
    gfx::EnabledDevice created = gfx::createDeviceFromCaps(host.phys, host.queueFamily, caps, false);
    host.device = std::move(created.device);
    vkGetDeviceQueue(host.device.get(), host.queueFamily, 0, &host.queue);
    if (host.queue == VK_NULL_HANDLE) {
        fatal("--adopt-own-device: the created device has no queue in the chosen family");
    }
    return host;
}
