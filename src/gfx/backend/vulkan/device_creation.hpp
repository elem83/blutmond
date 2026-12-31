#pragma once

#include <cstdint>

#include "gfx/context.hpp"
#include "vkwrapper.hpp"

#include <string>
#include <vector>
#include <volk.h>

namespace gfx {

struct DeviceCaps {
    gfx::Caps features;
    std::vector<std::string> missingExtensions;
    bool hasMeshExt = false;
    bool hasRayQueryExt = false;
    bool hasAccelerationStructureExt = false;
    bool hasDeferredHostOperationsExt = false;
    bool imageAtomicExt = false;
    bool hasComputeDerivativesExt = false;
    bool hasCooperativeMatrixExt = false;
    bool hasFloat8Ext = false;
    bool meshSupported = false;
    bool rayTracingSupported = false;
    bool fsr4Supported = false;
};

struct EnabledDevice {
    vkw::Device device;
    gfx::Caps features;
};

auto queryDeviceCaps(VkPhysicalDevice phys, bool needSwapchain, bool disableRayTracing = false) -> DeviceCaps;

auto createDeviceFromCaps(VkPhysicalDevice phys, uint32_t queueFamily, const DeviceCaps& caps, bool needSwapchain)
    -> EnabledDevice;

auto findQueueFamily(VkInstance instance, VkPhysicalDevice phys, bool needPresent) -> int64_t;

}
