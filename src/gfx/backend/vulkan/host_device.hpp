#pragma once
// Demo / self-test only: the instance and device the `--adopt-own-device` run creates "as the
// engine" and then asks blutmond to adopt. Not part of blutmond.hpp's API.

#include "vkwrapper.hpp"

#include <volk.h>

// allRequiredFeatures() plus the optional extension groups the chosen physical device supports,
// exactly what the owned path enables. Destroyed by the demo after the adopted run.
struct HostDevice {
    vkw::Instance instance;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    vkw::Device device;  // declared after `instance`: destroyed first
    VkQueue queue = VK_NULL_HANDLE;
};

auto createHostDevice(bool validationStrict, bool disableRayTracing = false) -> HostDevice;
