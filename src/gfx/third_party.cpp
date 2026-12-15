// Single-header library implementations live here (and only here).
#ifdef BLUTMOND_BACKEND_VULKAN
#include <volk.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#pragma clang diagnostic pop
