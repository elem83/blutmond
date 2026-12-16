#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES 1
#endif

#include <cstdlib>

// volk must come before GLFW so glfw3.h sees the Vulkan types (and VK_NO_PROTOTYPES is set).
#include <GLFW/glfw3.h>
#include <iostream>
#include <source_location>
#include <type_traits>
#include <utility>
#include <vk_mem_alloc.h>
#include <volk.h>

namespace vkw {

static inline void chk(VkResult result, std::source_location loc = std::source_location::current()) {
    if (result != VK_SUCCESS) {
        std::cerr << "Vulkan call returned an error (" << result << ") at " << loc.file_name() << ":" << loc.line()
                  << " (" << loc.function_name() << ")\n";
        exit(static_cast<int>(result));
    }
}

static inline void chk(bool result, std::source_location loc = std::source_location::current()) {
    if (!result) {
        std::cerr << "Call returned an error at " << loc.file_name() << ":" << loc.line() << " (" << loc.function_name()
                  << ")\n";
        exit(-1);
    }
}

template <typename Handle, typename Deleter>
class UniqueHandle {
   public:
    using HandleType = Handle;
    using DeleterType = Deleter;

    constexpr UniqueHandle() noexcept = default;
    explicit UniqueHandle(Handle handle, Deleter deleter = Deleter{}) noexcept
        : handle_(handle), deleter_(std::move(deleter)) {}

    UniqueHandle(const UniqueHandle&) = delete;
    auto operator=(const UniqueHandle&) -> UniqueHandle& = delete;

    UniqueHandle(UniqueHandle&& other) noexcept
        : handle_(std::exchange(other.handle_, Handle{})), deleter_(std::move(other.deleter_)) {}

    auto operator=(UniqueHandle&& other) noexcept -> UniqueHandle& {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, Handle{});
            deleter_ = std::move(other.deleter_);
        }
        return *this;
    }

    ~UniqueHandle() noexcept {
        reset();
    }

    auto get() const noexcept -> Handle {
        return handle_;
    }

    auto deleter() const noexcept -> const Deleter& {
        return deleter_;
    }

    explicit operator bool() const noexcept {
        return handle_ != Handle{};
    }

    auto release() noexcept -> Handle {
        return std::exchange(handle_, Handle{});
    }

    auto reset(Handle handle = Handle{}) noexcept -> void {
        if (handle_ != Handle{}) {
            deleter_(handle_);
        }
        handle_ = handle;
    }

    auto swap(UniqueHandle& other) noexcept -> void {
        std::swap(handle_, other.handle_);
        std::swap(deleter_, other.deleter_);
    }

   private:
    Handle handle_{};
    Deleter deleter_{};
};

// `own` is false for handles a host handed to blutmond, ie, the deleter then does nothing.
struct InstanceDeleter {
    bool own = true;
    auto operator()(VkInstance instance) const noexcept -> void {
        if (own && instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
        }
    }
};

struct DebugMessengerDeleter {
    VkInstance instance{VK_NULL_HANDLE};
    bool own = true;
    auto operator()(VkDebugUtilsMessengerEXT messenger) const noexcept -> void {
        if (own && messenger != VK_NULL_HANDLE && instance != VK_NULL_HANDLE) {
            vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
        }
    }
};

struct DeviceDeleter {
    bool own = true;
    auto operator()(VkDevice device) const noexcept -> void {
        if (own && device != VK_NULL_HANDLE) {
            vkDestroyDevice(device, nullptr);
        }
    }
};

struct SurfaceDeleter {
    VkInstance instance{VK_NULL_HANDLE};
    auto operator()(VkSurfaceKHR surface) const noexcept -> void {
        if (surface != VK_NULL_HANDLE) {
            vkDestroySurfaceKHR(instance, surface, nullptr);
        }
    }
};

struct SwapchainDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkSwapchainKHR swapchain) const noexcept -> void {
        if (swapchain != VK_NULL_HANDLE) {
            vkDestroySwapchainKHR(device, swapchain, nullptr);
        }
    }
};

struct ImageDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkImage image) const noexcept -> void {
        if (image != VK_NULL_HANDLE) {
            vkDestroyImage(device, image, nullptr);
        }
    }
};

struct ImageViewDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkImageView view) const noexcept -> void {
        if (view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, view, nullptr);
        }
    }
};

struct SemaphoreDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkSemaphore semaphore) const noexcept -> void {
        if (semaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, semaphore, nullptr);
        }
    }
};

struct FenceDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkFence fence) const noexcept -> void {
        if (fence != VK_NULL_HANDLE) {
            vkDestroyFence(device, fence, nullptr);
        }
    }
};

struct CommandPoolDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkCommandPool pool) const noexcept -> void {
        if (pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, pool, nullptr);
        }
    }
};

struct CommandBufferDeleter {
    VkDevice device{VK_NULL_HANDLE};
    VkCommandPool pool{VK_NULL_HANDLE};
    auto operator()(VkCommandBuffer buffer) const noexcept -> void {
        if (buffer != VK_NULL_HANDLE && pool != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(device, pool, 1, &buffer);
        }
    }
};

struct ShaderModuleDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkShaderModule module) const noexcept -> void {
        if (module != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, module, nullptr);
        }
    }
};

struct DescriptorSetLayoutDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkDescriptorSetLayout layout) const noexcept -> void {
        if (layout != VK_NULL_HANDLE && device != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, layout, nullptr);
        }
    }
};

struct DescriptorPoolDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkDescriptorPool pool) const noexcept -> void {
        if (pool != VK_NULL_HANDLE && device != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, pool, nullptr);
        }
    }
};

struct DescriptorSetDeleter {
    VkDescriptorPool pool{VK_NULL_HANDLE};
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkDescriptorSet set) const noexcept -> void {
        if (set != VK_NULL_HANDLE && pool != VK_NULL_HANDLE && device != VK_NULL_HANDLE) {
            vkFreeDescriptorSets(device, pool, 1, &set);
        }
    }
};

struct PipelineLayoutDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkPipelineLayout layout) const noexcept -> void {
        if (layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, layout, nullptr);
        }
    }
};

struct PipelineDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkPipeline pipeline) const noexcept -> void {
        if (pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, pipeline, nullptr);
        }
    }
};

struct SamplerDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkSampler sampler) const noexcept -> void {
        if (sampler != VK_NULL_HANDLE) {
            vkDestroySampler(device, sampler, nullptr);
        }
    }
};

struct AccelerationStructureDeleter {
    VkDevice device{VK_NULL_HANDLE};
    auto operator()(VkAccelerationStructureKHR as) const noexcept -> void {
        if (as != VK_NULL_HANDLE) {
            vkDestroyAccelerationStructureKHR(device, as, nullptr);
        }
    }
};

struct VmaAllocatorDeleter {
    auto operator()(VmaAllocator allocator) const noexcept -> void {
        if (allocator != nullptr) {
            vmaDestroyAllocator(allocator);
        }
    }
};

struct WindowDeleter {
    auto operator()(GLFWwindow* window) const noexcept -> void {
        if (window != nullptr) {
            glfwDestroyWindow(window);
        }
    }
};

class GlfwGuard {
   public:
    GlfwGuard() = default;
    GlfwGuard(const GlfwGuard&) = delete;
    auto operator=(const GlfwGuard&) -> GlfwGuard& = delete;
    GlfwGuard(GlfwGuard&&) = delete;
    auto operator=(GlfwGuard&&) -> GlfwGuard& = delete;

    ~GlfwGuard() noexcept {
        glfwTerminate();
    }
};

using Instance = UniqueHandle<VkInstance, InstanceDeleter>;
using DebugMessenger = UniqueHandle<VkDebugUtilsMessengerEXT, DebugMessengerDeleter>;
using Device = UniqueHandle<VkDevice, DeviceDeleter>;
using Surface = UniqueHandle<VkSurfaceKHR, SurfaceDeleter>;
using Swapchain = UniqueHandle<VkSwapchainKHR, SwapchainDeleter>;
using Image = UniqueHandle<VkImage, ImageDeleter>;
using ImageView = UniqueHandle<VkImageView, ImageViewDeleter>;
using Semaphore = UniqueHandle<VkSemaphore, SemaphoreDeleter>;
using Fence = UniqueHandle<VkFence, FenceDeleter>;
using CommandPool = UniqueHandle<VkCommandPool, CommandPoolDeleter>;
using CommandBuffer = UniqueHandle<VkCommandBuffer, CommandBufferDeleter>;
using ShaderModule = UniqueHandle<VkShaderModule, ShaderModuleDeleter>;
using DescriptorSetLayout = UniqueHandle<VkDescriptorSetLayout, DescriptorSetLayoutDeleter>;
using DescriptorPool = UniqueHandle<VkDescriptorPool, DescriptorPoolDeleter>;
using DescriptorSet = UniqueHandle<VkDescriptorSet, DescriptorSetDeleter>;
using PipelineLayout = UniqueHandle<VkPipelineLayout, PipelineLayoutDeleter>;
using Pipeline = UniqueHandle<VkPipeline, PipelineDeleter>;
using Sampler = UniqueHandle<VkSampler, SamplerDeleter>;
using AccelerationStructure = UniqueHandle<VkAccelerationStructureKHR, AccelerationStructureDeleter>;
using VmaAllocatorHandle = UniqueHandle<VmaAllocator, VmaAllocatorDeleter>;
using Window = UniqueHandle<GLFWwindow*, WindowDeleter>;

class VmaImage {
   public:
    VmaImage() noexcept = default;
    VmaImage(VkImage image, VmaAllocation allocation, VmaAllocator allocator, VkDevice device = VK_NULL_HANDLE,
             bool ownsAllocation = true) noexcept
        : image_(image),
          allocation_(allocation),
          allocator_(allocator),
          device_(device),
          ownsAllocation_(ownsAllocation) {}

    VmaImage(const VmaImage&) = delete;
    auto operator=(const VmaImage&) -> VmaImage& = delete;

    VmaImage(VmaImage&& other) noexcept
        : image_(std::exchange(other.image_, VK_NULL_HANDLE)),
          allocation_(std::exchange(other.allocation_, nullptr)),
          allocator_(std::exchange(other.allocator_, nullptr)),
          device_(std::exchange(other.device_, VK_NULL_HANDLE)),
          ownsAllocation_(std::exchange(other.ownsAllocation_, true)) {}

    auto operator=(VmaImage&& other) noexcept -> VmaImage& {
        if (this != &other) {
            reset();
            image_ = std::exchange(other.image_, VK_NULL_HANDLE);
            allocation_ = std::exchange(other.allocation_, nullptr);
            allocator_ = std::exchange(other.allocator_, nullptr);
            device_ = std::exchange(other.device_, VK_NULL_HANDLE);
            ownsAllocation_ = std::exchange(other.ownsAllocation_, true);
        }
        return *this;
    }

    ~VmaImage() noexcept {
        reset();
    }

    auto get() const noexcept -> VkImage {
        return image_;
    }

    auto allocation() const noexcept -> VmaAllocation {
        return allocation_;
    }

    explicit operator bool() const noexcept {
        return image_ != VK_NULL_HANDLE;
    }

    auto reset() noexcept -> void {
        if (image_ != VK_NULL_HANDLE) {
            if (ownsAllocation_) {
                vmaDestroyImage(allocator_, image_, allocation_);
            } else {
                vkDestroyImage(device_, image_, nullptr);
            }
        }
        image_ = VK_NULL_HANDLE;
        allocation_ = nullptr;
        allocator_ = nullptr;
        device_ = VK_NULL_HANDLE;
        ownsAllocation_ = true;
    }

   private:
    VkImage image_{VK_NULL_HANDLE};
    VmaAllocation allocation_{nullptr};
    VmaAllocator allocator_{nullptr};
    VkDevice device_{VK_NULL_HANDLE};
    bool ownsAllocation_ = true;
};

struct VmaBuffer {
    VmaBuffer() noexcept = default;
    VmaBuffer(VkBuffer buffer, VmaAllocation allocation, VmaAllocator allocator, VkDevice device = VK_NULL_HANDLE,
              bool ownsAllocation = true) noexcept
        : buffer_(buffer),
          allocation_(allocation),
          allocator_(allocator),
          device_(device),
          ownsAllocation_(ownsAllocation) {}

    VmaBuffer(const VmaBuffer&) = delete;
    auto operator=(const VmaBuffer&) -> VmaBuffer& = delete;

    VmaBuffer(VmaBuffer&& other) noexcept
        : buffer_(std::exchange(other.buffer_, VK_NULL_HANDLE)),
          allocation_(std::exchange(other.allocation_, nullptr)),
          allocator_(std::exchange(other.allocator_, nullptr)),
          device_(std::exchange(other.device_, VK_NULL_HANDLE)),
          ownsAllocation_(std::exchange(other.ownsAllocation_, true)) {}

    auto operator=(VmaBuffer&& other) noexcept -> VmaBuffer& {
        if (this != &other) {
            reset();
            buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
            allocation_ = std::exchange(other.allocation_, nullptr);
            allocator_ = std::exchange(other.allocator_, nullptr);
            device_ = std::exchange(other.device_, VK_NULL_HANDLE);
            ownsAllocation_ = std::exchange(other.ownsAllocation_, true);
        }
        return *this;
    }

    ~VmaBuffer() noexcept {
        reset();
    }

    auto get() const noexcept -> VkBuffer {
        return buffer_;
    }

    auto allocation() const noexcept -> VmaAllocation {
        return allocation_;
    }

    explicit operator bool() const noexcept {
        return buffer_ != VK_NULL_HANDLE;
    }

    auto reset() noexcept -> void {
        if (buffer_ != VK_NULL_HANDLE) {
            if (ownsAllocation_) {
                vmaDestroyBuffer(allocator_, buffer_, allocation_);
            } else {
                vkDestroyBuffer(device_, buffer_, nullptr);
            }
        }
        buffer_ = VK_NULL_HANDLE;
        allocation_ = nullptr;
        allocator_ = nullptr;
        device_ = VK_NULL_HANDLE;
        ownsAllocation_ = true;
    }

   private:
    VkBuffer buffer_{VK_NULL_HANDLE};
    VmaAllocation allocation_{nullptr};
    VmaAllocator allocator_{nullptr};
    VkDevice device_{VK_NULL_HANDLE};
    bool ownsAllocation_ = true;
};

template <typename Wrapper, typename Parent, typename Info, typename CreateFn>
auto create(Parent parent, const Info& info, CreateFn createFn) -> Wrapper {
    typename Wrapper::HandleType raw{};
    chk(createFn(parent, &info, nullptr, &raw));
    if constexpr (std::is_constructible_v<typename Wrapper::DeleterType, Parent>) {
        return Wrapper{raw, typename Wrapper::DeleterType{parent}};
    } else {
        return Wrapper{raw};
    }
}

template <typename Wrapper, typename Info, typename CreateFn>
auto create(const Info& info, CreateFn createFn) -> Wrapper {
    typename Wrapper::HandleType raw{};
    chk(createFn(&info, nullptr, &raw));
    return Wrapper{raw};
}

inline auto createVmaImage(VmaAllocator allocator, const VkImageCreateInfo& imageInfo,
                           const VmaAllocationCreateInfo& allocInfo) -> VmaImage {
    VkImage imageRaw{VK_NULL_HANDLE};
    VmaAllocation allocRaw{nullptr};
    chk(vmaCreateImage(allocator, &imageInfo, &allocInfo, &imageRaw, &allocRaw, nullptr));
    VmaAllocatorInfo info{};
    vmaGetAllocatorInfo(allocator, &info);
    return VmaImage{imageRaw, allocRaw, allocator, info.device, true};
}

inline auto createVmaBuffer(VmaAllocator allocator, const VkBufferCreateInfo& bufferInfo,
                            const VmaAllocationCreateInfo& allocInfo) -> VmaBuffer {
    VkBuffer bufferRaw{VK_NULL_HANDLE};
    VmaAllocation allocRaw{nullptr};
    chk(vmaCreateBuffer(allocator, &bufferInfo, &allocInfo, &bufferRaw, &allocRaw, nullptr));
    VmaAllocatorInfo info{};
    vmaGetAllocatorInfo(allocator, &info);
    return VmaBuffer{bufferRaw, allocRaw, allocator, info.device, true};
}

}  // namespace vkw
