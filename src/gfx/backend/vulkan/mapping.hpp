#pragma once

#include "gfx/api/types.hpp"
#include "vkwrapper.hpp"

#include <volk.h>

namespace gfx::backend::vulkan {

struct BufferImpl {
    vkw::VmaBuffer buf;
};

struct ImageImpl {
    vkw::VmaImage vma;
    vkw::Image plain;
    VkImage raw = VK_NULL_HANDLE;
};

struct ImageViewImpl {
    vkw::ImageView view;
};

struct PipelineImpl {
    vkw::Pipeline pipeline;
    bool compute = false;
};

struct SamplerImpl {
    vkw::Sampler sampler;
};

struct ShaderModuleImpl {
    vkw::ShaderModule module;
};

struct AccelerationStructureImpl {
    vkw::AccelerationStructure as;
};

auto toVkFormat(Format format) -> VkFormat;
auto fromVkFormat(VkFormat format) -> Format;
auto toVkBufferUsage(BufferUsage usage) -> VkBufferUsageFlags;
auto toVkImageUsage(ImageUsage usage) -> VkImageUsageFlags;
auto toVkStage(Stage stage) -> VkPipelineStageFlags2;
auto toVkAccess(Access access) -> VkAccessFlags2;
auto toVkImageState(ImageState state) -> VkImageLayout;
auto toVkAspect(Aspect aspect) -> VkImageAspectFlags;
auto toVkSubresourceRange(const SubresourceRange& range) -> VkImageSubresourceRange;
auto toVkFilter(Filter filter) -> VkFilter;
auto toVkMipmapMode(MipmapMode mode) -> VkSamplerMipmapMode;
auto toVkAddressMode(AddressMode mode) -> VkSamplerAddressMode;
auto toVkBlendFactor(BlendFactor factor) -> VkBlendFactor;
auto toVkBlendOp(BlendOp op) -> VkBlendOp;
auto toVkColorComponents(ColorComponent components) -> VkColorComponentFlags;
auto toVkSampleCount(uint32_t samples) -> VkSampleCountFlagBits;
auto toVkViewType(ViewType viewType) -> VkImageViewType;

auto vkBuffer(const Buffer& buffer) -> VkBuffer;
auto vkImage(const Image& image) -> VkImage;
auto vkImageView(const ImageView& view) -> VkImageView;
auto vkPipeline(const Pipeline& pipeline) -> VkPipeline;
auto vkSampler(const Sampler& sampler) -> VkSampler;
auto vkShaderModule(const ShaderModule& module) -> VkShaderModule;
auto vkAccelerationStructure(const AccelerationStructure& as) -> VkAccelerationStructureKHR;

auto makeBufferHandle(vkw::VmaBuffer&& buffer) -> Buffer;
auto makeImageHandle(vkw::VmaImage&& image) -> Image;
auto makePlainImageHandle(vkw::Image&& image) -> Image;
auto makeRawImageHandle(VkImage image) -> Image;
auto makeImageViewHandle(vkw::ImageView&& view) -> ImageView;
auto makePipelineHandle(vkw::Pipeline&& pipeline, bool compute) -> Pipeline;
auto makeSamplerHandle(vkw::Sampler&& sampler) -> Sampler;
auto makeShaderModuleHandle(vkw::ShaderModule&& module) -> ShaderModule;
auto makeAccelerationStructureHandle(vkw::AccelerationStructure&& as, DeviceAddress addr, DeviceSize size) -> AccelerationStructure;

auto pipelineIsCompute(const Pipeline& pipeline) -> bool;

}
