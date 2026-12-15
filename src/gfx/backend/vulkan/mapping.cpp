#include "gfx/backend/vulkan/mapping.hpp"

namespace gfx::backend::vulkan {

auto toVkFormat(Format format) -> VkFormat {
    switch (format) {
        case Format::R8Unorm: return VK_FORMAT_R8_UNORM;
        case Format::R8Snorm: return VK_FORMAT_R8_SNORM;
        case Format::R8Uint: return VK_FORMAT_R8_UINT;
        case Format::R8Sint: return VK_FORMAT_R8_SINT;
        case Format::R8Srgb: return VK_FORMAT_R8_SRGB;
        case Format::R8G8Unorm: return VK_FORMAT_R8G8_UNORM;
        case Format::R8G8Snorm: return VK_FORMAT_R8G8_SNORM;
        case Format::R8G8Uint: return VK_FORMAT_R8G8_UINT;
        case Format::R8G8Sint: return VK_FORMAT_R8G8_SINT;
        case Format::R8G8Srgb: return VK_FORMAT_R8G8_SRGB;
        case Format::R8G8B8A8Unorm: return VK_FORMAT_R8G8B8A8_UNORM;
        case Format::R8G8B8A8Snorm: return VK_FORMAT_R8G8B8A8_SNORM;
        case Format::R8G8B8A8Uint: return VK_FORMAT_R8G8B8A8_UINT;
        case Format::R8G8B8A8Sint: return VK_FORMAT_R8G8B8A8_SINT;
        case Format::R8G8B8A8Srgb: return VK_FORMAT_R8G8B8A8_SRGB;
        case Format::B8G8R8A8Unorm: return VK_FORMAT_B8G8R8A8_UNORM;
        case Format::B8G8R8A8Snorm: return VK_FORMAT_B8G8R8A8_SNORM;
        case Format::B8G8R8A8Uint: return VK_FORMAT_B8G8R8A8_UINT;
        case Format::B8G8R8A8Sint: return VK_FORMAT_B8G8R8A8_SINT;
        case Format::B8G8R8A8Srgb: return VK_FORMAT_B8G8R8A8_SRGB;
        case Format::R16Unorm: return VK_FORMAT_R16_UNORM;
        case Format::R16Snorm: return VK_FORMAT_R16_SNORM;
        case Format::R16Uint: return VK_FORMAT_R16_UINT;
        case Format::R16Sint: return VK_FORMAT_R16_SINT;
        case Format::R16Sfloat: return VK_FORMAT_R16_SFLOAT;
        case Format::R16G16Unorm: return VK_FORMAT_R16G16_UNORM;
        case Format::R16G16Snorm: return VK_FORMAT_R16G16_SNORM;
        case Format::R16G16Uint: return VK_FORMAT_R16G16_UINT;
        case Format::R16G16Sint: return VK_FORMAT_R16G16_SINT;
        case Format::R16G16Sfloat: return VK_FORMAT_R16G16_SFLOAT;
        case Format::R16G16B16A16Unorm: return VK_FORMAT_R16G16B16A16_UNORM;
        case Format::R16G16B16A16Snorm: return VK_FORMAT_R16G16B16A16_SNORM;
        case Format::R16G16B16A16Uint: return VK_FORMAT_R16G16B16A16_UINT;
        case Format::R16G16B16A16Sint: return VK_FORMAT_R16G16B16A16_SINT;
        case Format::R16G16B16A16Sfloat: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case Format::R32Uint: return VK_FORMAT_R32_UINT;
        case Format::R32Sint: return VK_FORMAT_R32_SINT;
        case Format::R32Sfloat: return VK_FORMAT_R32_SFLOAT;
        case Format::R32G32Uint: return VK_FORMAT_R32G32_UINT;
        case Format::R32G32Sint: return VK_FORMAT_R32G32_SINT;
        case Format::R32G32Sfloat: return VK_FORMAT_R32G32_SFLOAT;
        case Format::R32G32B32Sfloat: return VK_FORMAT_R32G32B32_SFLOAT;
        case Format::R32G32B32A32Uint: return VK_FORMAT_R32G32B32A32_UINT;
        case Format::R32G32B32A32Sint: return VK_FORMAT_R32G32B32A32_SINT;
        case Format::R32G32B32A32Sfloat: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case Format::B10G11R11UfloatPack32: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        case Format::D16Unorm: return VK_FORMAT_D16_UNORM;
        case Format::D16UnormS8Uint: return VK_FORMAT_D16_UNORM_S8_UINT;
        case Format::D24UnormS8Uint: return VK_FORMAT_D24_UNORM_S8_UINT;
        case Format::D32Sfloat: return VK_FORMAT_D32_SFLOAT;
        case Format::D32SfloatS8Uint: return VK_FORMAT_D32_SFLOAT_S8_UINT;
        case Format::X8D24UnormPack32: return VK_FORMAT_X8_D24_UNORM_PACK32;
        case Format::S8Uint: return VK_FORMAT_S8_UINT;
        case Format::Bc1RgbUnormBlock: return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
        case Format::Bc1RgbSrgbBlock: return VK_FORMAT_BC1_RGB_SRGB_BLOCK;
        case Format::Bc1RgbaUnormBlock: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case Format::Bc1RgbaSrgbBlock: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
        case Format::Bc2UnormBlock: return VK_FORMAT_BC2_UNORM_BLOCK;
        case Format::Bc2SrgbBlock: return VK_FORMAT_BC2_SRGB_BLOCK;
        case Format::Bc3UnormBlock: return VK_FORMAT_BC3_UNORM_BLOCK;
        case Format::Bc3SrgbBlock: return VK_FORMAT_BC3_SRGB_BLOCK;
        case Format::Bc4UnormBlock: return VK_FORMAT_BC4_UNORM_BLOCK;
        case Format::Bc4SnormBlock: return VK_FORMAT_BC4_SNORM_BLOCK;
        case Format::Bc5UnormBlock: return VK_FORMAT_BC5_UNORM_BLOCK;
        case Format::Bc5SnormBlock: return VK_FORMAT_BC5_SNORM_BLOCK;
        case Format::Bc6hSfloatBlock: return VK_FORMAT_BC6H_SFLOAT_BLOCK;
        case Format::Bc6hUfloatBlock: return VK_FORMAT_BC6H_UFLOAT_BLOCK;
        case Format::Bc7UnormBlock: return VK_FORMAT_BC7_UNORM_BLOCK;
        case Format::Bc7SrgbBlock: return VK_FORMAT_BC7_SRGB_BLOCK;
        case Format::Undefined: return VK_FORMAT_UNDEFINED;
        default:
            return VK_FORMAT_UNDEFINED;
    }
}

auto fromVkFormat(VkFormat format) -> Format {
    switch (format) {
        case VK_FORMAT_R8_UNORM: return Format::R8Unorm;
        case VK_FORMAT_R8_SNORM: return Format::R8Snorm;
        case VK_FORMAT_R8_UINT: return Format::R8Uint;
        case VK_FORMAT_R8_SINT: return Format::R8Sint;
        case VK_FORMAT_R8_SRGB: return Format::R8Srgb;
        case VK_FORMAT_R8G8_UNORM: return Format::R8G8Unorm;
        case VK_FORMAT_R8G8_SNORM: return Format::R8G8Snorm;
        case VK_FORMAT_R8G8_UINT: return Format::R8G8Uint;
        case VK_FORMAT_R8G8_SINT: return Format::R8G8Sint;
        case VK_FORMAT_R8G8_SRGB: return Format::R8G8Srgb;
        case VK_FORMAT_R8G8B8A8_UNORM: return Format::R8G8B8A8Unorm;
        case VK_FORMAT_R8G8B8A8_SNORM: return Format::R8G8B8A8Snorm;
        case VK_FORMAT_R8G8B8A8_UINT: return Format::R8G8B8A8Uint;
        case VK_FORMAT_R8G8B8A8_SINT: return Format::R8G8B8A8Sint;
        case VK_FORMAT_R8G8B8A8_SRGB: return Format::R8G8B8A8Srgb;
        case VK_FORMAT_B8G8R8A8_UNORM: return Format::B8G8R8A8Unorm;
        case VK_FORMAT_B8G8R8A8_SNORM: return Format::B8G8R8A8Snorm;
        case VK_FORMAT_B8G8R8A8_UINT: return Format::B8G8R8A8Uint;
        case VK_FORMAT_B8G8R8A8_SINT: return Format::B8G8R8A8Sint;
        case VK_FORMAT_B8G8R8A8_SRGB: return Format::B8G8R8A8Srgb;
        case VK_FORMAT_R16_UNORM: return Format::R16Unorm;
        case VK_FORMAT_R16_SNORM: return Format::R16Snorm;
        case VK_FORMAT_R16_UINT: return Format::R16Uint;
        case VK_FORMAT_R16_SINT: return Format::R16Sint;
        case VK_FORMAT_R16_SFLOAT: return Format::R16Sfloat;
        case VK_FORMAT_R16G16_UNORM: return Format::R16G16Unorm;
        case VK_FORMAT_R16G16_SNORM: return Format::R16G16Snorm;
        case VK_FORMAT_R16G16_UINT: return Format::R16G16Uint;
        case VK_FORMAT_R16G16_SINT: return Format::R16G16Sint;
        case VK_FORMAT_R16G16_SFLOAT: return Format::R16G16Sfloat;
        case VK_FORMAT_R16G16B16A16_UNORM: return Format::R16G16B16A16Unorm;
        case VK_FORMAT_R16G16B16A16_SNORM: return Format::R16G16B16A16Snorm;
        case VK_FORMAT_R16G16B16A16_UINT: return Format::R16G16B16A16Uint;
        case VK_FORMAT_R16G16B16A16_SINT: return Format::R16G16B16A16Sint;
        case VK_FORMAT_R16G16B16A16_SFLOAT: return Format::R16G16B16A16Sfloat;
        case VK_FORMAT_R32_UINT: return Format::R32Uint;
        case VK_FORMAT_R32_SINT: return Format::R32Sint;
        case VK_FORMAT_R32_SFLOAT: return Format::R32Sfloat;
        case VK_FORMAT_R32G32_UINT: return Format::R32G32Uint;
        case VK_FORMAT_R32G32_SINT: return Format::R32G32Sint;
        case VK_FORMAT_R32G32_SFLOAT: return Format::R32G32Sfloat;
        case VK_FORMAT_R32G32B32_SFLOAT: return Format::R32G32B32Sfloat;
        case VK_FORMAT_R32G32B32A32_UINT: return Format::R32G32B32A32Uint;
        case VK_FORMAT_R32G32B32A32_SINT: return Format::R32G32B32A32Sint;
        case VK_FORMAT_R32G32B32A32_SFLOAT: return Format::R32G32B32A32Sfloat;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return Format::B10G11R11UfloatPack32;
        case VK_FORMAT_D16_UNORM: return Format::D16Unorm;
        case VK_FORMAT_D16_UNORM_S8_UINT: return Format::D16UnormS8Uint;
        case VK_FORMAT_D24_UNORM_S8_UINT: return Format::D24UnormS8Uint;
        case VK_FORMAT_D32_SFLOAT: return Format::D32Sfloat;
        case VK_FORMAT_D32_SFLOAT_S8_UINT: return Format::D32SfloatS8Uint;
        case VK_FORMAT_X8_D24_UNORM_PACK32: return Format::X8D24UnormPack32;
        case VK_FORMAT_S8_UINT: return Format::S8Uint;
        case VK_FORMAT_BC1_RGB_UNORM_BLOCK: return Format::Bc1RgbUnormBlock;
        case VK_FORMAT_BC1_RGB_SRGB_BLOCK: return Format::Bc1RgbSrgbBlock;
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return Format::Bc1RgbaUnormBlock;
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return Format::Bc1RgbaSrgbBlock;
        case VK_FORMAT_BC2_UNORM_BLOCK: return Format::Bc2UnormBlock;
        case VK_FORMAT_BC2_SRGB_BLOCK: return Format::Bc2SrgbBlock;
        case VK_FORMAT_BC3_UNORM_BLOCK: return Format::Bc3UnormBlock;
        case VK_FORMAT_BC3_SRGB_BLOCK: return Format::Bc3SrgbBlock;
        case VK_FORMAT_BC4_UNORM_BLOCK: return Format::Bc4UnormBlock;
        case VK_FORMAT_BC4_SNORM_BLOCK: return Format::Bc4SnormBlock;
        case VK_FORMAT_BC5_UNORM_BLOCK: return Format::Bc5UnormBlock;
        case VK_FORMAT_BC5_SNORM_BLOCK: return Format::Bc5SnormBlock;
        case VK_FORMAT_BC6H_SFLOAT_BLOCK: return Format::Bc6hSfloatBlock;
        case VK_FORMAT_BC6H_UFLOAT_BLOCK: return Format::Bc6hUfloatBlock;
        case VK_FORMAT_BC7_UNORM_BLOCK: return Format::Bc7UnormBlock;
        case VK_FORMAT_BC7_SRGB_BLOCK: return Format::Bc7SrgbBlock;
        case VK_FORMAT_UNDEFINED: return Format::Undefined;
        default:
            return Format::Undefined;
    }
}

auto toVkBufferUsage(BufferUsage usage) -> VkBufferUsageFlags {
    VkBufferUsageFlags out = 0;
    if ((usage & BufferUsage::TransferSrc) != BufferUsage::None) out |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if ((usage & BufferUsage::TransferDst) != BufferUsage::None) out |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if ((usage & BufferUsage::Storage) != BufferUsage::None) out |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if ((usage & BufferUsage::Uniform) != BufferUsage::None) out |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if ((usage & BufferUsage::Indirect) != BufferUsage::None) out |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if ((usage & BufferUsage::AccelerationStructureBuildInput) != BufferUsage::None) out |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    if ((usage & BufferUsage::AccelerationStructureStorage) != BufferUsage::None) out |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    return out;
}

auto toVkImageUsage(ImageUsage usage) -> VkImageUsageFlags {
    VkImageUsageFlags out = 0;
    if ((usage & ImageUsage::Sampled) != ImageUsage::None) out |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if ((usage & ImageUsage::Storage) != ImageUsage::None) out |= VK_IMAGE_USAGE_STORAGE_BIT;
    if ((usage & ImageUsage::ColorAttachment) != ImageUsage::None) out |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if ((usage & ImageUsage::DepthAttachment) != ImageUsage::None) out |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if ((usage & ImageUsage::TransferSrc) != ImageUsage::None) out |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if ((usage & ImageUsage::TransferDst) != ImageUsage::None) out |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return out;
}

auto toVkStage(Stage stage) -> VkPipelineStageFlags2 {
    VkPipelineStageFlags2 out = 0;
    if ((stage & Stage::TopOfPipe) != Stage::None) out |= VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    if ((stage & Stage::Host) != Stage::None) out |= VK_PIPELINE_STAGE_2_HOST_BIT;
    if ((stage & Stage::Transfer) != Stage::None) out |= VK_PIPELINE_STAGE_2_COPY_BIT;
    if ((stage & Stage::ComputeShader) != Stage::None) out |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    if ((stage & Stage::VertexShader) != Stage::None) out |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    if ((stage & Stage::MeshShader) != Stage::None) out |= VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
    if ((stage & Stage::FragmentShader) != Stage::None) out |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    if ((stage & Stage::ColorAttachmentOutput) != Stage::None) out |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    if ((stage & Stage::EarlyFragmentTests) != Stage::None) out |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
    if ((stage & Stage::LateFragmentTests) != Stage::None) out |= VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    if ((stage & Stage::DrawIndirect) != Stage::None) out |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    if ((stage & Stage::AccelerationStructureBuild) != Stage::None) out |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    if ((stage & Stage::AllGraphics) != Stage::None) out |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
    if ((stage & Stage::AllCommands) != Stage::None) out |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    if ((stage & Stage::AllTransfer) != Stage::None) out |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    return out;
}

auto toVkAccess(Access access) -> VkAccessFlags2 {
    VkAccessFlags2 out = 0;
    if ((access & Access::ShaderRead) != Access::None) out |= VK_ACCESS_2_SHADER_READ_BIT;
    if ((access & Access::ShaderWrite) != Access::None) out |= VK_ACCESS_2_SHADER_WRITE_BIT;
    if ((access & Access::ShaderSampledRead) != Access::None) out |= VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    if ((access & Access::ShaderStorageRead) != Access::None) out |= VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    if ((access & Access::ShaderStorageWrite) != Access::None) out |= VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    if ((access & Access::TransferRead) != Access::None) out |= VK_ACCESS_2_TRANSFER_READ_BIT;
    if ((access & Access::TransferWrite) != Access::None) out |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    if ((access & Access::ColorAttachmentRead) != Access::None) out |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
    if ((access & Access::ColorAttachmentWrite) != Access::None) out |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    if ((access & Access::DepthStencilAttachmentRead) != Access::None) out |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    if ((access & Access::DepthStencilAttachmentWrite) != Access::None) out |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    if ((access & Access::IndirectCommandRead) != Access::None) out |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    if ((access & Access::AccelerationStructureRead) != Access::None) out |= VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    if ((access & Access::AccelerationStructureWrite) != Access::None) out |= VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    if ((access & Access::MemoryRead) != Access::None) out |= VK_ACCESS_2_MEMORY_READ_BIT;
    if ((access & Access::MemoryWrite) != Access::None) out |= VK_ACCESS_2_MEMORY_WRITE_BIT;
    if ((access & Access::HostRead) != Access::None) out |= VK_ACCESS_2_HOST_READ_BIT;
    if ((access & Access::HostWrite) != Access::None) out |= VK_ACCESS_2_HOST_WRITE_BIT;
    if ((access & Access::VideoDecodeWrite) != Access::None) out |= VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR;
    if ((access & Access::VideoEncodeWrite) != Access::None) out |= VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR;
    return out;
}

auto toVkImageState(ImageState state) -> VkImageLayout {
    switch (state) {
        case ImageState::Undefined: return VK_IMAGE_LAYOUT_UNDEFINED;
        case ImageState::General: return VK_IMAGE_LAYOUT_GENERAL;
        case ImageState::ShaderReadOnly: return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        case ImageState::ColorAttachment: return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        case ImageState::DepthAttachment: return VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        case ImageState::DepthStencilAttachment: return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        case ImageState::TransferDst: return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        case ImageState::TransferSrc: return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        case ImageState::Present: return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    }
    return VK_IMAGE_LAYOUT_UNDEFINED;
}

auto toVkAspect(Aspect aspect) -> VkImageAspectFlags {
    VkImageAspectFlags out = 0;
    if ((aspect & Aspect::Color) != Aspect::None) out |= VK_IMAGE_ASPECT_COLOR_BIT;
    if ((aspect & Aspect::Depth) != Aspect::None) out |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if ((aspect & Aspect::Stencil) != Aspect::None) out |= VK_IMAGE_ASPECT_STENCIL_BIT;
    return out;
}

auto toVkSubresourceRange(const SubresourceRange& range) -> VkImageSubresourceRange {
    return VkImageSubresourceRange{
        .aspectMask = toVkAspect(range.aspect),
        .baseMipLevel = range.baseMipLevel,
        .levelCount = range.mipLevelCount,
        .baseArrayLayer = range.baseArrayLayer,
        .layerCount = range.layerCount,
    };
}

auto toVkFilter(Filter filter) -> VkFilter {
    return filter == Filter::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
}

auto toVkMipmapMode(MipmapMode mode) -> VkSamplerMipmapMode {
    return mode == MipmapMode::Linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
}

auto toVkAddressMode(AddressMode mode) -> VkSamplerAddressMode {
    switch (mode) {
        case AddressMode::Repeat: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case AddressMode::MirroredRepeat: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case AddressMode::ClampToEdge: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case AddressMode::ClampToBorder: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    }
    return VK_SAMPLER_ADDRESS_MODE_REPEAT;
}

auto toVkBlendFactor(BlendFactor factor) -> VkBlendFactor {
    switch (factor) {
        case BlendFactor::Zero: return VK_BLEND_FACTOR_ZERO;
        case BlendFactor::One: return VK_BLEND_FACTOR_ONE;
        case BlendFactor::SrcAlpha: return VK_BLEND_FACTOR_SRC_ALPHA;
        case BlendFactor::OneMinusSrcAlpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case BlendFactor::DstColor: return VK_BLEND_FACTOR_DST_COLOR;
        case BlendFactor::DstAlpha: return VK_BLEND_FACTOR_DST_ALPHA;
    }
    return VK_BLEND_FACTOR_ONE;
}

auto toVkBlendOp(BlendOp op) -> VkBlendOp {
    switch (op) {
        case BlendOp::Add: return VK_BLEND_OP_ADD;
        case BlendOp::Subtract: return VK_BLEND_OP_SUBTRACT;
        case BlendOp::ReverseSubtract: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case BlendOp::Min: return VK_BLEND_OP_MIN;
        case BlendOp::Max: return VK_BLEND_OP_MAX;
    }
    return VK_BLEND_OP_ADD;
}

auto toVkColorComponents(ColorComponent components) -> VkColorComponentFlags {
    VkColorComponentFlags out = 0;
    if ((components & ColorComponent::R) != ColorComponent::None) out |= VK_COLOR_COMPONENT_R_BIT;
    if ((components & ColorComponent::G) != ColorComponent::None) out |= VK_COLOR_COMPONENT_G_BIT;
    if ((components & ColorComponent::B) != ColorComponent::None) out |= VK_COLOR_COMPONENT_B_BIT;
    if ((components & ColorComponent::A) != ColorComponent::None) out |= VK_COLOR_COMPONENT_A_BIT;
    return out;
}

auto toVkSampleCount(uint32_t samples) -> VkSampleCountFlagBits {
    return samples >= 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
}

auto toVkViewType(ViewType viewType) -> VkImageViewType {
    switch (viewType) {
        case ViewType::View1D: return VK_IMAGE_VIEW_TYPE_1D;
        case ViewType::View2D: return VK_IMAGE_VIEW_TYPE_2D;
        case ViewType::View3D: return VK_IMAGE_VIEW_TYPE_3D;
        case ViewType::Cube: return VK_IMAGE_VIEW_TYPE_CUBE;
        case ViewType::View1DArray: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        case ViewType::View2DArray: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        case ViewType::CubeArray: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    }
    return VK_IMAGE_VIEW_TYPE_2D;
}


auto vkBuffer(const Buffer& value) -> VkBuffer {
    return value.impl ? std::static_pointer_cast<BufferImpl>(value.impl)->buf.get() : VK_NULL_HANDLE;
}

auto vkImage(const Image& value) -> VkImage {
    if (!value.impl) {
        return VK_NULL_HANDLE;
    }
    const auto& impl = std::static_pointer_cast<ImageImpl>(value.impl);
    if (impl->vma) {
        return impl->vma.get();
    }
    return impl->plain ? impl->plain.get() : impl->raw;
}

auto vkImageView(const ImageView& value) -> VkImageView {
    return value.impl ? std::static_pointer_cast<ImageViewImpl>(value.impl)->view.get() : VK_NULL_HANDLE;
}

auto vkPipeline(const Pipeline& value) -> VkPipeline {
    return value.impl ? std::static_pointer_cast<PipelineImpl>(value.impl)->pipeline.get() : VK_NULL_HANDLE;
}

auto vkSampler(const Sampler& value) -> VkSampler {
    return value.impl ? std::static_pointer_cast<SamplerImpl>(value.impl)->sampler.get() : VK_NULL_HANDLE;
}

auto vkShaderModule(const ShaderModule& value) -> VkShaderModule {
    return value.impl ? std::static_pointer_cast<ShaderModuleImpl>(value.impl)->module.get() : VK_NULL_HANDLE;
}

auto vkAccelerationStructure(const AccelerationStructure& value) -> VkAccelerationStructureKHR {
    return value.impl ? std::static_pointer_cast<AccelerationStructureImpl>(value.impl)->as.get() : VK_NULL_HANDLE;
}

auto makeBufferHandle(vkw::VmaBuffer&& value) -> Buffer {
    auto impl = std::make_shared<BufferImpl>();
    impl->buf = std::move(value);
    return Buffer{.impl = impl};
}

auto makeImageHandle(vkw::VmaImage&& value) -> Image {
    auto impl = std::make_shared<ImageImpl>();
    impl->vma = std::move(value);
    return Image{.impl = impl};
}

auto makeImageViewHandle(vkw::ImageView&& value) -> ImageView {
    auto impl = std::make_shared<ImageViewImpl>();
    impl->view = std::move(value);
    return ImageView{.impl = impl};
}

auto makeSamplerHandle(vkw::Sampler&& value) -> Sampler {
    auto impl = std::make_shared<SamplerImpl>();
    impl->sampler = std::move(value);
    return Sampler{.impl = impl};
}

auto makeShaderModuleHandle(vkw::ShaderModule&& value) -> ShaderModule {
    auto impl = std::make_shared<ShaderModuleImpl>();
    impl->module = std::move(value);
    return ShaderModule{.impl = impl};
}

auto makePlainImageHandle(vkw::Image&& value) -> Image {
    auto impl = std::make_shared<ImageImpl>();
    impl->plain = std::move(value);
    return Image{.impl = impl};
}

auto makeRawImageHandle(VkImage image) -> Image {
    auto impl = std::make_shared<ImageImpl>();
    impl->raw = image;
    return Image{.impl = impl};
}

auto makePipelineHandle(vkw::Pipeline&& value, bool compute) -> Pipeline {
    auto impl = std::make_shared<PipelineImpl>();
    impl->pipeline = std::move(value);
    impl->compute = compute;
    return Pipeline{.impl = impl};
}

auto makeAccelerationStructureHandle(vkw::AccelerationStructure&& value, DeviceAddress addr, DeviceSize size) -> AccelerationStructure {
    auto impl = std::make_shared<AccelerationStructureImpl>();
    impl->as = std::move(value);
    return AccelerationStructure{.impl = impl, .addr = addr, .size = size};
}

auto pipelineIsCompute(const Pipeline& pipeline) -> bool {
    return pipeline.impl && std::static_pointer_cast<PipelineImpl>(pipeline.impl)->compute;
}

}
