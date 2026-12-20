#include "gfx/pipelines.hpp"

#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/mapping.hpp"
#include "vkwrapper.hpp"

#include <volk.h>

#include "core/platform_paths.hpp"

#include <cstdint>

#include <algorithm>
#include <array>
#include <fstream>
#include <print>
#include <string>
#include <vector>

namespace gfx {

using vkw::chk;

namespace {

auto shaderDirOverride() -> std::filesystem::path& {
    static std::filesystem::path dir;
    return dir;
}

}  // namespace

auto shaderDir() -> std::filesystem::path {
    const std::filesystem::path& override = shaderDirOverride();
    if (!override.empty()) {
        return override;
    }
    return executablePath().parent_path() / "shaders";
}

void setShaderDir(std::filesystem::path dir) {
    shaderDirOverride() = std::move(dir);
}

auto loadShader(const Context& ctx, std::string_view name) -> ShaderModule {
    std::filesystem::path path = shaderDir() / (std::string{name} + ".spv");
    if (!ctx.features.rayQuery) {
        std::error_code ec;
        const std::filesystem::path raster = shaderDir() / (std::string{name} + ".raster.spv");
        if (std::filesystem::exists(raster, ec)) {
            path = raster;
        }
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::println(stderr, "Could not open shader {}", path.string());
        std::exit(1);
    }
    const auto size = static_cast<size_t>(in.tellg());
    if (size == 0 || size % sizeof(uint32_t) != 0) {
        std::println(stderr, "Malformed SPIR-V {} ({} bytes)", path.string(), size);
        std::exit(1);
    }
    std::vector<uint32_t> code(size / sizeof(uint32_t));  // uint32_t storage guarantees alignment
    in.seekg(0);
    in.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(size));
    chk(in.good());
    const VkShaderModuleCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = size,
        .pCode = code.data(),
    };
    return backend::vulkan::makeShaderModuleHandle(
        vkw::create<vkw::ShaderModule>(vulkanImpl(ctx).device.get(), ci, vkCreateShaderModule));
}

auto createShaderModule(const Context& ctx, std::span<const uint32_t> spirv) -> ShaderModule {
    if (spirv.empty()) {
        return {};
    }
    const VkShaderModuleCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spirv.size() * sizeof(uint32_t),
        .pCode = spirv.data(),
    };
    return backend::vulkan::makeShaderModuleHandle(
        vkw::create<vkw::ShaderModule>(vulkanImpl(ctx).device.get(), ci, vkCreateShaderModule));
}

auto createComputePipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                           const char* entry, bool subgroup32) -> Pipeline {
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupCI{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32,
    };
    // Only require wave32 where the device offers it. A required size outside
    // [minSubgroupSize, maxSubgroupSize] is undefined behaviour; RADV used to accept it and then abort
    // in ACO ("Unsupported opcode: s_and_saveexec_b32") on wave64-only hardware. The shaders that ask
    // for subgroup32 use only subgroup-uniform primitives (WaveActiveCountBits / WavePrefixCountBits /
    // WaveIsFirstLane), which are correct at the natural wave size, just coarser.
    const bool wantSubgroup32 = subgroup32 && ctx.supportsSubgroupSize(32);
    if (subgroup32 && !wantSubgroup32) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            std::println(stderr, "note: wave32 unavailable (subgroup size {}-{}), running '{}' at the natural wave size",
                         ctx.features.minSubgroupSize, ctx.features.maxSubgroupSize, entry);
        }
    }
    const VkComputePipelineCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .pNext = wantSubgroup32 ? &subgroupCI : nullptr,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = backend::vulkan::vkShaderModule(module),
                  .pName = entry},
        .layout = reinterpret_cast<VkPipelineLayout>(backend::vulkan::vkBindlessLayout(bindless)),
    };
    VkPipeline raw = VK_NULL_HANDLE;
    chk(vkCreateComputePipelines(vulkanImpl(ctx).device.get(), VK_NULL_HANDLE, 1, &ci, nullptr, &raw));
    return backend::vulkan::makePipelineHandle(vkw::Pipeline{raw, vkw::PipelineDeleter{vulkanImpl(ctx).device.get()}}, true);
}

namespace {

struct FixedState {
    VkPipelineViewportStateCreateInfo viewport{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
    VkPipelineRasterizationStateCreateInfo raster{.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                  .polygonMode = VK_POLYGON_MODE_FILL,
                                                  .cullMode = VK_CULL_MODE_NONE,
                                                  .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
                                                  .lineWidth = 1.0F};
    VkPipelineMultisampleStateCreateInfo msaa{.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                              .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState blendAttachment{
        .blendEnable = VK_FALSE,
        .colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
    VkPipelineColorBlendStateCreateInfo blend{.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                              .attachmentCount = 1,
                                              .pAttachments = &blendAttachment};
    std::array<VkDynamicState, 2> dynamicStates{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                             .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
                                             .pDynamicStates = dynamicStates.data()};

    FixedState() = default;
    // pAttachments / pDynamicStates point into this object.
    FixedState(const FixedState&) = delete;
    auto operator=(const FixedState&) -> FixedState& = delete;
};

auto stage(VkShaderStageFlagBits kind, const ShaderModule& module, const char* entry)
    -> VkPipelineShaderStageCreateInfo {
    return {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = kind,
        .module = backend::vulkan::vkShaderModule(module),
        .pName = entry};
}

auto blendState(const BlendDesc& b) -> VkPipelineColorBlendAttachmentState {
    return {
        .blendEnable = b.enable ? VK_TRUE : VK_FALSE,
        .srcColorBlendFactor = backend::vulkan::toVkBlendFactor(b.srcColor),
        .dstColorBlendFactor = backend::vulkan::toVkBlendFactor(b.dstColor),
        .colorBlendOp = backend::vulkan::toVkBlendOp(b.colorOp),
        .srcAlphaBlendFactor = backend::vulkan::toVkBlendFactor(b.srcAlpha),
        .dstAlphaBlendFactor = backend::vulkan::toVkBlendFactor(b.dstAlpha),
        .alphaBlendOp = backend::vulkan::toVkBlendOp(b.alphaOp),
        .colorWriteMask = backend::vulkan::toVkColorComponents(b.writeMask),
    };
}

}  // namespace

auto toVkCullMode(CullMode mode) -> VkCullModeFlags {
    switch (mode) {
        case CullMode::Back:
            return VK_CULL_MODE_BACK_BIT;
        case CullMode::Front:
            return VK_CULL_MODE_FRONT_BIT;
        case CullMode::None:
        default:
            return VK_CULL_MODE_NONE;
    }
}

auto createMeshPipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                        const char* meshEntry, const char* fragEntry, const MeshPipelineDesc& desc) -> Pipeline {
    std::array<VkPipelineShaderStageCreateInfo, 3> stages{};
    uint32_t stageCount = 0;
    if (desc.taskEntry != nullptr) {
        stages[stageCount++] = stage(VK_SHADER_STAGE_TASK_BIT_EXT, module, desc.taskEntry);
    }
    stages[stageCount++] = stage(VK_SHADER_STAGE_MESH_BIT_EXT, module, meshEntry);
    stages[stageCount++] = stage(VK_SHADER_STAGE_FRAGMENT_BIT, module, fragEntry);

    FixedState fixed;
    fixed.raster.cullMode = toVkCullMode(desc.cullMode);
    const uint32_t attachmentCount = std::clamp(desc.colorAttachmentCount, 0U, kMaxMeshColorAttachments);
    std::array<VkFormat, kMaxMeshColorAttachments> colorFormats{};
    std::array<VkPipelineColorBlendAttachmentState, kMaxMeshColorAttachments> blendAttachments{};
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        const ColorAttachmentDesc& a = desc.colorAttachments[i];
        colorFormats[i] = backend::vulkan::toVkFormat(
            a.format != Format::Undefined ? a.format : (i == 0 ? desc.colorFormat : Format::Undefined));
        blendAttachments[i] = blendState(a.blend);
    }
    fixed.blend.attachmentCount = attachmentCount;
    fixed.blend.pAttachments = blendAttachments.data();
    const VkPipelineDepthStencilStateCreateInfo depthStencil{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = desc.depthWrite ? VK_TRUE : VK_FALSE,
        .depthCompareOp = VK_COMPARE_OP_GREATER,  // reverse-Z
    };
    const VkPipelineRenderingCreateInfo rendering{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = attachmentCount == 0U ? 0U : attachmentCount,
        .pColorAttachmentFormats = attachmentCount == 0U ? nullptr : colorFormats.data(),
        .depthAttachmentFormat = backend::vulkan::toVkFormat(desc.depthFormat),
        .stencilAttachmentFormat = VK_FORMAT_UNDEFINED,
    };
    // Mesh pipelines have no vertex input / input assembly state.
    const VkGraphicsPipelineCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering,
        .stageCount = stageCount,
        .pStages = stages.data(),
        .pViewportState = &fixed.viewport,
        .pRasterizationState = &fixed.raster,
        .pMultisampleState = &fixed.msaa,
        .pDepthStencilState = &depthStencil,
        .pColorBlendState = &fixed.blend,
        .pDynamicState = &fixed.dynamic,
        .layout = reinterpret_cast<VkPipelineLayout>(backend::vulkan::vkBindlessLayout(bindless)),
    };
    VkPipeline raw = VK_NULL_HANDLE;
    chk(vkCreateGraphicsPipelines(vulkanImpl(ctx).device.get(), VK_NULL_HANDLE, 1, &ci, nullptr, &raw));
    return backend::vulkan::makePipelineHandle(
        vkw::Pipeline{raw, vkw::PipelineDeleter{vulkanImpl(ctx).device.get()}}, false);
}

auto createRasterPipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                          const char* vertEntry, const char* fragEntry, Format colorFormat, Format depthFormat,
                          bool depthWrite, const BlendDesc& blend, CullMode cullMode) -> Pipeline {
    const std::array<VkPipelineShaderStageCreateInfo, 2> stages{stage(VK_SHADER_STAGE_VERTEX_BIT, module, vertEntry),
                                                                stage(VK_SHADER_STAGE_FRAGMENT_BIT, module, fragEntry)};
    FixedState fixed;
    fixed.raster.cullMode = toVkCullMode(cullMode);
    const VkPipelineVertexInputStateCreateInfo vertexInput{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const VkPipelineInputAssemblyStateCreateInfo inputAssembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    const VkPipelineDepthStencilStateCreateInfo depthStencil{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = depthFormat == Format::Undefined ? VK_FALSE : VK_TRUE,
        .depthWriteEnable = depthWrite ? VK_TRUE : VK_FALSE,
        .depthCompareOp = VK_COMPARE_OP_GREATER,
    };
    const VkPipelineColorBlendAttachmentState blendAttachment = blendState(blend);
    const VkPipelineColorBlendStateCreateInfo blendCi{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &blendAttachment};
    const VkFormat vkColorFormat = backend::vulkan::toVkFormat(colorFormat);
    const VkPipelineRenderingCreateInfo rendering{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = colorFormat == Format::Undefined ? 0U : 1U,
        .pColorAttachmentFormats = colorFormat == Format::Undefined ? nullptr : &vkColorFormat,
        .depthAttachmentFormat = backend::vulkan::toVkFormat(depthFormat),
    };
    const VkGraphicsPipelineCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering,
        .stageCount = static_cast<uint32_t>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &vertexInput,
        .pInputAssemblyState = &inputAssembly,
        .pViewportState = &fixed.viewport,
        .pRasterizationState = &fixed.raster,
        .pMultisampleState = &fixed.msaa,
        .pDepthStencilState = &depthStencil,
        .pColorBlendState = &blendCi,
        .pDynamicState = &fixed.dynamic,
        .layout = reinterpret_cast<VkPipelineLayout>(backend::vulkan::vkBindlessLayout(bindless)),
    };
    VkPipeline raw = VK_NULL_HANDLE;
    chk(vkCreateGraphicsPipelines(vulkanImpl(ctx).device.get(), VK_NULL_HANDLE, 1, &ci, nullptr, &raw));
    return backend::vulkan::makePipelineHandle(
        vkw::Pipeline{raw, vkw::PipelineDeleter{vulkanImpl(ctx).device.get()}}, false);
}

auto createFullscreenPipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                              const char* vertEntry, const char* fragEntry, Format colorFormat) -> Pipeline {
    const std::array<VkPipelineShaderStageCreateInfo, 2> stages{stage(VK_SHADER_STAGE_VERTEX_BIT, module, vertEntry),
                                                                stage(VK_SHADER_STAGE_FRAGMENT_BIT, module, fragEntry)};
    FixedState fixed;
    const VkPipelineVertexInputStateCreateInfo vertexInput{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const VkPipelineInputAssemblyStateCreateInfo inputAssembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    const VkPipelineDepthStencilStateCreateInfo depthStencil{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    const VkFormat vkColorFormat = backend::vulkan::toVkFormat(colorFormat);
    const VkPipelineRenderingCreateInfo rendering{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &vkColorFormat,
    };
    const VkGraphicsPipelineCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering,
        .stageCount = static_cast<uint32_t>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &vertexInput,
        .pInputAssemblyState = &inputAssembly,
        .pViewportState = &fixed.viewport,
        .pRasterizationState = &fixed.raster,
        .pMultisampleState = &fixed.msaa,
        .pDepthStencilState = &depthStencil,
        .pColorBlendState = &fixed.blend,
        .pDynamicState = &fixed.dynamic,
        .layout = reinterpret_cast<VkPipelineLayout>(backend::vulkan::vkBindlessLayout(bindless)),
    };
    VkPipeline raw = VK_NULL_HANDLE;
    chk(vkCreateGraphicsPipelines(vulkanImpl(ctx).device.get(), VK_NULL_HANDLE, 1, &ci, nullptr, &raw));
    return backend::vulkan::makePipelineHandle(
        vkw::Pipeline{raw, vkw::PipelineDeleter{vulkanImpl(ctx).device.get()}}, false);
}

}
