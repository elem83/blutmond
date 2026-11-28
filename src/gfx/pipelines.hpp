#pragma once

#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "vkwrapper.hpp"

#include <array>
#include <filesystem>
#include <string_view>
#include <volk.h>

// Directory the compiled shaders (<name>.spv) are loaded from: `shaders/` next to the executable.
auto shaderDir() -> std::filesystem::path;

auto loadShader(const Context& ctx, std::string_view name) -> vkw::ShaderModule;

auto createComputePipeline(const Context& ctx, const Bindless& bindless, VkShaderModule module, const char* entry,
                           bool subgroup32) -> vkw::Pipeline;

struct BlendDesc {
    bool enable = false;
    VkBlendFactor srcColor = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dstColor = VK_BLEND_FACTOR_ZERO;
    VkBlendFactor srcAlpha = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dstAlpha = VK_BLEND_FACTOR_ZERO;
    VkBlendOp colorOp = VK_BLEND_OP_ADD;
    VkBlendOp alphaOp = VK_BLEND_OP_ADD;
    VkColorComponentFlags writeMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
};

struct ColorAttachmentDesc {
    VkFormat format = VK_FORMAT_UNDEFINED;  // undefined for slot 0 = use MeshPipelineDesc::colorFormat
    BlendDesc blend{};
};

inline constexpr uint32_t kMaxMeshColorAttachments = 4;

struct MeshPipelineDesc {
    VkFormat colorFormat = VK_FORMAT_R32_UINT;
    VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;
    const char* taskEntry = nullptr;
    bool depthWrite = true;
    uint32_t colorAttachmentCount = 1;
    std::array<ColorAttachmentDesc, kMaxMeshColorAttachments> colorAttachments{};
};
auto createMeshPipeline(const Context& ctx, const Bindless& bindless, VkShaderModule module, const char* meshEntry,
                        const char* fragEntry, const MeshPipelineDesc& desc = {}) -> vkw::Pipeline;

auto createFullscreenPipeline(const Context& ctx, const Bindless& bindless, VkShaderModule module,
                              const char* vertEntry, const char* fragEntry, VkFormat colorFormat) -> vkw::Pipeline;

auto createRasterPipeline(const Context& ctx, const Bindless& bindless, VkShaderModule module, const char* vertEntry,
                          const char* fragEntry, VkFormat colorFormat, VkFormat depthFormat,
                          bool depthWrite = true) -> vkw::Pipeline;
