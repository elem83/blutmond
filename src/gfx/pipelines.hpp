#pragma once

#include "gfx/api/types.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>

namespace gfx {

auto shaderDir() -> std::filesystem::path;
void setShaderDir(std::filesystem::path dir);

auto loadShader(const Context& ctx, std::string_view name) -> ShaderModule;
// Compile an in-memory SPIR-V module (runtime shader compilation / hot reload).
auto createShaderModule(const Context& ctx, std::span<const uint32_t> spirv) -> ShaderModule;

auto createComputePipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module, const char* entry,
                           bool subgroup32) -> Pipeline;

struct BlendDesc {
    bool enable = false;
    BlendFactor srcColor = BlendFactor::One;
    BlendFactor dstColor = BlendFactor::Zero;
    BlendFactor srcAlpha = BlendFactor::One;
    BlendFactor dstAlpha = BlendFactor::Zero;
    BlendOp colorOp = BlendOp::Add;
    BlendOp alphaOp = BlendOp::Add;
    ColorComponent writeMask = ColorComponent::R | ColorComponent::G | ColorComponent::B | ColorComponent::A;
};

struct ColorAttachmentDesc {
    Format format = Format::Undefined;
    BlendDesc blend{};
};

inline constexpr uint32_t kMaxMeshColorAttachments = 4;

struct MeshPipelineDesc {
    Format colorFormat = Format::R32Uint;
    Format depthFormat = Format::D32Sfloat;
    const char* taskEntry = nullptr;
    bool depthWrite = true;
    CullMode cullMode = CullMode::None;
    uint32_t colorAttachmentCount = 1;
    std::array<ColorAttachmentDesc, kMaxMeshColorAttachments> colorAttachments{};
};

auto createMeshPipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module, const char* meshEntry,
                        const char* fragEntry, const MeshPipelineDesc& desc = {}) -> Pipeline;
auto createFullscreenPipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                              const char* vertEntry, const char* fragEntry, Format colorFormat) -> Pipeline;
auto createRasterPipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module, const char* vertEntry,
                          const char* fragEntry, Format colorFormat, Format depthFormat, bool depthWrite = true,
                          const BlendDesc& blend = {}, CullMode cullMode = CullMode::None) -> Pipeline;

}

using BlendDesc = gfx::BlendDesc;
using ColorAttachmentDesc = gfx::ColorAttachmentDesc;
using MeshPipelineDesc = gfx::MeshPipelineDesc;
inline constexpr uint32_t kMaxMeshColorAttachments = gfx::kMaxMeshColorAttachments;

using gfx::createComputePipeline;
using gfx::createFullscreenPipeline;
using gfx::createMeshPipeline;
using gfx::createRasterPipeline;
using gfx::loadShader;
using gfx::setShaderDir;
using gfx::shaderDir;
