#pragma once

#include "gfx/api/caps.hpp"
#include "gfx/api/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct GLFWwindow;

namespace gfx {

struct Context {
    std::shared_ptr<void> impl;
    Caps features{};
    bool headless = false;

    explicit operator bool() const { return impl != nullptr; }

    [[nodiscard]] auto supportsSubgroupSize(uint32_t size) const -> bool {
        return features.subgroupSizeControl && size >= features.minSubgroupSize &&
               size <= features.maxSubgroupSize && (features.requiredSubgroupSizeStages & Stage::ComputeShader) != Stage::None;
    }
};

struct ContextConfig {
    bool validationStrict = false;
    bool headless = false;
    bool needSwapchain = false;
    std::shared_ptr<void> adopted;
    bool disableRayTracing = false;
};

auto createContext(const ContextConfig& config, GLFWwindow* windowOrNull) -> Context;
auto missingFeatures(const Caps& features) -> std::vector<std::string>;
auto allRequiredFeatures() -> Caps;
void waitIdle(const Context& ctx);
auto formatSupportsStorageSampled(const Context& ctx, Format format) -> bool;

struct MeshShaderLimits {
    uint32_t maxWorkGroupCount[3] = {};
    uint32_t maxWorkGroupTotalCount = 0;
    uint32_t maxWorkGroupSize[3] = {};
    uint32_t maxOutputVertices = 0;
    uint32_t maxOutputPrimitives = 0;
};

auto meshShaderLimits(const Context& ctx) -> MeshShaderLimits;

}

using Context = gfx::Context;
using ContextConfig = gfx::ContextConfig;
