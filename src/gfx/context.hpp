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
auto tryWaitIdle(const Context& ctx) -> bool;
auto maxSamplerAnisotropy(const Context& ctx) -> float;
auto timestampPeriod(const Context& ctx) -> float;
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

using gfx::createContext;
using gfx::waitIdle;
using gfx::tryWaitIdle;
using gfx::missingFeatures;
using gfx::allRequiredFeatures;
using gfx::formatSupportsStorageSampled;
using gfx::meshShaderLimits;
using gfx::maxSamplerAnisotropy;
