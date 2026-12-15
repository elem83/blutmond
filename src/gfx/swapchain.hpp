#pragma once

#include "gfx/api/command_encoder.hpp"
#include "gfx/api/types.hpp"
#include "gfx/context.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>

struct GLFWwindow;

class Bindless;

namespace gfx {

struct ScreenResources {
    ScreenResources() = default;
    ScreenResources(const ScreenResources&) = delete;
    auto operator=(const ScreenResources&) -> ScreenResources& = delete;
    ScreenResources(ScreenResources&&) = delete;
    auto operator=(ScreenResources&&) -> ScreenResources& = delete;
    virtual ~ScreenResources() = default;
    virtual void resize(Extent2D extent) = 0;
};

struct Frame {
    CommandEncoder* encoder = nullptr;
    Fence fence;
};

constexpr uint32_t kFramesInFlight = 2;

class FrameRing {
   public:
    explicit FrameRing(const Context& ctx);
    ~FrameRing();
    FrameRing(const FrameRing&) = delete;
    auto operator=(const FrameRing&) -> FrameRing& = delete;
    FrameRing(FrameRing&&) = delete;
    auto operator=(FrameRing&&) -> FrameRing& = delete;

    void setBindless(::Bindless* bindless);

    [[nodiscard]] auto current() const -> Frame;
    [[nodiscard]] auto index() const -> uint32_t;
    void advance();

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    uint32_t index_ = 0;
};

struct SwapchainAcquired {
    bool outOfDate = false;
    bool suboptimal = false;
    uint32_t index = 0;
};

enum class PresentResult : uint8_t {
    Presented,
    OutOfDate,
    Suboptimal,
};

class Swapchain {
   public:
    friend auto acquireSwapchainImage(Swapchain& swapchain, const Frame& frame) -> SwapchainAcquired;
    friend void submitFrame(const Context& ctx, Swapchain* swapchainOrNull, const Frame& frame, uint32_t imageIndex);
    friend auto presentFrame(const Context& ctx, Swapchain& swapchain, uint32_t imageIndex) -> PresentResult;
    Swapchain(const Context& ctx, GLFWwindow* windowOrNull, uint32_t w, uint32_t h);
    ~Swapchain();
    Swapchain(const Swapchain&) = delete;
    auto operator=(const Swapchain&) -> Swapchain& = delete;
    Swapchain(Swapchain&&) = delete;
    auto operator=(Swapchain&&) -> Swapchain& = delete;

    void recreate(uint32_t w, uint32_t h);

    [[nodiscard]] auto extent() const -> Extent2D;
    [[nodiscard]] auto format() const -> Format;
    [[nodiscard]] auto images() const -> std::span<const Image>;

   private:
    void build(uint32_t w, uint32_t h);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}

using ScreenResources = gfx::ScreenResources;
inline constexpr uint32_t kFramesInFlight = gfx::kFramesInFlight;

using Swapchain = gfx::Swapchain;
using FrameRing = gfx::FrameRing;

using Frame = gfx::Frame;
