#pragma once

#include "gfx/api/types.hpp"
#include "gfx/context.hpp"
#include "gfx/swapchain.hpp"

#include <cstdint>

namespace gfx {

void waitFence(const Fence& fence);
void resetFence(const Fence& fence);
auto acquireSwapchainImage(Swapchain& swapchain, const Frame& frame) -> SwapchainAcquired;
void submitFrame(const Context& ctx, Swapchain* swapchainOrNull, const Frame& frame, uint32_t imageIndex);
auto presentFrame(const Context& ctx, Swapchain& swapchain, uint32_t imageIndex) -> PresentResult;

}

using SwapchainAcquired = gfx::SwapchainAcquired;
using PresentResult = gfx::PresentResult;
