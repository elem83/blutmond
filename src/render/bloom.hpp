#pragma once
#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/bloom_math.hpp"
#include "render/shading.hpp"
#include "shared/bloom.inl"
#include "vkwrapper.hpp"

#include <optional>
#include <vector>
#include <volk.h>

inline constexpr VkFormat kBloomFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

class Bloom final : public ScreenResources {
   public:
    Bloom(const Context& ctx, Bindless& bindless, VkExtent2D renderExtent);
    // Declare mode: pure descriptions only (the chain extent/mip count); no device objects.
    Bloom(frame::CreateMode mode, VkExtent2D renderExtent);
    ~Bloom() override;

    void resize(VkExtent2D renderExtent) override;

    auto mipCount() const -> uint32_t {
        return bloomMipCount(renderExtent_.width, renderExtent_.height);
    }
    auto mipExtent(uint32_t mip) const -> VkExtent2D {
        return {bloomMipDim(renderExtent_.width, mip), bloomMipDim(renderExtent_.height, mip)};
    }
    auto samplerSlot() const -> uint32_t {
        return samplerSlot_;
    }

    // Description of the chain as a frame-graph transient: half the render extent, mipCount() mips.
    auto chainDesc() const -> rg::TextureDesc;

    void record(rg::RenderGraph& graph, rg::TextureHandle chainHandle, rg::TextureHandle hdr, VkDeviceAddress globals,
                std::optional<rg::BufferHandle> exposureState = std::nullopt, bool karis = true);

   private:
    Bindless* bindless_;
    vkw::Pipeline downPipeline_;
    vkw::Pipeline upPipeline_;
    vkw::Sampler sampler_;
    uint32_t samplerSlot_ = 0;
    VkExtent2D renderExtent_{};
};
