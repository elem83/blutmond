#pragma once
#include "frame/frame.hpp"
#include "frame/resources.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/shading.hpp"
#include "shared/taa.inl"
#include "vkwrapper.hpp"

#include <array>
#include <volk.h>

inline constexpr VkFormat kTaaHistoryFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

class Taa final : public ScreenResources {
   public:
    Taa(const Context& ctx, Bindless& bindless, VkExtent2D extent);
    // Declare mode: pure descriptions only (the ping-pong image extents); no device objects.
    Taa(frame::CreateMode mode, VkExtent2D extent);
    ~Taa() override;

    void resize(VkExtent2D extent) override;

    // Descriptions the owner registers the History entry with.
    auto historyDesc() const -> rg::TextureDesc;
    // The physical image behind one ping-pong slot, for that registration.
    auto resourceSlot(uint32_t index) const -> frame::ResourceSlot;

    void record(rg::RenderGraph& graph, rg::TextureHandle hdr, rg::TextureHandle velocity, rg::TextureHandle depth,
                frame::HistoryFrame history, VkDeviceAddress globals, rg::TextureHandle glassVelocity = {},
                rg::TextureHandle glassReactive = {});

   private:
    void createImages(VkExtent2D extent);
    void releaseSlots();

    const Context* ctx_;
    Bindless* bindless_;
    vkw::Pipeline pipeline_;
    vkw::Sampler sampler_;
    uint32_t samplerSlot_ = 0;
    std::array<Image, 2> images_;
    std::array<uint32_t, 2> storage_{};
    std::array<uint32_t, 2> sampled_{};
};
