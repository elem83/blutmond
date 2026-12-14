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

inline constexpr gfx::Format kTaaHistoryFormat = gfx::Format::R16G16B16A16Sfloat;

class Taa final : public ScreenResources {
   public:
    Taa(const Context& ctx, Bindless& bindless, gfx::Extent2D extent);
    // Declare mode: pure descriptions only (the ping-pong image extents); no device objects.
    Taa(frame::CreateMode mode, gfx::Extent2D extent);
    ~Taa() override;

    void resize(gfx::Extent2D extent) override;

    // Descriptions the owner registers the History entry with.
    auto historyDesc() const -> rg::TextureDesc;
    // The physical image behind one ping-pong slot, for that registration.
    auto resourceSlot(uint32_t index) const -> frame::ResourceSlot;

    void record(rg::RenderGraph& graph, rg::TextureHandle hdr, rg::TextureHandle velocity, rg::TextureHandle depth,
                frame::HistoryFrame history, gfx::DeviceAddress globals, rg::TextureHandle glassVelocity = {},
                rg::TextureHandle glassReactive = {});

   private:
    void createImages(gfx::Extent2D extent);
    void releaseSlots();

    const Context* ctx_;
    Bindless* bindless_;
    Pipeline pipeline_;
    Sampler sampler_;
    uint32_t samplerSlot_ = 0;
    std::array<Image, 2> images_;
    std::array<uint32_t, 2> storage_{};
    std::array<uint32_t, 2> sampled_{};
};
