#pragma once
#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "render/cull.hpp"
#include "render/visbuffer.hpp"
#include "shared/visbuffer.inl"
#include "vkwrapper.hpp"

#include <optional>
#include <string_view>

struct DebugViewSettings {
    uint32_t view = DEBUG_VIEW_FINAL;
    uint32_t hizMip = 0;  // mip of the HiZ pyramid shown by DEBUG_VIEW_HIZ_MIP
};

// Display name of a view ("reserved" for numbers without an implementation).
auto debugViewName(uint32_t view) -> std::string_view;
constexpr auto isImplementedDebugView(uint32_t view) -> bool {
    return view < DEBUG_VIEW_OVERDRAW || (view >= DEBUG_VIEW_HIZ_MIP && view < DEBUG_VIEW_COUNT);
}

class DebugView {
   public:
    DebugView(const Context& ctx, Bindless& bindless, gfx::Format colorFormat);
    // Declare mode: no device objects.
    explicit DebugView(frame::CreateMode mode);

    void record(rg::RenderGraph& graph, rg::TextureHandle color, rg::TextureHandle visbuffer, rg::TextureHandle depth,
                rg::BufferHandle meshlets, DeviceRef<MeshletInstancesHead> meshletHead, gfx::Extent2D extent,
                DeviceRef<GlobalData> globals,
                const DebugViewSettings& settings, std::optional<rg::TextureHandle> hiz = std::nullopt,
                uint32_t hizMips = 0);

   private:
    Bindless* bindless_;
    Pipeline pipeline_;
};
