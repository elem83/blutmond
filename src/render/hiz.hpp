#pragma once
#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/cull_math.hpp"
#include "shared/hiz.inl"
#include "vkwrapper.hpp"

#include <string_view>
#include <vector>
#include <volk.h>

inline constexpr VkFormat kHizFormat = VK_FORMAT_R32_SFLOAT;

class Hiz final : public ScreenResources {
   public:
    // `renderExtent`: size of the depth images the pyramid is built from.
    Hiz(const Context& ctx, Bindless& bindless, VkExtent2D renderExtent);
    // Declare mode: pure descriptions only (pyramid extent/mip count); no device objects.
    Hiz(frame::CreateMode mode, VkExtent2D renderExtent);
    ~Hiz() override;

    void resize(VkExtent2D renderExtent) override;

    Image hiz;                         // R32F, mips = hizMipCount(size()), STORAGE | SAMPLED | TRANSFER_SRC
    std::vector<uint32_t> storageIdx;  // bindless storage slot of every single-mip view

    auto size() const -> uint2 {
        return {hiz.desc.extent.width, hiz.desc.extent.height};
    }
    auto mipCount() const -> uint32_t {
        return hiz.desc.mips;
    }
    auto sampledSlot() const -> uint32_t {
        return sampledSlot_;
    }
    // For GlobalData::hiz.
    auto info() const -> HizInfo {
        return {.slot = sampledSlot_, .mip_count = mipCount(), .size = size()};
    }

    void record(rg::RenderGraph& graph, rg::TextureHandle hizHandle, rg::BufferHandle counterHandle,
                rg::TextureHandle depth, VkExtent2D depthExtent, std::string_view label = "hiz");

    auto counterBuffer() const -> const Buffer& {
        return counter_;
    }
    static auto imageDesc(VkExtent2D renderExtent) -> ImageDesc;
    // Byte size of the registry entry, for the declare-mode (device-less) description.
    static constexpr auto counterBufferSize() -> VkDeviceSize {
        return (1 + (VkDeviceSize{HIZ_TILE} * HIZ_TILE)) * sizeof(uint32_t);
    }

   private:
    void create(VkExtent2D renderExtent);
    void release();

    const Context* ctx_;
    Bindless* bindless_;
    vkw::Pipeline pipeline_;
    std::vector<vkw::ImageView> mipViews_;
    uint32_t sampledSlot_ = 0;
    Buffer counter_;
};
