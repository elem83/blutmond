#pragma once
#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"

#include <array>
#include <optional>

namespace frame {

enum class FallbackTexture : uint32_t { White = 0, Black = 1, Zero = 2 };

class FrameFallbacks {
   public:
    FrameFallbacks(CreateMode mode, const Context* ctx, Bindless* bindless, UploadContext* upload);
    ~FrameFallbacks();

    FrameFallbacks(const FrameFallbacks&) = delete;
    auto operator=(const FrameFallbacks&) -> FrameFallbacks& = delete;
    FrameFallbacks(FrameFallbacks&&) = delete;
    auto operator=(FrameFallbacks&&) -> FrameFallbacks& = delete;

    [[nodiscard]] auto image(FallbackTexture which) const -> const Image*;
    [[nodiscard]] auto sampledSlot(FallbackTexture which) const -> uint32_t;
    [[nodiscard]] auto desc(FallbackTexture which) const -> rg::TextureDesc;
    [[nodiscard]] auto state(FallbackTexture which) const -> ResourceState;
    [[nodiscard]] auto samplerSlot() const -> uint32_t {
        return samplerSlot_;
    }

   private:
    void create(const Context& ctx, Bindless& bindless, UploadContext& upload, FallbackTexture which,
                VkFormat format, const std::array<uint8_t, 4>& texel);

    std::array<std::optional<Image>, 3> images_;
    std::array<uint32_t, 3> sampledSlots_{};
    std::array<rg::TextureDesc, 3> descs_{};
    vkw::Sampler sampler_;
    uint32_t samplerSlot_ = 0;
};

}  // namespace frame
