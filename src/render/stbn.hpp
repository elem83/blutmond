#pragma once

#include <cstdint>

#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/resources.hpp"

namespace stbn {

inline constexpr uint32_t kSliceSize = 64U;
inline constexpr uint32_t kSliceCount = 8U;
inline constexpr uint32_t kAtlasWidth = 256U;
inline constexpr uint32_t kAtlasHeight = 128U;

extern const uint8_t kStbnAtlas[kAtlasWidth * kAtlasHeight];

}

class Stbn {
   public:
    Stbn(const Context& ctx, Bindless& bindless, UploadContext& upload);
    ~Stbn();

    Stbn(const Stbn&) = delete;
    auto operator=(const Stbn&) -> Stbn& = delete;

    auto slot() const -> uint32_t {
        return slot_;
    }

   private:
    Bindless* bindless_ = nullptr;
    Image image_;
    uint32_t slot_ = 0U;
};
