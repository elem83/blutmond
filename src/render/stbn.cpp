#include "render/stbn.hpp"

#include <cstddef>
#include <span>

Stbn::Stbn(const Context& ctx, Bindless& bindless, UploadContext& upload) : bindless_(&bindless) {
    image_ = createImage(ctx, {.format = gfx::Format::R8Unorm,
                               .extent = {.width = stbn::kAtlasWidth, .height = stbn::kAtlasHeight, .depth = 1},
                               .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst});
    const std::span<const std::byte> bytes{reinterpret_cast<const std::byte*>(stbn::kStbnAtlas),
                                           sizeof(stbn::kStbnAtlas)};
    upload.uploadImage2D(image_, bytes);
    upload.flush();
    slot_ = bindless.addSampled(image_.view).value_or(0U);
}

Stbn::~Stbn() {
    if (bindless_ != nullptr && slot_ != 0U) {
        bindless_->remove(slot_);
        slot_ = 0U;
    }
}
