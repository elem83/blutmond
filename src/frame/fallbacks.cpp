#include "frame/fallbacks.hpp"

#include <cassert>
#include <cstddef>
#include <span>

using vkw::chk;

namespace frame {

namespace {

auto fallbackDesc(const VkFormat format) -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::absolute(1, 1),
        .format = format,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    };
}

}  // namespace

FrameFallbacks::FrameFallbacks(const CreateMode mode, const Context* ctx, Bindless* bindless, UploadContext* upload)
{
    for (uint32_t i = 0; i < descs_.size(); ++i) {
        descs_[i] = fallbackDesc(VK_FORMAT_R8G8B8A8_UNORM);
    }
    if (mode == CreateMode::Declare) {
        return;
    }
    assert(ctx != nullptr && bindless != nullptr && upload != nullptr);

    const VkSamplerCreateInfo sci{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                  .magFilter = VK_FILTER_NEAREST,
                                  .minFilter = VK_FILTER_NEAREST,
                                  .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                  .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    sampler_ = vkw::create<vkw::Sampler>(ctx->device.get(), sci, vkCreateSampler);
    samplerSlot_ = bindless->addSampler(sampler_.get());

    create(*ctx, *bindless, *upload, FallbackTexture::White, VK_FORMAT_R8G8B8A8_UNORM, {255, 255, 255, 255});
    create(*ctx, *bindless, *upload, FallbackTexture::Black, VK_FORMAT_R8G8B8A8_UNORM, {0, 0, 0, 255});
    create(*ctx, *bindless, *upload, FallbackTexture::Zero, VK_FORMAT_R8G8B8A8_UNORM, {0, 0, 0, 0});
}

FrameFallbacks::~FrameFallbacks() = default;

void FrameFallbacks::create(const Context& ctx, Bindless& bindless, UploadContext& upload, const FallbackTexture which,
                            const VkFormat format, const std::array<uint8_t, 4>& texel) {
    const auto index = static_cast<uint32_t>(which);
    descs_[index] = fallbackDesc(format);
    Image image = createImage(
        ctx, ImageDesc{.format = format,
                       .extent = {.width = 1, .height = 1, .depth = 1},
                       .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT});
    upload.uploadImage2D(image, std::span<const std::byte>(reinterpret_cast<const std::byte*>(texel.data()), 4));
    sampledSlots_[index] = bindless.addSampled(image.view.get()).value_or(rg::kInvalidHandle);
    images_[index] = std::move(image);
}

auto FrameFallbacks::image(const FallbackTexture which) const -> const Image* {
    const auto& image = images_[static_cast<uint32_t>(which)];
    return image ? &*image : nullptr;
}

auto FrameFallbacks::sampledSlot(const FallbackTexture which) const -> uint32_t {
    return sampledSlots_[static_cast<uint32_t>(which)];
}

auto FrameFallbacks::desc(const FallbackTexture which) const -> rg::TextureDesc {
    return descs_[static_cast<uint32_t>(which)];
}

auto FrameFallbacks::state(const FallbackTexture which) const -> ResourceState {
    (void)which;
    return ResourceState{.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         .access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         .layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         .written = true};
}

}  // namespace frame
