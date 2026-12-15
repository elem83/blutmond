#include "frame/fallbacks.hpp"

#include <cassert>
#include <cstddef>
#include <span>

namespace frame {

namespace {

auto fallbackDesc(const gfx::Format format) -> rg::TextureDesc {
    return rg::TextureDesc{
        .size = rg::SizeSpec::absolute(1, 1),
        .format = format,
        .mipLevels = 1,
        .arrayLayers = 1,
        .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst,
    };
}

}  // namespace

FrameFallbacks::FrameFallbacks(const CreateMode mode, const Context* ctx, Bindless* bindless, UploadContext* upload)
{
    for (uint32_t i = 0; i < descs_.size(); ++i) {
        descs_[i] = fallbackDesc(gfx::Format::R8G8B8A8Unorm);
    }
    if (mode == CreateMode::Declare) {
        return;
    }
    assert(ctx != nullptr && bindless != nullptr && upload != nullptr);

    const SamplerDesc sci{
                                  .magFilter = gfx::Filter::Nearest,
                                  .minFilter = gfx::Filter::Nearest,
                                  .mipmapMode = gfx::MipmapMode::Nearest,
                                  .addressU = gfx::AddressMode::ClampToEdge,
                                  .addressV = gfx::AddressMode::ClampToEdge,
                                  .addressW = gfx::AddressMode::ClampToEdge};
    sampler_ = createSampler(*ctx, sci);
    samplerSlot_ = bindless->addSampler(sampler_);

    create(*ctx, *bindless, *upload, FallbackTexture::White, gfx::Format::R8G8B8A8Unorm, {255, 255, 255, 255});
    create(*ctx, *bindless, *upload, FallbackTexture::Black, gfx::Format::R8G8B8A8Unorm, {0, 0, 0, 255});
    create(*ctx, *bindless, *upload, FallbackTexture::Zero, gfx::Format::R8G8B8A8Unorm, {0, 0, 0, 0});
}

FrameFallbacks::~FrameFallbacks() = default;

void FrameFallbacks::create(const Context& ctx, Bindless& bindless, UploadContext& upload, const FallbackTexture which,
                            const gfx::Format format, const std::array<uint8_t, 4>& texel) {
    const auto index = static_cast<uint32_t>(which);
    descs_[index] = fallbackDesc(format);
    Image image = createImage(
        ctx, ImageDesc{.format = format,
                       .extent = {.width = 1, .height = 1, .depth = 1},
                       .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst});
    upload.uploadImage2D(image, std::span<const std::byte>(reinterpret_cast<const std::byte*>(texel.data()), 4));
    sampledSlots_[index] = bindless.addSampled(image.view).value_or(rg::kInvalidHandle);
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
    return ResourceState{.stage = gfx::Stage::AllCommands,
                         .access = gfx::Access::ShaderSampledRead,
                         .layout = gfx::ImageState::ShaderReadOnly,
                         .written = true};
}

}  // namespace frame
