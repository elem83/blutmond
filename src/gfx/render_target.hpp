#pragma once

#include "gfx/api/types.hpp"

namespace gfx {

struct RenderTarget {
    const Image* image = nullptr;
    Format format = Format::Undefined;
    Extent2D extent{};
    ImageState finalLayout = ImageState::Present;
    Stage finalStage = Stage::None;
    Access finalAccess = Access::None;
    bool present = false;

    [[nodiscard]] auto valid() const -> bool {
        return image != nullptr && format != Format::Undefined && extent.width != 0 && extent.height != 0;
    }
};

[[nodiscard]] inline auto accessForLayout(ImageState layout) -> Access {
    switch (layout) {
        case ImageState::ShaderReadOnly:
            return Access::ShaderSampledRead;
        case ImageState::TransferSrc:
            return Access::TransferRead;
        case ImageState::TransferDst:
            return Access::TransferWrite;
        case ImageState::ColorAttachment:
            return Access::ColorAttachmentWrite;
        case ImageState::DepthAttachment:
            return Access::DepthStencilAttachmentWrite;
        case ImageState::General:
            return Access::MemoryRead | Access::MemoryWrite;
        default:
            return Access::None;
    }
}

[[nodiscard]] inline auto stageForLayout(ImageState layout) -> Stage {
    switch (layout) {
        case ImageState::ShaderReadOnly:
            return Stage::FragmentShader | Stage::ComputeShader;
        case ImageState::TransferSrc:
        case ImageState::TransferDst:
            return Stage::AllTransfer;
        case ImageState::ColorAttachment:
            return Stage::ColorAttachmentOutput;
        case ImageState::DepthAttachment:
            return Stage::EarlyFragmentTests | Stage::LateFragmentTests;
        case ImageState::General:
            return Stage::AllCommands;
        default:
            return Stage::None;
    }
}

[[nodiscard]] inline auto swapchainTarget(const Image& image, Format format, Extent2D extent) -> RenderTarget {
    return RenderTarget{.image = &image,
                        .format = format,
                        .extent = extent,
                        .finalLayout = ImageState::Present,
                        .finalStage = Stage::None,
                        .finalAccess = Access::None,
                        .present = true};
}

[[nodiscard]] inline auto imageTarget(const Image& image, Format format, Extent2D extent,
                                      ImageState finalLayout = ImageState::ShaderReadOnly) -> RenderTarget {
    return RenderTarget{.image = &image,
                        .format = format,
                        .extent = extent,
                        .finalLayout = finalLayout,
                        .finalStage = stageForLayout(finalLayout),
                        .finalAccess = accessForLayout(finalLayout),
                        .present = false};
}

}

using RenderTarget = gfx::RenderTarget;
using gfx::accessForLayout;
using gfx::stageForLayout;
using gfx::swapchainTarget;
using gfx::imageTarget;
