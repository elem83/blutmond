#pragma once
#include <cstdint>

#include <volk.h>

// `format` must be blit compatible with the LDR image (R8G8B8A8_UNORM): R8G8B8A8_* or B8G8R8A8_*.
// a target of a different extent is scaled into (linear-filtered when the format allows).
struct RenderTarget {
    VkImage image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    VkImageLayout finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkPipelineStageFlags2 finalStage = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 finalAccess = 0;
    bool present = false;

    [[nodiscard]] auto valid() const -> bool {
        return image != VK_NULL_HANDLE && format != VK_FORMAT_UNDEFINED && extent.width != 0 && extent.height != 0;
    }
};

[[nodiscard]] inline auto accessForLayout(const VkImageLayout layout) -> VkAccessFlags2 {
    switch (layout) {
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
            return VK_ACCESS_2_SHADER_READ_BIT;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
            return VK_ACCESS_2_TRANSFER_READ_BIT;
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            return VK_ACCESS_2_TRANSFER_WRITE_BIT;
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            return VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
            return VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        case VK_IMAGE_LAYOUT_GENERAL:
            return VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        default:
            return 0;
    }
}

[[nodiscard]] inline auto stageForLayout(const VkImageLayout layout) -> VkPipelineStageFlags2 {
    switch (layout) {
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
            return VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            return VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            return VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
            return VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        case VK_IMAGE_LAYOUT_GENERAL:
            return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        default:
            return VK_PIPELINE_STAGE_2_NONE;
    }
}

[[nodiscard]] inline auto swapchainTarget(const VkImage image, const VkFormat format, const VkExtent2D extent)
    -> RenderTarget {
    return RenderTarget{.image = image,
                        .format = format,
                        .extent = extent,
                        .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                        .finalStage = VK_PIPELINE_STAGE_2_NONE,
                        .finalAccess = 0,
                        .present = true};
}

[[nodiscard]] inline auto imageTarget(const VkImage image, const VkFormat format, const VkExtent2D extent,
                                      const VkImageLayout finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
    -> RenderTarget {
    return RenderTarget{.image = image,
                        .format = format,
                        .extent = extent,
                        .finalLayout = finalLayout,
                        .finalStage = stageForLayout(finalLayout),
                        .finalAccess = accessForLayout(finalLayout),
                        .present = false};
}
