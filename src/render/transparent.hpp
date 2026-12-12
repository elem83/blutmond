#pragma once
#include "core/instance_source.hpp"
#include "frame/frame.hpp"
#include "render/glass_layers.hpp"

#include <algorithm>
#include <cstdint>
#include "frame/resources.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/resources.hpp"
#include "render/transparent_sort.hpp"
#include "shared/transparent.inl"
#include "vkwrapper.hpp"

#include <array>
#include <cstdint>
#include <vector>
#include <volk.h>

class SceneCollection;

struct TransparentRgInputs {
    rg::TextureHandle hdr{};
    rg::TextureHandle depth{};
    rg::TextureHandle gbufDepthHalf{};
    rg::TextureHandle gbufNormalHalf{};
    rg::BufferHandle draws{};
    uint32_t shadowSlot = 0;
    uint32_t shadowScale = 1;
    VkDeviceAddress csmAddress = 0;
    std::array<rg::TextureHandle, 4> csmDepth{};
    std::optional<rg::BufferHandle> csmData;
    uint32_t drawCount = 0;
    bool hasGlass = false;
    bool rtRefraction = false;
    bool rtReflection = false;
    float reflectionCut = 0.4F;
    uint32_t maxTransmissive = 2;
    float thicknessScale = 1.0F;
    float refraction = 1.0F;
    float leakTolerance = 0.15F;
    float maxDistance = 60.0F;
    bool taaTransparent = false;
    rg::TextureHandle glassVelocity{};
    rg::TextureHandle glassReactive{};
};

class Transparent final {
   public:
    explicit Transparent(frame::CreateMode mode);
    Transparent(const Context& ctx, Bindless& bindless, VkFormat hdrFormat);
    ~Transparent();
    Transparent(const Transparent&) = delete;
    auto operator=(const Transparent&) -> Transparent& = delete;
    Transparent(Transparent&&) = delete;
    auto operator=(Transparent&&) -> Transparent& = delete;

    static constexpr auto drawListBytes() -> VkDeviceSize {
        return static_cast<VkDeviceSize>(kMaxTransparentDraws) * sizeof(TransparentDraw);
    }
    static constexpr VkBufferUsageFlags kDrawUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    auto drawDesc() const -> rg::BufferDesc;
    auto drawSlot(uint32_t index) const -> frame::ResourceSlot;

    auto prepare(const SceneCollection& collection, const CameraInfo& camera, uint32_t slot, float lodThreshold,
                 float viewportHeight) -> uint32_t;
    auto prepare(const InstanceSource& source, const CameraInfo& camera, uint32_t slot, float lodThreshold,
                 float viewportHeight) -> uint32_t;

    void record(rg::RenderGraph& graph, const TransparentRgInputs& in, VkDeviceAddress globals, VkExtent2D extent);

   private:
    void createPipelines(const Context& ctx, Bindless& bindless, VkFormat hdrFormat);

    const Context* ctx_ = nullptr;
    Bindless* bindless_ = nullptr;
    std::array<Buffer, kFramesInFlight> draws_{};
    std::array<std::vector<uint8_t>, kFramesInFlight> blendModes_{};
    std::array<uint32_t, kFramesInFlight> maxMeshlets_{};
    vkw::Pipeline copyPipeline_;
    vkw::Pipeline downsamplePipeline_;
    std::array<vkw::Pipeline, 6> glassPipelines_{};
    // Same fragment body, plus the velocity / reactive attachments.
    std::array<vkw::Pipeline, 6> glassPipelinesTaa_{};
    bool meshShaders_ = false;
    vkw::Sampler sampler_;
    uint32_t samplerSlot_ = 0;
};
