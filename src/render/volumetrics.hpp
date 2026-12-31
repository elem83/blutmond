#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include "frame/frame.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/resources.hpp"
#include "gfx/swapchain.hpp"
#include "render/shading.hpp"
#include "render/volumetric_math.hpp"
#include "shared/volumetrics.inl"
#include "vkwrapper.hpp"

class Brixelizer;

inline constexpr gfx::Format kVolumetricFormat = gfx::Format::R16G16B16A16Sfloat;

struct VolumetricRgInputs {
    rg::TextureHandle depth{};
    rg::TextureHandle hdr{};
    std::optional<rg::TextureHandle> hiz;
    std::optional<rg::BufferHandle> lights;
    std::optional<rg::BufferHandle> tlas;
    std::optional<rg::BufferHandle> csmData;
    std::array<rg::TextureHandle, 4> csmDepth{};
    const Brixelizer* brixelizer = nullptr;
};

class Volumetrics final : public ScreenResources {
   public:
    Volumetrics(const Context& ctx, Bindless& bindless, const volumetric::Settings& settings, gfx::Format hdrFormat);
    Volumetrics(frame::CreateMode mode, const volumetric::Settings& settings, gfx::Format hdrFormat);
    ~Volumetrics() override;

    void resize(gfx::Extent2D extent) override;
    void resetHistory();

    auto gridSize() const -> glm::uvec3 {
        return grid_;
    }

    auto scatterDesc() const -> rg::TextureDesc;
    auto integratedDesc() const -> rg::TextureDesc;

    auto scatterImage(uint32_t parity) const -> const Image& {
        return scatter_[parity & 1U];
    }
    auto integratedImage() const -> const Image& {
        return integrated_;
    }
    auto scatterSampledSlot(uint32_t parity) const -> uint32_t {
        return scatterSampledSlots_[parity & 1U];
    }
    auto scatterStorageSlot(uint32_t parity) const -> uint32_t {
        return scatterStorageSlots_[parity & 1U];
    }
    auto integratedSampledSlot() const -> uint32_t {
        return integratedSampledSlot_;
    }
    auto integratedStorageSlot() const -> uint32_t {
        return integratedStorageSlot_;
    }
    auto samplerSlot() const -> uint32_t {
        return samplerSlot_;
    }

    auto prepare(uint32_t ringSlot, uint64_t frameIndex, float nearZ, bool useRtShadows, bool useHiz,
                 DeviceRef<CsmData> csm, const volumetric::Settings& settings,
                 std::span<const FogVolume> volumes) -> DeviceRef<VolumetricData>;

    void record(rg::RenderGraph& graph, rg::TextureHandle scatterHist, rg::TextureHandle scatterWrite,
                rg::TextureHandle integrated, const VolumetricRgInputs& in, DeviceRef<GlobalData> globals,
                DeviceRef<VolumetricData> data, uint32_t histParity, gfx::Extent2D renderExtent);

   private:
    const Context* ctx_ = nullptr;
    Bindless* bindless_ = nullptr;
    glm::uvec3 grid_{VOLUMETRIC_DEFAULT_X, VOLUMETRIC_DEFAULT_Y, VOLUMETRIC_DEFAULT_Z};
    gfx::Format hdrFormat_ = kHdrPreferredFormat;
    bool historyValid_ = false;
    bool hasRayQuery_ = false;

    std::array<Image, 2> scatter_{};
    std::array<uint32_t, 2> scatterSampledSlots_{0, 0};
    std::array<uint32_t, 2> scatterStorageSlots_{0, 0};
    Image integrated_{};
    uint32_t integratedSampledSlot_ = 0;
    uint32_t integratedStorageSlot_ = 0;

    std::array<Buffer, kFramesInFlight> dataBuffers_{};
    std::array<uint32_t, kFramesInFlight> dataSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};
    std::array<Buffer, kFramesInFlight> volumeBuffers_{};
    std::array<uint32_t, kFramesInFlight> volumeSlots_{0xFFFFFFFFU, 0xFFFFFFFFU};

    Sampler sampler_{};
    uint32_t samplerSlot_ = 0;

    Pipeline injectPipeline_{};
    Pipeline integratePipeline_{};
    Pipeline applyPipeline_{};
    Pipeline applyPipelineF16_{};
};
