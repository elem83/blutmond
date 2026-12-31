#include "render/fsr_upscaler.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <print>
#include <vector>

auto fsrRenderExtent(gfx::Extent2D displayExtent, UpscalerMode mode, FsrQuality quality) -> gfx::Extent2D {
    if (mode == UpscalerMode::Off || quality == FsrQuality::NativeAA) {
        return displayExtent;
    }
    float ratio = 1.5F;
    switch (quality) {
        case FsrQuality::NativeAA: ratio = 1.0F; break;
        case FsrQuality::Quality: ratio = 1.5F; break;
        case FsrQuality::Balanced: ratio = 1.7F; break;
        case FsrQuality::Performance: ratio = 2.0F; break;
        case FsrQuality::UltraPerformance: ratio = 3.0F; break;
    }
    const auto even = [](uint32_t v) -> uint32_t {
        v = std::max(2U, v);
        return v & ~1U;
    };
    return {
        .width = even(static_cast<uint32_t>(static_cast<float>(displayExtent.width) / ratio)),
        .height = even(static_cast<uint32_t>(static_cast<float>(displayExtent.height) / ratio)),
    };
}

#if defined(BLUTMOND_BACKEND_VULKAN) && defined(BLUTMOND_HAS_FFX_API)
#include "gfx/backend/vulkan/command_encoder_vulkan.hpp"
#include "gfx/backend/vulkan/context_vulkan.hpp"
#include "gfx/backend/vulkan/mapping.hpp"

#include <ffx_api.h>
#include <ffx_api_loader.h>
#include <ffx_api_types.h>
#include <ffx_upscale.h>
#include <vk/ffx_api_vk.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

constexpr uint64_t kFsr4VersionId = 0xf5a5ca1e01001002ULL;
constexpr gfx::Format kFsrOutputFormat = gfx::Format::R16G16B16A16Sfloat;

auto qualityName(FsrQuality q) -> const char* {
    switch (q) {
        case FsrQuality::NativeAA: return "nativeaa";
        case FsrQuality::Quality: return "quality";
        case FsrQuality::Balanced: return "balanced";
        case FsrQuality::Performance: return "performance";
        case FsrQuality::UltraPerformance: return "ultra-performance";
    }
    return "quality";
}

auto openLib(const std::filesystem::path& path) -> void* {
#if defined(_WIN32)
    return static_cast<void*>(LoadLibraryW(path.c_str()));
#else
    return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

void closeLib(void* module) {
    if (module == nullptr) {
        return;
    }
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(module));
#else
    dlclose(module);
#endif
}

auto candidateLibraryPaths() -> std::vector<std::filesystem::path> {
    std::vector<std::filesystem::path> paths;
    if (const char* env = std::getenv("BLUTMOND_FSR4_LIB"); env != nullptr && env[0] != '\0') {
        paths.emplace_back(env);
    }
#if defined(_WIN32)
    constexpr const char* kName = "amd_fidelityfx_upscaler_vk.dll";
    paths.emplace_back(kName);
    paths.emplace_back("third_party/ffx-linux/Kits/FidelityFX/signedbin/" + std::string{kName});
    paths.emplace_back("../ffx-linux/Kits/FidelityFX/signedbin/" + std::string{kName});
#else
    constexpr const char* kName = "amd_fidelityfx_upscaler_vk.so";
    paths.emplace_back(kName);
    paths.emplace_back(std::filesystem::current_path() / kName);
    paths.emplace_back(std::filesystem::current_path() / "third_party/ffx-linux/build" / kName);
    paths.emplace_back(std::filesystem::current_path() / "build" / kName);
    paths.emplace_back("../ffx-linux/build/" + std::string{kName});
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        const std::filesystem::path h{home};
        paths.emplace_back(h / "projects/ffx-linux/build" / kName);
    }
#endif
    return paths;
}

auto makeFfxResource(const gfx::Image& image, uint32_t ffxState, bool uav) -> FfxApiResource {
    const VkImage raw = gfx::backend::vulkan::vkImage(image);
    const VkFormat fmt = gfx::backend::vulkan::toVkFormat(image.desc.format);
    FfxApiResourceDescription desc{};
    desc.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
    desc.format = ffxApiGetSurfaceFormatVK(fmt);
    desc.width = image.desc.extent.width;
    desc.height = image.desc.extent.height;
    desc.depth = 1;
    desc.mipCount = image.desc.mips;
    desc.flags = FFX_API_RESOURCE_FLAGS_NONE;
    desc.usage = uav ? FFX_API_RESOURCE_USAGE_UAV : FFX_API_RESOURCE_USAGE_READ_ONLY;
    return ffxApiGetResourceVK(reinterpret_cast<void*>(raw), desc, ffxState);
}

}

FsrUpscaler::FsrUpscaler(frame::CreateMode mode, gfx::Extent2D renderExtent, gfx::Extent2D displayExtent)
    : renderExtent_(renderExtent), displayExtent_(displayExtent) {
    assert(mode == frame::CreateMode::Declare);
    output_.desc = {
        .format = kFsrOutputFormat,
        .extent = {.width = displayExtent.width, .height = displayExtent.height, .depth = 1},
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
    };
}

FsrUpscaler::FsrUpscaler(const Context& ctx, Bindless& bindless, gfx::Extent2D renderExtent,
                         gfx::Extent2D displayExtent, UpscalerMode mode, FsrQuality quality)
    : ctx_(&ctx), bindless_(&bindless), renderExtent_(renderExtent), displayExtent_(displayExtent), activeQuality_(quality) {
    output_ = createImage(
        ctx,
        {
            .format = kFsrOutputFormat,
            .extent = {.width = displayExtent.width, .height = displayExtent.height, .depth = 1},
            .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
        });
    outputSampled_ = bindless.addSampled(output_.view).value_or(0);
    outputStorage_ = bindless.addStorage(output_.view).value_or(0);
    const ShaderModule copyMod = loadShader(ctx, "fsr_copy_depth");
    copyDepthPipeline_ = createComputePipeline(ctx, bindless, copyMod, "fsrCopyDepth", false);
    if (mode != UpscalerMode::Off && loadLibrary()) {
        createContext(renderExtent, displayExtent, mode, quality);
    }
}

FsrUpscaler::~FsrUpscaler() {
    destroyContext();
    delete static_cast<ffxFunctions*>(funcs_);
    funcs_ = nullptr;
    closeLib(module_);
    module_ = nullptr;
    if (bindless_ != nullptr) {
        bindless_->removeStorage(outputStorage_);
        bindless_->remove(outputSampled_);
        outputStorage_ = 0;
        outputSampled_ = 0;
    }
}

auto FsrUpscaler::loadLibrary() -> bool {
    if (loaded_) {
        return module_ != nullptr;
    }
    loaded_ = true;
    if (ctx_ == nullptr || !ctx_->features.fsr4Supported) {
        std::println(stderr, "fsr: device lacks required Vulkan features for FSR4");
    }
    for (const auto& candidate : candidateLibraryPaths()) {
        std::error_code ec;
        if (!std::filesystem::exists(candidate, ec)) {
            continue;
        }
        void* mod = openLib(candidate);
        if (mod == nullptr) {
            continue;
        }
        auto* f = new ffxFunctions{};
        ffxLoadFunctions(f, mod);
        if (f->CreateContext == nullptr || f->DestroyContext == nullptr || f->Dispatch == nullptr ||
            f->Query == nullptr) {
            delete f;
            closeLib(mod);
            continue;
        }
        module_ = mod;
        funcs_ = f;
        break;
    }
    if (module_ == nullptr || funcs_ == nullptr) {
        return false;
    }

    auto* f = static_cast<ffxFunctions*>(funcs_);
    auto& impl = gfx::vulkanImpl(*ctx_);
    VkDeviceContext vkDevCtx{};
    vkDevCtx.vkDevice = impl.device.get();
    vkDevCtx.vkPhysicalDevice = impl.phys;
    vkDevCtx.vkDeviceProcAddr = vkGetDeviceProcAddr;
    ffxQueryDescGetVersions verDesc{};
    verDesc.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    verDesc.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    verDesc.device = &vkDevCtx;
    uint64_t count = 0;
    verDesc.outputCount = &count;
    if (f->Query(nullptr, &verDesc.header) != FFX_API_RETURN_OK || count == 0) {
        return false;
    }
    std::vector<uint64_t> ids(count);
    std::vector<const char*> names(count);
    verDesc.versionIds = ids.data();
    verDesc.versionNames = names.data();
    if (f->Query(nullptr, &verDesc.header) != FFX_API_RETURN_OK) {
        return false;
    }
    for (uint64_t i = 0; i < count; ++i) {
        std::println(stderr, "fsr: version[{}] id=0x{:016x} name={}", i, ids[i], names[i] != nullptr ? names[i] : "");
        if (ids[i] == kFsr4VersionId) {
            fsr4VersionId_ = ids[i];
        } else if (names[i] != nullptr && std::strstr(names[i], "3.") != nullptr && fsr3VersionId_ == 0) {
            fsr3VersionId_ = ids[i];
        } else if (fsr3VersionId_ == 0 && ids[i] != kFsr4VersionId) {
            fsr3VersionId_ = ids[i];
        }
    }
    return fsr4VersionId_ != 0 || fsr3VersionId_ != 0;
}

auto FsrUpscaler::createContext(gfx::Extent2D renderExtent, gfx::Extent2D displayExtent, UpscalerMode mode,
                                FsrQuality quality) -> bool {
    if (funcs_ == nullptr || ctx_ == nullptr) {
        return false;
    }
    destroyContext();

    uint64_t chosenId = 0;
    UpscalerMode chosenMode = UpscalerMode::Off;
    if (mode == UpscalerMode::Fsr4 && ctx_->features.fsr4Supported && fsr4VersionId_ != 0) {
        chosenId = fsr4VersionId_;
        chosenMode = UpscalerMode::Fsr4;
    } else if (fsr3VersionId_ != 0) {
        chosenId = fsr3VersionId_;
        chosenMode = UpscalerMode::Fsr3;
    } else if (ctx_->features.fsr4Supported && fsr4VersionId_ != 0) {
        chosenId = fsr4VersionId_;
        chosenMode = UpscalerMode::Fsr4;
    } else {
        return false;
    }

    auto* f = static_cast<ffxFunctions*>(funcs_);
    auto& impl = gfx::vulkanImpl(*ctx_);

    ffxCreateBackendVKDesc backendDesc{};
    backendDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    backendDesc.deviceContext.vkDevice = impl.device.get();
    backendDesc.deviceContext.vkPhysicalDevice = impl.phys;
    backendDesc.deviceContext.vkDeviceProcAddr = vkGetDeviceProcAddr;

    ffxOverrideVersion versionDesc{};
    versionDesc.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
    versionDesc.versionId = chosenId;
    backendDesc.header.pNext = &versionDesc.header;

    ffxCreateContextDescUpscale upscaleDesc{};
    upscaleDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    upscaleDesc.header.pNext = &backendDesc.header;
    upscaleDesc.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_DEPTH_INVERTED |
                        FFX_UPSCALE_ENABLE_DEPTH_INFINITE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    upscaleDesc.maxRenderSize = {renderExtent.width, renderExtent.height};
    upscaleDesc.maxUpscaleSize = {displayExtent.width, displayExtent.height};

    ffxContext handle = nullptr;
    const ffxReturnCode_t rc = f->CreateContext(&handle, &upscaleDesc.header, nullptr);
    if (rc != FFX_API_RETURN_OK || handle == nullptr) {
        if (chosenMode == UpscalerMode::Fsr4 && fsr3VersionId_ != 0) {
            versionDesc.versionId = fsr3VersionId_;
            const ffxReturnCode_t rc2 = f->CreateContext(&handle, &upscaleDesc.header, nullptr);
            if (rc2 != FFX_API_RETURN_OK || handle == nullptr) {
                return false;
            }
            chosenMode = UpscalerMode::Fsr3;
            chosenId = fsr3VersionId_;
        } else {
            return false;
        }
    }

    ffxContext_ = handle;
    contextValid_ = true;
    activeMode_ = chosenMode;
    activeQuality_ = quality;
    providerName_ = chosenMode == UpscalerMode::Fsr4 ? "FSR4" : "FSR3";
    std::println(stderr, "fsr: initialized {} upscaler ({}x{} -> {}x{}, preset {})", providerName_,
                 renderExtent.width, renderExtent.height, displayExtent.width, displayExtent.height,
                 qualityName(quality));
    return true;
}

void FsrUpscaler::destroyContext() {
    if (ffxContext_ != nullptr && funcs_ != nullptr) {
        auto* f = static_cast<ffxFunctions*>(funcs_);
        ffxContext handle = ffxContext_;
        f->DestroyContext(&handle, nullptr);
    }
    ffxContext_ = nullptr;
    contextValid_ = false;
    activeMode_ = UpscalerMode::Off;
}

void FsrUpscaler::setExtents(gfx::Extent2D renderExtent, gfx::Extent2D displayExtent) {
    renderExtent_ = renderExtent;
    displayExtent_ = displayExtent;
    if (bindless_ != nullptr && ctx_ != nullptr) {
        bindless_->removeStorage(outputStorage_);
        bindless_->remove(outputSampled_);
        output_ = createImage(
            *ctx_,
            {
                .format = kFsrOutputFormat,
                .extent = {.width = displayExtent.width, .height = displayExtent.height, .depth = 1},
                .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
            });
        outputSampled_ = bindless_->addSampled(output_.view).value_or(0);
        outputStorage_ = bindless_->addStorage(output_.view).value_or(0);
        if (module_ != nullptr && activeMode_ != UpscalerMode::Off) {
            createContext(renderExtent, displayExtent, activeMode_, activeQuality_);
        }
    }
}

void FsrUpscaler::resize(gfx::Extent2D displayExtent) {
    const gfx::Extent2D ren = activeMode_ != UpscalerMode::Off
                                  ? fsrRenderExtent(displayExtent, activeMode_, activeQuality_)
                                  : displayExtent;
    setExtents(ren, displayExtent);
}

auto FsrUpscaler::available() const -> bool {
    return contextValid_ && ffxContext_ != nullptr;
}

auto FsrUpscaler::activeMode() const -> UpscalerMode {
    return activeMode_;
}

auto FsrUpscaler::providerName() const -> const std::string& {
    return providerName_;
}

auto FsrUpscaler::renderResolution(gfx::Extent2D displayExtent, FsrQuality quality) const -> gfx::Extent2D {
    return fsrRenderExtent(displayExtent, activeMode_ != UpscalerMode::Off ? activeMode_ : UpscalerMode::Fsr4,
                           quality);
}

auto FsrUpscaler::outputDesc() const -> rg::TextureDesc {
    return {
        .size = rg::SizeSpec::absolute(displayExtent_.width, displayExtent_.height),
        .format = kFsrOutputFormat,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
    };
}

auto FsrUpscaler::depthR32Desc() const -> rg::TextureDesc {
    return {
        .size = rg::SizeSpec::absolute(renderExtent_.width, renderExtent_.height),
        .format = gfx::Format::R32Sfloat,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled,
    };
}

auto FsrUpscaler::record(rg::RenderGraph& graph, rg::TextureHandle color, rg::TextureHandle depth,
                         rg::TextureHandle motionVectors, rg::TextureHandle reactive,
                         const FsrUpscalerFrameParams& params) -> rg::TextureHandle {
    const rg::TextureHandle depthR32 = graph.createTexture(depthR32Desc(), "tail.fsr_depth_r32f");
    const rg::TextureHandle out = graph.createTexture(outputDesc(), "tail.fsr_output");

    constexpr gfx::Stage kCompute = gfx::Stage::ComputeShader;
    {
        rg::PassUsageVisitor u;
        u.texture(depth, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                  gfx::ImageState::ShaderReadOnly, kDepthAll);
        u.texture(depthR32, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                  gfx::ImageState::General, kColorAll);
        graph.addPass("fsr_copy_depth", std::move(u),
                      [this, depth, depthR32](gfx::CommandEncoder& encoder, const rg::PassContext& ctx) {
                          struct FsrCopyDepthPush {
                              uint32_t src_slot;
                              uint32_t dst_slot;
                              uint32_t width;
                              uint32_t height;
                          };
                          const gfx::Extent2D ext = ctx.extent(depth);
                          const FsrCopyDepthPush pc{
                              .src_slot = ctx.sampledSlot(depth),
                              .dst_slot = ctx.storageSlot(depthR32),
                              .width = ext.width,
                              .height = ext.height,
                          };
                          encoder.bindBindless(gfx::BindPoint::Compute);
                          encoder.bindPipeline(copyDepthPipeline_);
                          encoder.pushConstants({reinterpret_cast<const std::byte*>(&pc), sizeof(pc)});
                          encoder.dispatch((ext.width + 7U) / 8U, (ext.height + 7U) / 8U, 1U);
                      });
    }

    rg::PassUsageVisitor usages;
    usages.texture(color, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                   gfx::ImageState::ShaderReadOnly, kColorAll);
    usages.texture(depthR32, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                   gfx::ImageState::ShaderReadOnly, kColorAll);
    usages.texture(motionVectors, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                   gfx::ImageState::ShaderReadOnly, kColorAll);
    if (reactive) {
        usages.texture(reactive, rg::UsageMode::Read, kCompute, gfx::Access::ShaderSampledRead,
                       gfx::ImageState::ShaderReadOnly, kColorAll);
    }
    usages.texture(out, rg::UsageMode::Write, kCompute, gfx::Access::ShaderStorageWrite,
                   gfx::ImageState::General, kColorAll);

    graph.addPass(
        "fsr_upscale", std::move(usages),
        [this, color, depthR32, motionVectors, reactive, out, params](gfx::CommandEncoder& encoder,
                                                                      const rg::PassContext& ctx) {
            if (!contextValid_ || ffxContext_ == nullptr || funcs_ == nullptr) {
                return;
            }
            auto* f = static_cast<ffxFunctions*>(funcs_);
            auto& vkEnc = static_cast<gfx::backend::vulkan::VulkanCommandEncoder&>(encoder);
            const gfx::Extent2D renderExt = ctx.extent(color);
            const gfx::Extent2D outExt = ctx.extent(out);

            ffxDispatchDescUpscale dispatch{};
            dispatch.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
            dispatch.commandList = reinterpret_cast<void*>(vkEnc.cmd());
            dispatch.color = makeFfxResource(ctx.image(color), FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
            dispatch.depth = makeFfxResource(ctx.image(depthR32), FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
            dispatch.motionVectors =
                makeFfxResource(ctx.image(motionVectors), FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
            if (reactive) {
                dispatch.reactive =
                    makeFfxResource(ctx.image(reactive), FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
            }
            dispatch.output = makeFfxResource(ctx.image(out), FFX_API_RESOURCE_STATE_UNORDERED_ACCESS, true);
            dispatch.jitterOffset = {-params.jitterOffset.x, -params.jitterOffset.y};
            dispatch.frameTimeDelta = params.frameTimeDeltaMs;
            dispatch.reset = params.reset;
            if (const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>(); rt != nullptr) {
                dispatch.jitterOffset = {-rt->taa.jitterX, -rt->taa.jitterY};
                dispatch.frameTimeDelta = rt->dt * 1000.0F;
                dispatch.reset = rt->taa.reset;
            }
            dispatch.motionVectorScale = {params.motionVectorScale.x, params.motionVectorScale.y};
            dispatch.renderSize = {renderExt.width, renderExt.height};
            dispatch.upscaleSize = {outExt.width, outExt.height};
            dispatch.enableSharpening = params.sharpness > 0.0F;
            dispatch.sharpness = params.sharpness;
            dispatch.preExposure = 1.0F;
            dispatch.cameraNear = params.cameraNear;
            dispatch.cameraFar = params.cameraFar;
            dispatch.cameraFovAngleVertical = params.cameraFovVertical;
            dispatch.viewSpaceToMetersFactor = 1.0F;
            f->Dispatch(reinterpret_cast<ffxContext*>(&ffxContext_), &dispatch.header);
        });
    return out;
}

#else

FsrUpscaler::FsrUpscaler(frame::CreateMode mode, gfx::Extent2D renderExtent, gfx::Extent2D displayExtent)
    : renderExtent_(renderExtent), displayExtent_(displayExtent) {
    assert(mode == frame::CreateMode::Declare);
    output_.desc = {
        .format = gfx::Format::R16G16B16A16Sfloat,
        .extent = {.width = displayExtent.width, .height = displayExtent.height, .depth = 1},
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
    };
}

FsrUpscaler::FsrUpscaler(const Context& /*ctx*/, Bindless& /*bindless*/, gfx::Extent2D renderExtent,
                         gfx::Extent2D displayExtent, UpscalerMode /*mode*/, FsrQuality /*quality*/)
    : renderExtent_(renderExtent), displayExtent_(displayExtent) {}

FsrUpscaler::~FsrUpscaler() = default;

auto FsrUpscaler::loadLibrary() -> bool {
    return false;
}

auto FsrUpscaler::createContext(gfx::Extent2D /*renderExtent*/, gfx::Extent2D /*displayExtent*/, UpscalerMode /*mode*/,
                                FsrQuality /*quality*/) -> bool {
    return false;
}

void FsrUpscaler::destroyContext() {}

void FsrUpscaler::setExtents(gfx::Extent2D renderExtent, gfx::Extent2D displayExtent) {
    renderExtent_ = renderExtent;
    displayExtent_ = displayExtent;
}

void FsrUpscaler::resize(gfx::Extent2D extent) {
    renderExtent_ = extent;
    displayExtent_ = extent;
}

auto FsrUpscaler::available() const -> bool {
    return false;
}

auto FsrUpscaler::activeMode() const -> UpscalerMode {
    return UpscalerMode::Off;
}

auto FsrUpscaler::providerName() const -> const std::string& {
    return providerName_;
}

auto FsrUpscaler::renderResolution(gfx::Extent2D displayExtent, FsrQuality quality) const -> gfx::Extent2D {
    return fsrRenderExtent(displayExtent, UpscalerMode::Off, quality);
}

auto FsrUpscaler::outputDesc() const -> rg::TextureDesc {
    return {
        .size = rg::SizeSpec::absolute(displayExtent_.width, displayExtent_.height),
        .format = gfx::Format::R16G16B16A16Sfloat,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferSrc,
    };
}

auto FsrUpscaler::depthR32Desc() const -> rg::TextureDesc {
    return {
        .size = rg::SizeSpec::absolute(renderExtent_.width, renderExtent_.height),
        .format = gfx::Format::R32Sfloat,
        .usage = gfx::ImageUsage::Storage | gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst,
    };
}

auto FsrUpscaler::record(rg::RenderGraph& /*graph*/, rg::TextureHandle color, rg::TextureHandle /*depth*/,
                         rg::TextureHandle /*motionVectors*/, rg::TextureHandle /*reactive*/,
                         const FsrUpscalerFrameParams& /*params*/) -> rg::TextureHandle {
    return color;
}

#endif
