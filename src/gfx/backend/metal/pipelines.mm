#include "core/platform_paths.hpp"
#include "gfx/backend/metal/command_encoder_metal.hpp"
#include "gfx/backend/metal/mapping.hpp"
#include "gfx/bindless.hpp"
#include "gfx/pipelines.hpp"
#include "metal_layouts.hpp"

#include <filesystem>
#include <fstream>
#include <print>
#include <unordered_set>

namespace gfx {
namespace {

using namespace backend::metal;

struct MetalShaderModuleImpl {
    std::string stem;
};

auto moduleStem(const ShaderModule& module) -> const std::string& {
    return static_cast<const MetalShaderModuleImpl*>(module.impl.get())->stem;
}

auto loadLibrary(const Context& ctx, const std::string& stem, const char* entry) -> id<MTLLibrary> {
    auto& impl = metalImpl(ctx);
    const std::string path = (shaderDir() / (stem + "__" + entry + ".metallib")).string();
    {
        std::lock_guard lock(impl.libraryMutex);
        const auto it = impl.libraries.find(path);
        if (it != impl.libraries.end()) {
            return it->second;
        }
    }
    NSError* error = nil;
    id<MTLLibrary> library = [impl.device newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&error];
    if (library == nil) {
        std::println(stderr, "metal: failed to load library {}: {}", path,
                     error != nil ? [[error localizedDescription] UTF8String] : "?");
        return nil;
    }
    std::lock_guard lock(impl.libraryMutex);
    impl.libraries.emplace(path, library);
    return library;
}

auto findFunction(id<MTLLibrary> library, const char* entry) -> id<MTLFunction> {
    if (library == nil) {
        return nil;
    }
    id<MTLFunction> fn = [library newFunctionWithName:@(entry)];
    if (fn != nil) {
        return fn;
    }
    fn = [library newFunctionWithName:@((std::string(entry) + "0").c_str())];
    if (fn != nil) {
        return fn;
    }
    for (NSString* name in [library functionNames]) {
        if ([name hasPrefix:@(entry)]) {
            return [library newFunctionWithName:name];
        }
    }
    std::println(stderr, "metal: function '{}' not found in library ({} functions)", entry,
                 static_cast<unsigned long>([[library functionNames] count]));
    return nil;
}

auto makePipelineHandle(MetalPipelineImpl impl) -> Pipeline {
    Pipeline out;
    out.impl = std::shared_ptr<void>(new MetalPipelineImpl(std::move(impl)),
                                     [](void* p) { delete static_cast<MetalPipelineImpl*>(p); });
    return out;
}

auto blendFactor(BlendFactor factor) -> MTLBlendFactor {
    switch (factor) {
        case BlendFactor::Zero: return MTLBlendFactorZero;
        case BlendFactor::One: return MTLBlendFactorOne;
        case BlendFactor::SrcAlpha: return MTLBlendFactorSourceAlpha;
        case BlendFactor::OneMinusSrcAlpha: return MTLBlendFactorOneMinusSourceAlpha;
        case BlendFactor::DstColor: return MTLBlendFactorDestinationColor;
        case BlendFactor::DstAlpha: return MTLBlendFactorDestinationAlpha;
    }
    return MTLBlendFactorOne;
}

auto blendOp(BlendOp op) -> MTLBlendOperation {
    switch (op) {
        case BlendOp::Add: return MTLBlendOperationAdd;
        case BlendOp::Subtract: return MTLBlendOperationSubtract;
        case BlendOp::ReverseSubtract: return MTLBlendOperationReverseSubtract;
        case BlendOp::Min: return MTLBlendOperationMin;
        case BlendOp::Max: return MTLBlendOperationMax;
    }
    return MTLBlendOperationAdd;
}

void applyBlend(MTL4RenderPipelineColorAttachmentDescriptor* attachment, const BlendDesc& blend) {
    attachment.blendingState = blend.enable ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
    attachment.sourceRGBBlendFactor = blendFactor(blend.srcColor);
    attachment.destinationRGBBlendFactor = blendFactor(blend.dstColor);
    attachment.rgbBlendOperation = blendOp(blend.colorOp);
    attachment.sourceAlphaBlendFactor = blendFactor(blend.srcAlpha);
    attachment.destinationAlphaBlendFactor = blendFactor(blend.dstAlpha);
    attachment.alphaBlendOperation = blendOp(blend.alphaOp);
    attachment.writeMask = static_cast<MTLColorWriteMask>(blend.writeMask);
}

auto makeFunctionDescriptor(id<MTLLibrary> library, id<MTLFunction> fn) -> MTL4LibraryFunctionDescriptor* {
    if (library == nil || fn == nil) {
        return nil;
    }
    MTL4LibraryFunctionDescriptor* desc = [MTL4LibraryFunctionDescriptor new];
    desc.name = [fn name];
    desc.library = library;
    return desc;
}

}  // namespace

auto shaderDirSlot() -> std::filesystem::path& {
    static std::filesystem::path dir;
    return dir;
}

auto shaderDir() -> std::filesystem::path {
    const std::filesystem::path& override = shaderDirSlot();
    if (!override.empty()) {
        return override;
    }
    return executablePath().parent_path() / "shaders";
}

void setShaderDir(std::filesystem::path dir) {
    shaderDirSlot() = std::move(dir);
}

auto loadShader(const Context& ctx, std::string_view name) -> ShaderModule {
    std::string stem(name);
    if (!ctx.features.rayQuery) {
        const std::filesystem::path raster = shaderDir() / (stem + ".raster.spv");
        std::error_code ec;
        if (std::filesystem::exists(raster, ec)) {
            stem += ".raster";
        }
    }
    ShaderModule out;
    out.impl = std::shared_ptr<void>(new MetalShaderModuleImpl{stem},
                                     [](void* p) { delete static_cast<MetalShaderModuleImpl*>(p); });
    return out;
}

auto createShaderModule(const Context& ctx, std::span<const uint32_t> spirv) -> ShaderModule {
    (void)ctx;
    (void)spirv;
    // Runtime SPIR-V cannot be loaded directly by Metal; project shaders are Vulkan-only for now
    // (the caller falls back to the built-in passes when the module is empty).
    return {};
}

auto createComputePipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                           const char* entry, bool subgroup32) -> Pipeline {
    (void)bindless;
    (void)subgroup32;
    const std::string& stem = moduleStem(module);
    id<MTLLibrary> library = loadLibrary(ctx, stem, entry);
    id<MTLFunction> function = findFunction(library, entry);
    if (function == nil) {
        return {};
    }
    NSError* error = nil;
    MTL4ComputePipelineDescriptor* psDesc = [MTL4ComputePipelineDescriptor new];
    psDesc.computeFunctionDescriptor = makeFunctionDescriptor(library, function);
    id<MTLComputePipelineState> state = nil;
    {
        std::lock_guard lock(metalImpl(ctx).compilerMutex);
        state = [metalImpl(ctx).compiler newComputePipelineStateWithDescriptor:psDesc compilerTaskOptions:nil error:&error];
    }
    if (state == nil) {
        std::println(stderr, "metal: compute pipeline '{}' failed: {}", entry,
                     error != nil ? [[error localizedDescription] UTF8String] : "?");
        return {};
    }
    MetalPipelineImpl impl;
    impl.computeState = state;
    impl.argumentFunction = function;
    impl.layoutKey = stem + "/" + entry;
    if (const MetalEntryLayout* layout = metalEntryLayout(impl.layoutKey)) {
        impl.workgroup[0] = layout->workgroupX;
        impl.workgroup[1] = layout->workgroupY;
        impl.workgroup[2] = layout->workgroupZ;
    }
    return makePipelineHandle(std::move(impl));
}

namespace {

auto createRenderPipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                          const char* vertEntry, const char* fragEntry, const std::array<ColorAttachmentDesc, kMaxMeshColorAttachments>& colors,
                          uint32_t colorCount, Format depthFormat, bool depthWrite) -> Pipeline {
    (void)bindless;
    const std::string& stem = moduleStem(module);
    id<MTLLibrary> vertLibrary = loadLibrary(ctx, stem, vertEntry);
    id<MTLFunction> vertFunction = findFunction(vertLibrary, vertEntry);
    id<MTLLibrary> fragLibrary = fragEntry != nullptr ? loadLibrary(ctx, stem, fragEntry) : nil;
    id<MTLFunction> fragFunction = fragEntry != nullptr ? findFunction(fragLibrary, fragEntry) : nil;
    MTL4RenderPipelineDescriptor* desc = [MTL4RenderPipelineDescriptor new];
    if (vertFunction == nil || (fragEntry != nullptr && fragFunction == nil)) {
        std::println(stderr, "metal: render pipeline '{}/{}' missing shader function", vertEntry,
                     fragEntry != nullptr ? fragEntry : "-");
        return {};
    }
    desc.vertexFunctionDescriptor = makeFunctionDescriptor(vertLibrary, vertFunction);
    desc.fragmentFunctionDescriptor = fragFunction != nil ? makeFunctionDescriptor(fragLibrary, fragFunction) : nil;
    for (uint32_t i = 0; i < colorCount && i < kMaxMeshColorAttachments; ++i) {
        if (colors[i].format == Format::Undefined) {
            continue;
        }
        MTL4RenderPipelineColorAttachmentDescriptor* attachment = desc.colorAttachments[i];
        attachment.pixelFormat = toMTLPixelFormat(colors[i].format);
        if (attachment.pixelFormat == MTLPixelFormatInvalid) {
            std::println(stderr, "metal: unsupported color attachment format {}", static_cast<uint32_t>(colors[i].format));
            return {};
        }
        applyBlend(attachment, colors[i].blend);
    }
    desc.rasterizationEnabled = YES;
    desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    NSError* error = nil;
    id<MTLRenderPipelineState> state = nil;
    {
        std::lock_guard lock(metalImpl(ctx).compilerMutex);
        state = [metalImpl(ctx).compiler newRenderPipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&error];
    }
    if (state == nil) {
        std::println(stderr, "metal: render pipeline '{}/{}' failed: {}", vertEntry, fragEntry != nullptr ? fragEntry : "-",
                     error != nil ? [[error localizedDescription] UTF8String] : "?");
        return {};
    }
    MetalPipelineImpl impl;
    impl.renderState = state;
    const std::string vertKey = stem + "/" + vertEntry;
    const std::string fragKey = fragEntry != nullptr ? stem + "/" + fragEntry : std::string();
    const MetalEntryLayout* fragLayout = fragEntry != nullptr ? metalEntryLayout(fragKey) : nullptr;
    if (fragLayout != nullptr && !fragLayout->members.empty() && fragFunction != nil) {
        impl.argumentFunction = fragFunction;
        impl.layoutKey = fragKey;
    } else {
        impl.argumentFunction = vertFunction;
        impl.layoutKey = vertKey;
    }
    impl.vertArgumentFunction = vertFunction;
    impl.vertLayoutKey = vertKey;
    if (fragEntry != nullptr) {
        impl.fragArgumentFunction = fragFunction;
        impl.fragLayoutKey = fragKey;
    }
    impl.depthWrite = depthWrite;
    impl.hasDepth = depthFormat != Format::Undefined;
    return makePipelineHandle(std::move(impl));
}

}  // namespace

auto createMeshPipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module, const char* meshEntry,
                        const char* fragEntry, const MeshPipelineDesc& desc) -> Pipeline {
    (void)ctx;
    (void)bindless;
    (void)module;
    (void)meshEntry;
    (void)fragEntry;
    (void)desc;
    return {};
}

auto createFullscreenPipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                              const char* vertEntry, const char* fragEntry, Format colorFormat) -> Pipeline {
    std::array<ColorAttachmentDesc, kMaxMeshColorAttachments> colors{};
    colors[0].format = colorFormat;
    return createRenderPipeline(ctx, bindless, module, vertEntry, fragEntry, colors, 1, Format::Undefined, false);
}

auto createRasterPipeline(const Context& ctx, const Bindless& bindless, const ShaderModule& module,
                          const char* vertEntry, const char* fragEntry, Format colorFormat, Format depthFormat,
                          bool depthWrite, const BlendDesc& blend, CullMode cullMode) -> Pipeline {
    (void)cullMode;
    std::array<ColorAttachmentDesc, kMaxMeshColorAttachments> colors{};
    colors[0].format = colorFormat;
    colors[0].blend = blend;
    return createRenderPipeline(ctx, bindless, module, vertEntry, fragEntry, colors, 1, depthFormat, depthWrite);
}

namespace backend::metal {

auto fillStageArgumentBuffer(const Context& ctx, const std::string& layoutKey, id<MTLFunction> function,
                             id<MTLArgumentEncoder>& encoderSlot, id<MTLBuffer> buffers[2], uint64_t generations[2],
                             Bindless& bindless, uint32_t parity) -> id<MTLBuffer> {
    const uint32_t slot = parity % 2;
    if (buffers[slot] != nil && generations[slot] == bindless.generation()) {
        return buffers[slot];
    }
    const MetalEntryLayout* layout = metalEntryLayout(layoutKey);
    if (layout == nullptr || function == nil) {
        return nil;
    }
    if (layout->members.empty()) {
        return nil;
    }
    if (encoderSlot == nil) {
        encoderSlot = [[function newArgumentEncoderWithBufferIndex:0] retain];
    }
    id<MTLArgumentEncoder> encoder = encoderSlot;
    if (encoder == nil) {
        return nil;
    }
    id<MTLDevice> device = [function device];
    static id<MTLDevice> dummyDevice = nil;
    static id<MTLTexture> dummyTexture = nil;
    static id<MTLSamplerState> dummySampler = nil;
    static id<MTLBuffer> dummyBuffer = nil;
    if (dummyDevice != device) {
        dummyDevice = [device retain];
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                       width:1
                                                                                      height:1
                                                                                   mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        td.storageMode = MTLStorageModeShared;
        dummyTexture = [[device newTextureWithDescriptor:td] retain];
        MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
        sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
        sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
        sd.supportArgumentBuffers = YES;
        dummySampler = [[device newSamplerStateWithDescriptor:sd] retain];
        dummyBuffer = [[device newBufferWithLength:65536 options:MTLStorageModeShared] retain];
        std::memset([dummyBuffer contents], 0, 65536);
        registerResident(ctx, dummyTexture);
        registerResident(ctx, dummyBuffer);
    }
    size_t entryCount = [encoder encodedLength] / 8;
    for (const MetalArgMember& member : layout->members) {
        const uint32_t cap = member.klass == 0 ? Bindless::kMaxSampled : member.klass == 2 ? Bindless::kMaxStorage : 0;
        const uint32_t effCount = cap != 0 && member.count == 1 ? cap : member.count;
        entryCount = std::max(entryCount, static_cast<size_t>(member.encoderIndex) + effCount);
    }
    id<MTLBuffer> buffer =
        [device newBufferWithLength:entryCount * 8 options:MTLStorageModeShared];
    if (buffer == nil) {
        return nil;
    }
    registerResident(ctx, buffer);
    [encoder setArgumentBuffer:buffer offset:0];
    std::vector<char> occupied(entryCount, 0);
    std::unordered_set<void*> writtenTextures;
    for (const MetalArgMember& member : layout->members) {
        const uint32_t cap = member.klass == 0 ? Bindless::kMaxSampled : member.klass == 2 ? Bindless::kMaxStorage : 0;
        const bool expandSingleton = cap != 0 && member.count == 1 && member.alias == 0;
        const uint32_t fillCount = expandSingleton ? cap : member.count;
        const bool useScratch = member.alias != 0 || expandSingleton;
        id<MTLArgumentEncoder> target = encoder;
        id<MTLBuffer> scratchBuffer = nil;
        uint8_t* scratchWords = nullptr;
        const uint32_t indexBase = useScratch ? 0 : member.encoderIndex;
        if (useScratch) {
            MTLArgumentDescriptor* descriptor = [MTLArgumentDescriptor argumentDescriptor];
            descriptor.index = 0;
            descriptor.arrayLength = fillCount;
            descriptor.dataType = member.klass == 1 ? MTLDataTypeSampler
                                : member.klass == 3 ? MTLDataTypePointer
                                                     : MTLDataTypeTexture;
            target = [[device newArgumentEncoderWithArguments:@[descriptor]] retain];
            if (target == nil) {
                continue;
            }
            scratchBuffer = [[device newBufferWithLength:[target encodedLength] options:MTLStorageModeShared] retain];
            if (scratchBuffer == nil) {
                [target release];
                continue;
            }
            [target setArgumentBuffer:scratchBuffer offset:0];
            scratchWords = static_cast<uint8_t*>([scratchBuffer contents]);
        }
        for (uint32_t i = 0; i < fillCount; ++i) {
            const uint32_t index = indexBase + i;
            bool filled = false;
            switch (member.klass) {
                case 0: {
                    id<MTLTexture> texture = mtViewTexture(bindless.sampledViewAt(i));
                    if (texture != nil) {
                        [target setTexture:texture atIndex:index];
                        filled = true;
                    } else if (!useScratch) {
                        [target setTexture:dummyTexture atIndex:index];
                        filled = true;
                    }
                    break;
                }
                case 1: {
                    id<MTLSamplerState> sampler = mtSampler(bindless.samplerAt(i));
                    if (sampler != nil) {
                        [target setSamplerState:sampler atIndex:index];
                        filled = true;
                    } else if (!useScratch) {
                        [target setSamplerState:dummySampler atIndex:index];
                        filled = true;
                    }
                    break;
                }
                case 2: {
                    id<MTLTexture> texture = mtViewTexture(bindless.storageViewAt(i));
                    if (texture != nil && writtenTextures.count(static_cast<void*>(texture)) != 0) {
                        texture = dummyTexture;
                    }
                    if (texture != nil) {
                        if (texture != dummyTexture) {
                            writtenTextures.insert(static_cast<void*>(texture));
                        }
                        [target setTexture:texture atIndex:index];
                        filled = true;
                    }
                    break;
                }
                case 3: {
                    if (member.binding < 4) {
                        break;
                    }
                    const auto kind = static_cast<BufferHeapKind>(member.binding - 4);
                    id<MTLBuffer> heapBuffer = mtBuffer(bindless.heapBufferAt(kind, i));
                    if (heapBuffer != nil) {
                        [target setBuffer:heapBuffer offset:bindless.heapBufferOffsetAt(kind, i) atIndex:index];
                        filled = true;
                    } else if (!useScratch) {
                        [target setBuffer:dummyBuffer offset:0 atIndex:index];
                        filled = true;
                    }
                    break;
                }
                default:
                    break;
            }
            if (filled && member.alias == 0 && !useScratch && index < occupied.size()) {
                occupied[index] = 1;
            }
        }
        if (useScratch) {
            uint8_t* dest = static_cast<uint8_t*>([buffer contents]) + static_cast<size_t>(member.encoderIndex) * 8;
            for (uint32_t i = 0; i < fillCount; ++i) {
                const uint32_t index = member.encoderIndex + i;
                if (index < occupied.size() && occupied[index] != 0) {
                    continue;
                }
                std::memcpy(dest + static_cast<size_t>(i) * 8, scratchWords + static_cast<size_t>(i) * 8, 8);
                if (index < occupied.size()) {
                    occupied[index] = 1;
                }
            }
            [scratchBuffer release];
            [target release];
        }
    }
    if (buffers[slot] != nil) {
        enqueueResidencyRemoval(buffers[slot]);
        [buffers[slot] release];
    }
    buffers[slot] = [buffer retain];
    generations[slot] = bindless.generation();
    return buffer;
}

auto fillArgumentBuffer(const Context& ctx, MetalPipelineImpl& pipeline, Bindless& bindless, uint32_t parity)
    -> id<MTLBuffer> {
    return fillStageArgumentBuffer(ctx, pipeline.layoutKey, pipeline.argumentFunction, pipeline.argumentEncoder,
                                   pipeline.argumentBuffers, pipeline.argumentGeneration, bindless, parity);
}

}  // namespace backend::metal

}  // namespace gfx
