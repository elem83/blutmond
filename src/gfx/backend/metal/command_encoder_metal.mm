#include "gfx/backend/metal/command_encoder_metal.hpp"

#include "gfx/backend/metal/mapping.hpp"
#include "gfx/bindless.hpp"

#include <cstring>
#include <print>

namespace gfx::backend::metal {
namespace {

auto pipelineImplOf(const Pipeline& pipeline) -> MetalPipelineImpl* {
    if (!pipeline.impl) {
        return nullptr;
    }
    return static_cast<MetalPipelineImpl*>(pipeline.impl.get());
}

auto dummyPipeline(const Context& ctx) -> id<MTLRenderPipelineState> {
    static id<MTLRenderPipelineState> cached = nil;
    if (cached != nil) {
        return cached;
    }
    NSString* source =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct VOut { float4 position [[position]]; };\n"
        @"vertex VOut clearVs(uint vid [[vertex_id]]) { VOut o; o.position = float4(vid == 0u ? -1.0 : (vid == 1u ? 3.0 : -1.0), vid == 2u ? 3.0 : -1.0, 0.0, 1.0); return o; }\n"
        @"fragment float4 clearFs() { return float4(0.0); }\n";
    NSError* error = nil;
    MTL4LibraryDescriptor* libDesc = [MTL4LibraryDescriptor new];
    libDesc.source = source;
    id<MTLLibrary> library = nil;
    {
        std::lock_guard lock(metalImpl(ctx).compilerMutex);
        library = [metalImpl(ctx).compiler newLibraryWithDescriptor:libDesc error:&error];
    }
    if (library == nil) {
        std::println(stderr, "metal: dummy library failed");
        return nil;
    }
    auto fnDesc = [](id<MTLLibrary> lib, const char* name) {
        MTL4LibraryFunctionDescriptor* desc = [MTL4LibraryFunctionDescriptor new];
        desc.name = @(name);
        desc.library = lib;
        return desc;
    };
    MTL4RenderPipelineDescriptor* desc = [MTL4RenderPipelineDescriptor new];
    desc.vertexFunctionDescriptor = fnDesc(library, "clearVs");
    desc.fragmentFunctionDescriptor = fnDesc(library, "clearFs");
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    {
        std::lock_guard lock(metalImpl(ctx).compilerMutex);
        cached = [metalImpl(ctx).compiler newRenderPipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&error];
    }
    return cached;
}

constexpr NSUInteger kPushPoolBytes = 4 * 1024 * 1024;

}  // namespace

MetalCommandEncoder::MetalCommandEncoder(const Context& ctx, Bindless* bindless) : ctx_(&ctx), bindless_(bindless) {
    auto& impl = metalImpl(ctx);
    allocator_ = [[impl.device newCommandAllocator] retain];
    MTL4ArgumentTableDescriptor* tableDesc = [MTL4ArgumentTableDescriptor new];
    tableDesc.maxBufferBindCount = 2;
    tableDesc.maxTextureBindCount = 0;
    tableDesc.maxSamplerStateBindCount = 0;
    table_ = [[impl.device newArgumentTableWithDescriptor:tableDesc error:nil] retain];
    tableVert_ = [[impl.device newArgumentTableWithDescriptor:tableDesc error:nil] retain];
    tableFrag_ = [[impl.device newArgumentTableWithDescriptor:tableDesc error:nil] retain];
    fence_ = [[impl.device newFence] retain];
}

MetalCommandEncoder::~MetalCommandEncoder() {
    endEncoders();
    if (cmd_ != nil) {
        [cmd_ release];
        cmd_ = nil;
    }
    if (table_ != nil) {
        [table_ release];
    }
    if (tableVert_ != nil) {
        [tableVert_ release];
    }
    if (tableFrag_ != nil) {
        [tableFrag_ release];
    }
    if (fence_ != nil) {
        [fence_ release];
    }
    if (pushPool_ != nil) {
        enqueueResidencyRemoval(pushPool_);
        [pushPool_ release];
    }
    if (allocator_ != nil) {
        [allocator_ release];
    }
}

void MetalCommandEncoder::ensureCommandBuffer() {
    if (cmd_ != nil) {
        return;
    }
    auto& impl = metalImpl(*ctx_);
    cmd_ = [[impl.device newCommandBuffer] retain];
    [cmd_ beginCommandBufferWithAllocator:allocator_];
    [cmd_ useResidencySet:impl.residency];
}

void MetalCommandEncoder::endCompute() {
    if (computeEnc_ != nil) {
        [computeEnc_ updateFence:fence_ afterEncoderStages:(MTLStageDispatch | MTLStageBlit)];
        fenceDirty_ = true;
        [computeEnc_ endEncoding];
        [computeEnc_ release];
        computeEnc_ = nil;
    }
}

void MetalCommandEncoder::endRender() {
    if (renderEnc_ != nil) {
        [renderEnc_ updateFence:fence_ afterEncoderStages:(MTLStageVertex | MTLStageFragment)];
        fenceDirty_ = true;
        [renderEnc_ endEncoding];
        [renderEnc_ release];
        renderEnc_ = nil;
    }
}

void MetalCommandEncoder::endEncoders() {
    endCompute();
    endRender();
}

void MetalCommandEncoder::ensurePushPool() {
    if (pushPool_ != nil) {
        return;
    }
    pushPool_ = [[mtDevice(*ctx_) newBufferWithLength:kPushPoolBytes options:MTLStorageModeShared] retain];
    registerResident(*ctx_, pushPool_);
}

void MetalCommandEncoder::applyBindings() {
    if (!bindlessRequested_ || bindless_ == nullptr || pipelineImpl_ == nullptr) {
        return;
    }
    const bool staged = pipelineImpl_->renderState != nil &&
                        (!pipelineImpl_->vertLayoutKey.empty() || !pipelineImpl_->fragLayoutKey.empty());
    id<MTLBuffer> buffer = nil;
    id<MTLBuffer> vertBuffer = nil;
    id<MTLBuffer> fragBuffer = nil;
    if (staged) {
        vertBuffer = fillStageArgumentBuffer(*ctx_, pipelineImpl_->vertLayoutKey, pipelineImpl_->vertArgumentFunction,
                                             pipelineImpl_->vertArgumentEncoder, pipelineImpl_->vertArgumentBuffers,
                                             pipelineImpl_->vertArgumentGeneration, *bindless_, argumentParity_);
        fragBuffer = fillStageArgumentBuffer(*ctx_, pipelineImpl_->fragLayoutKey, pipelineImpl_->fragArgumentFunction,
                                             pipelineImpl_->fragArgumentEncoder, pipelineImpl_->fragArgumentBuffers,
                                             pipelineImpl_->fragArgumentGeneration, *bindless_, argumentParity_);
        if (vertBuffer == nil && fragBuffer == nil) {
            return;
        }
    } else {
        buffer = fillArgumentBuffer(*ctx_, *pipelineImpl_, *bindless_, argumentParity_);
        if (buffer == nil) {
            return;
        }
        [table_ setAddress:[buffer gpuAddress] atIndex:0];
    }
    if (pushDirtyCompute_ || pushDirtyRender_) {
        ensurePushPool();
        if (!pushData_.empty()) {
            if (pushPoolUsed_ + pushData_.size() > kPushPoolBytes) {
                pushPoolUsed_ = 0;
            }
            std::memcpy(static_cast<std::byte*>([pushPool_ contents]) + pushPoolUsed_, pushData_.data(), pushData_.size());
            const NSUInteger pushAddress = [pushPool_ gpuAddress] + pushPoolUsed_;
            [table_ setAddress:pushAddress atIndex:1];
            if (staged) {
                [tableVert_ setAddress:pushAddress atIndex:1];
                [tableFrag_ setAddress:pushAddress atIndex:1];
            }
            pushPoolUsed_ += (pushData_.size() + 255) & ~NSUInteger{255};
        }
        pushDirtyCompute_ = false;
        pushDirtyRender_ = false;
    }
    if (computeEnc_ != nil) {
        [computeEnc_ setArgumentTable:table_];
    }
    if (renderEnc_ != nil) {
        if (staged) {
            if (vertBuffer != nil) {
                [tableVert_ setAddress:[vertBuffer gpuAddress] atIndex:0];
                [renderEnc_ setArgumentTable:tableVert_ atStages:MTLRenderStageVertex];
            }
            if (fragBuffer != nil) {
                [tableFrag_ setAddress:[fragBuffer gpuAddress] atIndex:0];
                [renderEnc_ setArgumentTable:tableFrag_ atStages:MTLRenderStageFragment];
            }
        } else {
            [renderEnc_ setArgumentTable:table_ atStages:(MTLRenderStageVertex | MTLRenderStageFragment)];
        }
    }
}

void MetalCommandEncoder::ensureCompute() {
    endRender();
    ensureCommandBuffer();
    if (computeEnc_ == nil) {
        computeEnc_ = [[cmd_ computeCommandEncoder] retain];
        if (fenceDirty_) {
            [computeEnc_ waitForFence:fence_ beforeEncoderStages:(MTLStageDispatch | MTLStageBlit)];
            fenceDirty_ = false;
        }
        if (pendingBarrier_) {
            [(id<MTL4CommandEncoder>)computeEnc_ barrierAfterEncoderStages:MTLStageAll
                                                          beforeEncoderStages:MTLStageAll
                                                        visibilityOptions:MTL4VisibilityOptionDevice];
            pendingBarrier_ = false;
        }
        if (pipelineImpl_ != nullptr && pipelineImpl_->computeState != nil) {
            [computeEnc_ setComputePipelineState:pipelineImpl_->computeState];
        }
        applyBindings();
    }
}

void MetalCommandEncoder::ensureRender() {
    endCompute();
    ensureCommandBuffer();
    if (renderEnc_ == nil) {
        std::println(stderr, "metal: draw outside beginRendering ignored");
    }
}

void MetalCommandEncoder::reset() {
    endEncoders();
    if (cmd_ != nil) {
        [cmd_ release];
        cmd_ = nil;
    }
    pipeline_ = Pipeline{};
    pipelineImpl_ = nullptr;
    pushData_.clear();
    pushDirtyCompute_ = false;
    pushDirtyRender_ = false;
    pendingBarrier_ = false;
    fenceDirty_ = false;
    pushPoolUsed_ = 0;
    bindlessRequested_ = false;
    argumentParity_ ^= 1U;
}

void MetalCommandEncoder::begin() {
    ensureCommandBuffer();
}

void MetalCommandEncoder::end() {
    endEncoders();
}

void MetalCommandEncoder::commitWithCompletion(dispatch_semaphore_t fence) {
    endEncoders();
    if (cmd_ == nil) {
        return;
    }
    [cmd_ endCommandBuffer];
    MTL4CommitOptions* opts = [MTL4CommitOptions new];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        if (fb.error != nil) {
            NSString* desc = [fb.error localizedDescription];
            NSString* info = [[fb.error userInfo] description];
            std::println(stderr, "metal: command buffer error: {} userInfo={}", desc != nil ? [desc UTF8String] : "?",
                         info != nil ? [info UTF8String] : "?");
        }
        if (fence != nullptr) {
            dispatch_semaphore_signal(fence);
        }
    }];
    id<MTL4CommandBuffer> buffers[1] = {cmd_};
    [metalImpl(*ctx_).queue4 commit:buffers count:1 options:opts];
    [cmd_ release];
    cmd_ = nil;
}

void MetalCommandEncoder::submitFrameWithCompletion(dispatch_semaphore_t fence, id drawable) {
    commitWithCompletion(fence);
    if (drawable != nil) {
        [metalImpl(*ctx_).queue4 signalDrawable:drawable];
    }
}

void MetalCommandEncoder::commitCurrentAndWait() {
    endEncoders();
    if (cmd_ == nil) {
        return;
    }
    [cmd_ endCommandBuffer];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    MTL4CommitOptions* opts = [MTL4CommitOptions new];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        if (fb.error != nil) {
            NSString* desc = [fb.error localizedDescription];
            std::println(stderr, "metal: indirect-prefix cb error: {}", desc != nil ? [desc UTF8String] : "?");
        }
        dispatch_semaphore_signal(done);
    }];
    id<MTL4CommandBuffer> buffers[1] = {cmd_};
    [metalImpl(*ctx_).queue4 commit:buffers count:1 options:opts];
    [cmd_ release];
    cmd_ = nil;
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    dispatch_release(done);
}

void MetalCommandEncoder::bindPipeline(const Pipeline& pipeline) {
    pipeline_ = pipeline;
    pipelineImpl_ = pipelineImplOf(pipeline);
    if (computeEnc_ != nil && pipelineImpl_ != nullptr && pipelineImpl_->computeState != nil) {
        [computeEnc_ setComputePipelineState:pipelineImpl_->computeState];
        applyBindings();
    }
    if (renderEnc_ != nil && pipelineImpl_ != nullptr && pipelineImpl_->renderState != nil) {
        [renderEnc_ setRenderPipelineState:pipelineImpl_->renderState];
        if (pipelineImpl_->hasDepth) {
            MTLDepthStencilDescriptor* depthDesc = [MTLDepthStencilDescriptor new];
            depthDesc.depthCompareFunction = MTLCompareFunctionGreater;
            depthDesc.depthWriteEnabled = pipelineImpl_->depthWrite;
            [renderEnc_ setDepthStencilState:[[mtDevice(*ctx_) newDepthStencilStateWithDescriptor:depthDesc] autorelease]];
        }
        applyBindings();
    }
}

void MetalCommandEncoder::bindBindless(BindPoint) {
    bindlessRequested_ = true;
    applyBindings();
}

void MetalCommandEncoder::pushConstants(std::span<const std::byte> data) {
    pushData_.assign(data.begin(), data.end());
    pushDirtyCompute_ = true;
    pushDirtyRender_ = true;
}

void MetalCommandEncoder::dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) {
    if (pipelineImpl_ == nullptr || pipelineImpl_->computeState == nil) {
        return;
    }
    ensureCompute();
    applyBindings();
    uint32_t wgX = std::max(1U, pipelineImpl_->workgroup[0]);
    uint32_t wgY = std::max(1U, pipelineImpl_->workgroup[1]);
    uint32_t wgZ = std::max(1U, pipelineImpl_->workgroup[2]);
    const NSUInteger limit = [pipelineImpl_->computeState maxTotalThreadsPerThreadgroup];
    while (static_cast<NSUInteger>(wgX) * wgY * wgZ > limit && wgX > 1) {
        wgX /= 2;
    }
    [computeEnc_ dispatchThreadgroups:MTLSizeMake(groupsX, groupsY, groupsZ)
                threadsPerThreadgroup:MTLSizeMake(wgX, wgY, wgZ)];
}

void MetalCommandEncoder::dispatchIndirect(const Buffer& buffer, DeviceSize offset) {
    id<MTLBuffer> source = mtBuffer(buffer);
    if (source == nil) {
        return;
    }
    ensureCommandBuffer();
    ensureCompute();
    id<MTLBuffer> staging = [mtDevice(*ctx_) newBufferWithLength:16 options:MTLStorageModeShared];
    registerResident(*ctx_, staging);
    [computeEnc_ copyFromBuffer:source
                   sourceOffset:static_cast<NSUInteger>(offset)
                       toBuffer:staging
            destinationOffset:0
                           size:12];
    commitCurrentAndWait();
    const auto* counts = static_cast<const uint32_t*>([staging contents]);
    const std::array<uint32_t, 3> groupCounts{counts[0], counts[1], counts[2]};
    enqueueResidencyRemoval(staging);
    [staging release];
    dispatch(groupCounts[0], groupCounts[1], groupCounts[2]);
}

void MetalCommandEncoder::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) {
    if (renderEnc_ == nil || pipelineImpl_ == nullptr || pipelineImpl_->renderState == nil) {
        return;
    }
    applyBindings();
    [renderEnc_ drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:firstVertex vertexCount:vertexCount
                instanceCount:instanceCount baseInstance:firstInstance];
}

void MetalCommandEncoder::drawIndirect(const Buffer& buffer, DeviceSize offset, uint32_t drawCount, uint32_t stride) {
    (void)drawCount;
    (void)stride;
    if (renderEnc_ == nil || pipelineImpl_ == nullptr || pipelineImpl_->renderState == nil) {
        return;
    }
    id<MTLBuffer> source = mtBuffer(buffer);
    if (source == nil) {
        return;
    }
    applyBindings();
    [renderEnc_ drawPrimitives:MTLPrimitiveTypeTriangle
                 indirectBuffer:[source gpuAddress] + static_cast<MTLGPUAddress>(offset)];
}

void MetalCommandEncoder::drawMeshTasks(uint32_t, uint32_t, uint32_t) {}

void MetalCommandEncoder::drawMeshTasksIndirect(const Buffer&, DeviceSize, uint32_t, uint32_t) {}

void MetalCommandEncoder::setViewport(const Viewport& viewport) {
    if (renderEnc_ == nil) {
        return;
    }
    [renderEnc_ setViewport:MTLViewport{.originX = viewport.x,
                                         .originY = viewport.y,
                                         .width = viewport.width,
                                         .height = viewport.height,
                                         .znear = viewport.minDepth,
                                         .zfar = viewport.maxDepth}];
}

void MetalCommandEncoder::setScissor(const Rect2D& rect) {
    if (renderEnc_ == nil) {
        return;
    }
    [renderEnc_ setScissorRect:MTLScissorRect{.x = static_cast<NSUInteger>(std::max(0, rect.offset.x)),
                                              .y = static_cast<NSUInteger>(std::max(0, rect.offset.y)),
                                              .width = rect.extent.width,
                                              .height = rect.extent.height}];
}

void MetalCommandEncoder::beginRendering(const RenderingDesc& desc) {
    endCompute();
    ensureCommandBuffer();
    if (renderEnc_ != nil) {
        endRender();
    }
    MTL4RenderPassDescriptor* pass = [MTL4RenderPassDescriptor new];
    for (uint32_t i = 0; i < desc.colorAttachmentCount && i < 4; ++i) {
        const RenderingAttachment& attachment = desc.colorAttachments[i];
        id<MTLTexture> texture = mtViewTexture(attachment.view);
        if (texture == nil) {
            continue;
        }
        MTLRenderPassColorAttachmentDescriptor* color = pass.colorAttachments[i];
        color.texture = texture;
        color.level = attachment.view ? 0 : 0;
        color.loadAction = attachment.loadOp == LoadOp::Clear
                               ? MTLLoadActionClear
                               : (attachment.loadOp == LoadOp::Load ? MTLLoadActionLoad : MTLLoadActionDontCare);
        color.storeAction = attachment.storeOp == StoreOp::Store ? MTLStoreActionStore : MTLStoreActionDontCare;
        if (attachment.loadOp == LoadOp::Clear) {
            color.clearColor = attachment.clear.useUint
                                   ? MTLClearColorMake(static_cast<double>(attachment.clear.colorUint[0]),
                                                       static_cast<double>(attachment.clear.colorUint[1]),
                                                       static_cast<double>(attachment.clear.colorUint[2]),
                                                       static_cast<double>(attachment.clear.colorUint[3]))
                                   : MTLClearColorMake(attachment.clear.colorFloat[0], attachment.clear.colorFloat[1],
                                                       attachment.clear.colorFloat[2], attachment.clear.colorFloat[3]);
        }
    }
    if (desc.depthAttachment.has_value()) {
        const RenderingAttachment& attachment = *desc.depthAttachment;
        MTLRenderPassDepthAttachmentDescriptor* depth = pass.depthAttachment;
        depth.texture = mtViewTexture(attachment.view);
        depth.loadAction = attachment.loadOp == LoadOp::Clear
                               ? MTLLoadActionClear
                               : (attachment.loadOp == LoadOp::Load ? MTLLoadActionLoad : MTLLoadActionDontCare);
        depth.storeAction = attachment.storeOp == StoreOp::Store ? MTLStoreActionStore : MTLStoreActionDontCare;
        if (attachment.loadOp == LoadOp::Clear) {
            depth.clearDepth = attachment.clear.depthStencil ? attachment.clear.depth : attachment.clear.depth;
        }
    }
    pass.renderTargetWidth = desc.area.extent.width;
    pass.renderTargetHeight = desc.area.extent.height;
    renderEnc_ = [[cmd_ renderCommandEncoderWithDescriptor:pass] retain];
    if (fenceDirty_) {
        [renderEnc_ waitForFence:fence_ beforeEncoderStages:(MTLStageVertex | MTLStageFragment)];
        fenceDirty_ = false;
    }
    if (pendingBarrier_) {
        [(id<MTL4CommandEncoder>)renderEnc_ barrierAfterEncoderStages:MTLStageAll
                                                      beforeEncoderStages:MTLStageAll
                                                    visibilityOptions:MTL4VisibilityOptionDevice];
        pendingBarrier_ = false;
    }
    if (pipelineImpl_ != nullptr && pipelineImpl_->renderState != nil) {
        [renderEnc_ setRenderPipelineState:pipelineImpl_->renderState];
        if (pipelineImpl_->hasDepth) {
            MTLDepthStencilDescriptor* depthDesc = [MTLDepthStencilDescriptor new];
            depthDesc.depthCompareFunction = MTLCompareFunctionGreater;
            depthDesc.depthWriteEnabled = pipelineImpl_->depthWrite;
            [renderEnc_ setDepthStencilState:[[mtDevice(*ctx_) newDepthStencilStateWithDescriptor:depthDesc] autorelease]];
        }
    }
    applyBindings();
}

void MetalCommandEncoder::endRendering() {
    endRender();
}

void MetalCommandEncoder::copyBuffer(const Buffer& dst, const Buffer& src, std::span<const BufferCopy> regions) {
    id<MTLBuffer> dstBuffer = mtBuffer(dst);
    id<MTLBuffer> srcBuffer = mtBuffer(src);
    if (dstBuffer == nil || srcBuffer == nil) {
        return;
    }
    ensureCompute();
    for (const BufferCopy& region : regions) {
        const NSUInteger size = region.size == 0 ? static_cast<NSUInteger>(srcBuffer.length - region.srcOffset)
                                                 : static_cast<NSUInteger>(region.size);
        [computeEnc_ copyFromBuffer:srcBuffer
                       sourceOffset:static_cast<NSUInteger>(region.srcOffset)
                           toBuffer:dstBuffer
                destinationOffset:static_cast<NSUInteger>(region.dstOffset)
                               size:size];
    }
}

void MetalCommandEncoder::fillBuffer(const Buffer& buffer, DeviceSize offset, DeviceSize size, uint32_t data) {
    id<MTLBuffer> mtl = mtBuffer(buffer);
    if (mtl == nil || size == 0) {
        return;
    }
    ensureCompute();
    const NSUInteger length = size == kWholeSize ? static_cast<NSUInteger>(buffer.size - offset)
                                                  : static_cast<NSUInteger>(size);
    const auto* bytes = reinterpret_cast<const unsigned char*>(&data);
    if (bytes[0] == bytes[1] && bytes[1] == bytes[2] && bytes[2] == bytes[3]) {
        [computeEnc_ fillBuffer:mtl range:NSMakeRange(static_cast<NSUInteger>(offset), length) value:bytes[0]];
        return;
    }
    id<MTLBuffer> staging = [mtDevice(*ctx_) newBufferWithLength:length options:MTLStorageModeShared];
    registerResident(*ctx_, staging);
    unsigned char* contents = static_cast<unsigned char*>([staging contents]);
    for (NSUInteger i = 0; i + 4 <= length; i += 4) {
        std::memcpy(contents + i, &data, 4);
    }
    [computeEnc_ copyFromBuffer:staging
                   sourceOffset:0
                       toBuffer:mtl
            destinationOffset:static_cast<NSUInteger>(offset)
                           size:length];
    enqueueResidencyRemoval(staging);
    [staging release];
}

void MetalCommandEncoder::updateBuffer(const Buffer& buffer, DeviceSize offset, std::span<const std::byte> data) {
    id<MTLBuffer> mtl = mtBuffer(buffer);
    if (mtl == nil || data.empty()) {
        return;
    }
    if ([mtl storageMode] == MTLStorageModeShared) {
        std::memcpy(static_cast<std::byte*>([mtl contents]) + offset, data.data(), data.size());
        return;
    }
    ensureCompute();
    id<MTLBuffer> staging = [mtDevice(*ctx_) newBufferWithBytes:data.data()
                                                         length:data.size()
                                                        options:MTLStorageModeShared];
    registerResident(*ctx_, staging);
    [computeEnc_ copyFromBuffer:staging
                   sourceOffset:0
                       toBuffer:mtl
            destinationOffset:static_cast<NSUInteger>(offset)
                           size:data.size()];
    enqueueResidencyRemoval(staging);
    [staging release];
}

namespace {

auto bytesPerRowFor(const BufferImageCopy& region, const Image& image) -> NSUInteger {
    const Format format = image.desc.format;
    if (isBlockCompressed(format)) {
        const uint32_t texelsPerRow = region.bufferRowLength != 0 ? region.bufferRowLength : region.extent.width;
        return static_cast<NSUInteger>(((texelsPerRow + 3) / 4) * blockBytesOf(format));
    }
    const uint32_t texelsPerRow = region.bufferRowLength != 0 ? region.bufferRowLength : region.extent.width;
    return static_cast<NSUInteger>(texelsPerRow * formatPixelBytes(format));
}

auto bytesPerImageFor(const BufferImageCopy& region, const Image& image) -> NSUInteger {
    const NSUInteger row = bytesPerRowFor(region, image);
    const uint32_t rows = region.bufferImageHeight != 0 ? region.bufferImageHeight : region.extent.height;
    return row * rows;
}

}  // namespace

void MetalCommandEncoder::copyBufferToImage(const Buffer& src, const Image& dst, ImageState, std::span<const BufferImageCopy> regions) {
    id<MTLBuffer> source = mtBuffer(src);
    id<MTLTexture> texture = mtTexture(dst);
    if (source == nil || texture == nil) {
        return;
    }
    ensureCompute();
    for (const BufferImageCopy& region : regions) {
        const NSUInteger offset = static_cast<NSUInteger>(region.bufferOffset);
        [computeEnc_ copyFromBuffer:source
                       sourceOffset:offset
                sourceBytesPerRow:bytesPerRowFor(region, dst)
             sourceBytesPerImage:bytesPerImageFor(region, dst)
                       sourceSize:MTLSizeMake(region.extent.width, region.extent.height, region.extent.depth)
                        toTexture:texture
                   destinationSlice:region.baseArrayLayer
                  destinationLevel:region.mipLevel
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
}

void MetalCommandEncoder::copyImageToBuffer(const Image& src, ImageState, const Buffer& dst,
                                            std::span<const BufferImageCopy> regions) {
    id<MTLTexture> texture = mtTexture(src);
    id<MTLBuffer> destination = mtBuffer(dst);
    if (texture == nil || destination == nil) {
        return;
    }
    ensureCompute();
    for (const BufferImageCopy& region : regions) {
        [computeEnc_ copyFromTexture:texture
                        sourceSlice:region.baseArrayLayer
                       sourceLevel:region.mipLevel
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(region.extent.width, region.extent.height, region.extent.depth)
                          toBuffer:destination
               destinationOffset:static_cast<NSUInteger>(region.bufferOffset)
         destinationBytesPerRow:bytesPerRowFor(region, src)
       destinationBytesPerImage:bytesPerImageFor(region, src)];
    }
}

void MetalCommandEncoder::blitImage(const Image& src, ImageState, const Image& dst, ImageState, Filter,
                                    std::span<const ImageBlitRegion> regions) {
    id<MTLTexture> source = mtTexture(src);
    id<MTLTexture> destination = mtTexture(dst);
    if (source == nil || destination == nil) {
        return;
    }
    ensureCompute();
    for (const ImageBlitRegion& region : regions) {
        [computeEnc_ copyFromTexture:source
                        sourceSlice:region.srcRange.baseArrayLayer
                       sourceLevel:region.srcRange.baseMipLevel
                      sourceOrigin:MTLOriginMake(region.srcOffset.x, region.srcOffset.y, region.srcOffset.z)
                        sourceSize:MTLSizeMake(region.srcExtent.width, region.srcExtent.height, region.srcExtent.depth)
                          toTexture:destination
                   destinationSlice:region.dstRange.baseArrayLayer
                  destinationLevel:region.dstRange.baseMipLevel
                 destinationOrigin:MTLOriginMake(region.dstOffset.x, region.dstOffset.y, region.dstOffset.z)];
    }
}

void MetalCommandEncoder::clearColorImage(const Image& image, ImageState, const std::array<float, 4>& color,
                                          std::span<const SubresourceRange> ranges) {
    id<MTLTexture> texture = mtTexture(image);
    if (texture == nil) {
        return;
    }
    id<MTLRenderPipelineState> pipeline = dummyPipeline(*ctx_);
    if (pipeline == nil) {
        return;
    }
    ensureCommandBuffer();
    endEncoders();
    for (const SubresourceRange& range : ranges) {
        MTL4RenderPassDescriptor* pass = [MTL4RenderPassDescriptor new];
        const uint32_t mips = range.mipLevelCount == kRemaining ? image.desc.mips - range.baseMipLevel
                                                                  : range.mipLevelCount;
        const uint32_t layers = range.layerCount == kRemaining ? texture.arrayLength - range.baseArrayLayer
                                                               : range.layerCount;
        for (uint32_t level = 0; level < mips; ++level) {
            for (uint32_t layer = 0; layer < layers; ++layer) {
                MTLRenderPassColorAttachmentDescriptor* attachment = pass.colorAttachments[0];
                attachment.texture = [texture newTextureViewWithPixelFormat:texture.pixelFormat
                                                                  textureType:MTLTextureType2D
                                                                    levels:NSMakeRange(range.baseMipLevel + level, 1)
                                                                    slices:NSMakeRange(range.baseArrayLayer + layer, 1)];
                registerResident(*ctx_, attachment.texture);
                attachment.loadAction = MTLLoadActionClear;
                attachment.storeAction = MTLStoreActionStore;
                attachment.clearColor = MTLClearColorMake(color[0], color[1], color[2], color[3]);
                id<MTL4RenderCommandEncoder> encoder = [cmd_ renderCommandEncoderWithDescriptor:pass];
                [encoder setRenderPipelineState:pipeline];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [encoder endEncoding];
            }
        }
    }
}

void MetalCommandEncoder::clearDepthStencilImage(const Image& image, ImageState, float depth, uint32_t, std::span<const SubresourceRange>) {
    id<MTLTexture> texture = mtTexture(image);
    if (texture == nil) {
        return;
    }
    ensureCommandBuffer();
    endEncoders();
    MTL4RenderPassDescriptor* pass = [MTL4RenderPassDescriptor new];
    pass.depthAttachment.texture = texture;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = MTLStoreActionStore;
    pass.depthAttachment.clearDepth = depth;
    pass.renderTargetWidth = texture.width;
    pass.renderTargetHeight = texture.height;
    id<MTL4RenderCommandEncoder> encoder = [cmd_ renderCommandEncoderWithDescriptor:pass];
    [encoder endEncoding];
}

void MetalCommandEncoder::buildAccelerationStructures(std::span<const AccelerationStructureBuildDesc>) {}

void MetalCommandEncoder::copyAccelerationStructure(const AccelerationStructure&, const AccelerationStructure&) {}

void MetalCommandEncoder::writeAccelerationStructureCompactedSizes(std::span<const AccelerationStructure>,
                                                                  const TimestampPool&, uint32_t) {}

void MetalCommandEncoder::resetTimestamps(const TimestampPool&, uint32_t, uint32_t) {}

void MetalCommandEncoder::writeTimestamp(const TimestampPool&, uint32_t) {}

void MetalCommandEncoder::pipelineBarriers(std::span<const BufferBarrier>, std::span<const ImageBarrier>,
                                           std::span<const MemoryBarrier> memory) {
    if (memory.empty() && computeEnc_ == nil && renderEnc_ == nil) {
        return;
    }
    if (computeEnc_ != nil) {
        [(id<MTL4CommandEncoder>)computeEnc_ barrierAfterEncoderStages:MTLStageAll
                                                      beforeEncoderStages:MTLStageAll
                                                    visibilityOptions:MTL4VisibilityOptionDevice];
    } else if (renderEnc_ != nil) {
        [(id<MTL4CommandEncoder>)renderEnc_ barrierAfterEncoderStages:MTLStageAll
                                                      beforeEncoderStages:MTLStageAll
                                                    visibilityOptions:MTL4VisibilityOptionDevice];
    } else {
        pendingBarrier_ = true;
    }
}

}  // namespace gfx::backend::metal
