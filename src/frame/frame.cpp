#include "frame/frame.hpp"

#include "frame/fallbacks.hpp"

#include <string>

namespace frame {

void FrameBlackboard::setTexture(const std::string_view name, const rg::TextureHandle handle,
                                 const uint32_t sampledSlot) {
    textures_[std::string{name}] = handle;
    if (sampledSlot != rg::kInvalidHandle) {
        slots_[std::string{name}] = sampledSlot;
    }
}

void FrameBlackboard::setBuffer(const std::string_view name, const rg::BufferHandle handle) {
    buffers_[std::string{name}] = handle;
}

void FrameBlackboard::clear() {
    textures_.clear();
    buffers_.clear();
    slots_.clear();
}

auto FrameBlackboard::texture(const std::string_view name) const -> std::optional<rg::TextureHandle> {
    const auto it = textures_.find(std::string{name});
    return it != textures_.end() ? std::optional{it->second} : std::nullopt;
}

auto FrameBlackboard::buffer(const std::string_view name) const -> std::optional<rg::BufferHandle> {
    const auto it = buffers_.find(std::string{name});
    return it != buffers_.end() ? std::optional{it->second} : std::nullopt;
}

auto FrameBlackboard::sampledSlot(const std::string_view name) const -> uint32_t {
    const auto it = slots_.find(std::string{name});
    return it != slots_.end() ? it->second : rg::kInvalidHandle;
}

void FrameBlackboard::setFallbacks(FrameFallbacks* fallbacks) {
    fallbacks_ = fallbacks;
}

auto FrameBlackboard::fallback(const FallbackTexture which, const std::string_view name) const -> rg::TextureHandle {
    const std::string key{name};
    if (const auto it = cachedFallbacks_.find(key); it != cachedFallbacks_.end()) {
        return it->second;
    }
    if (builder_ == nullptr || fallbacks_ == nullptr) {
        return {};
    }
    rg::TextureHandle handle{};
    if (const Image* image = fallbacks_->image(which); image != nullptr) {
        handle = builder_->importTexture(*image, fallbacks_->desc(which),
                                         {.view = image->view,
                                          .sampledSlot = fallbacks_->sampledSlot(which)},
                                         fallbacks_->state(which), "fallback." + key);
        slots_[key] = fallbacks_->sampledSlot(which);
    } else {
        handle = builder_->importTexture(fallbacks_->desc(which), fallbacks_->state(which), "fallback." + key);
    }
    cachedFallbacks_[key] = handle;
    return handle;
}

auto FrameBlackboard::white(const std::string_view key) const -> rg::TextureHandle {
    return fallback(FallbackTexture::White, key.empty() ? "white" : "white." + std::string{key});
}

auto FrameBlackboard::black(const std::string_view key) const -> rg::TextureHandle {
    return fallback(FallbackTexture::Black, key.empty() ? "black" : "black." + std::string{key});
}

auto FrameBlackboard::zero(const std::string_view key) const -> rg::TextureHandle {
    return fallback(FallbackTexture::Zero, key.empty() ? "zero" : "zero." + std::string{key});
}

auto FrameBlackboard::fallbackSamplerSlot() const -> uint32_t {
    return fallbacks_ != nullptr ? fallbacks_->samplerSlot() : 0;
}

GraphBuilder::GraphBuilder(rg::RenderGraph& graph, FrameBlackboard& blackboard, FrameRuntime& runtime,
                           const gfx::Extent2D extent)
    : graph_(&graph), blackboard_(&blackboard), runtime_(&runtime), extent_(extent) {
    blackboard_->attachBuilder(this);
}

auto GraphBuilder::createTexture(const rg::TextureDesc& desc, std::string name) -> rg::TextureHandle {
    return graph_->createTexture(desc, std::move(name));
}

auto GraphBuilder::createTransient(const rg::TransientDesc& desc) -> rg::TextureHandle {
    return graph_->createTransient(desc);
}

auto GraphBuilder::createBuffer(const rg::BufferDesc& desc, std::string name) -> rg::BufferHandle {
    return graph_->createBuffer(desc, std::move(name));
}

auto GraphBuilder::importTexture(const gfx::Image& image, const rg::TextureDesc& desc,
                                 const ResourceState init,
                                 std::string name) -> rg::TextureHandle {
    return importTexture(image, desc, {}, init, std::move(name));
}

auto GraphBuilder::importTexture(const gfx::Image& image, const gfx::ImageView& view,
                                 const rg::TextureDesc& desc,
                                 const ResourceState init, std::string name) -> rg::TextureHandle {
    rg::TextureImport import;
    import.view = view;
    return importTexture(image, desc, import, init, std::move(name));
}

auto GraphBuilder::importTexture(const gfx::Image& image, const rg::TextureDesc& desc,
                                 const rg::TextureImport& import,
                                 const ResourceState init, std::string name) -> rg::TextureHandle {
    const rg::TextureHandle handle = graph_->importTexture(image, desc, import, init, std::move(name));
    rg::ImportBinding binding;
    binding.kind = rg::ResourceKind::Texture;
    binding.image = image;
    binding.view = import.view;
    binding.sampledSlot = import.sampledSlot;
    binding.storageSlot = import.storageSlot;
    binding.extent = desc.size.resolve(graph_->referenceExtent());
    binding.initialState = init;
    imports_[handle.id] = binding;
    return handle;
}

auto GraphBuilder::importBuffer(const gfx::Buffer& buffer, const rg::BufferDesc& desc,
                                const ResourceState init,
                                std::string name) -> rg::BufferHandle {
    const rg::BufferHandle handle = graph_->importBuffer(buffer, desc, init, std::move(name));
    rg::ImportBinding binding;
    binding.kind = rg::ResourceKind::Buffer;
    binding.buffer = buffer;
    binding.initialState = init;
    imports_[handle.id] = binding;
    return handle;
}

auto GraphBuilder::importTexture(const rg::TextureDesc& desc, ResourceState init, std::string name)
    -> rg::TextureHandle {
    const rg::TextureHandle handle = graph_->createTexture(desc, name);
    rg::ImportBinding binding;
    binding.kind = rg::ResourceKind::Texture;
    binding.extent = desc.size.resolve(graph_->referenceExtent());
    binding.initialState = init;
    imports_[handle.id] = binding;
    return handle;
}

void GraphBuilder::timestamp(const uint32_t index) {
    const gfx::TimestampPool pool = runtime_->tooling.timestampPool;
    if (!pool) {
        return;
    }
    const uint32_t base = runtime_->tooling.timestampBase;
    graph_->addPass("timestamp" + std::to_string(index),
                    [index, pool, base](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                        gfx::TimestampPool usePool = pool;
                        uint32_t useBase = base;
                        if (const auto* tooling = ctx.tooling<ToolingRuntime>();
                            tooling != nullptr && tooling->timestampPool) {
                            usePool = tooling->timestampPool;
                            useBase = tooling->timestampBase;
                        }
                        if (usePool) {
                            cmd.writeTimestamp(usePool, useBase + index);
                        }
                    },
                    {.sideEffect = true});
}

}  // namespace frame
