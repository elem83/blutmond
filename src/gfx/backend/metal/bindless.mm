#include "gfx/bindless.hpp"

#include "gfx/backend/metal/mapping.hpp"
#include "gfx/resources.hpp"

#include <array>
#include <print>

namespace {

using namespace gfx::backend::metal;

auto emptyView() -> const gfx::ImageView& {
    static const gfx::ImageView empty;
    return empty;
}

auto emptyBuffer() -> const gfx::Buffer& {
    static const gfx::Buffer empty;
    return empty;
}

auto emptySampler() -> const gfx::Sampler& {
    static const gfx::Sampler empty;
    return empty;
}

}  // namespace

struct Bindless::Impl {
    std::vector<gfx::ImageView> sampled;
    std::vector<gfx::ImageView> sampledCube;
    std::vector<gfx::ImageView> storage;
    std::vector<gfx::Sampler> samplers;
    std::array<std::vector<gfx::Buffer>, static_cast<size_t>(BufferHeapKind::Count)> heapBuffers;
    std::array<std::vector<uint64_t>, static_cast<size_t>(BufferHeapKind::Count)> heapOffsets;
};

Bindless::Bindless(const gfx::Context& ctx, UploadContext& upload)
    : Bindless(ctx, upload, Limits{.sampled = kMaxSampled, .samplers = kMaxSamplers, .storage = kMaxStorage}) {}

Bindless::Bindless(const gfx::Context& ctx, UploadContext& upload, Limits caps)
    : impl_(std::make_unique<Impl>()),
      ctx_(&ctx),
      sampledCap_(caps.sampled),
      samplerCap_(caps.samplers),
      storageCap_(caps.storage),
      sampled_(sampledCap_, 1),
      samplers_(samplerCap_),
      storage_(storageCap_) {
    for (const uint32_t cap : kBufferHeapCaps) {
        heapBuffers_.emplace_back(cap);
    }
    impl_->sampled.assign(sampledCap_, gfx::ImageView{});
    impl_->sampledCube.assign(kMaxSampledCube, gfx::ImageView{});
    impl_->storage.assign(storageCap_, gfx::ImageView{});
    impl_->samplers.assign(samplerCap_, gfx::Sampler{});
    for (uint32_t kind = 0; kind < static_cast<uint32_t>(BufferHeapKind::Count); ++kind) {
        impl_->heapBuffers[kind].assign(kBufferHeapCaps[kind], gfx::Buffer{});
        impl_->heapOffsets[kind].assign(kBufferHeapCaps[kind], 0);
    }

    fallback_ = createImage(ctx, {.format = gfx::Format::R8G8B8A8Unorm,
                                  .extent = {.width = 1, .height = 1, .depth = 1},
                                  .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst});
    constexpr std::array<std::byte, 4> kWhite{std::byte{0xFF}, std::byte{0xFF}, std::byte{0xFF}, std::byte{0xFF}};
    upload.uploadImage2D(fallback_, kWhite);
    upload.flush();
    impl_->sampled[0] = fallback_.view;
    ++generation_;
}

Bindless::~Bindless() = default;

void Bindless::writeSampled(uint32_t slot, const gfx::ImageView& view) {
    if (slot < impl_->sampled.size()) {
        impl_->sampled[slot] = view;
        ++generation_;
    }
}

auto Bindless::addSampled(const gfx::ImageView& view) -> std::optional<uint32_t> {
    const auto slot = sampled_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of sampled image slots ({})", sampledCap_);
        return std::nullopt;
    }
    writeSampled(*slot, view);
    return slot;
}

void Bindless::writeSampledCube(uint32_t slot, const gfx::ImageView& view) {
    if (slot < impl_->sampledCube.size()) {
        impl_->sampledCube[slot] = view;
        ++generation_;
    }
}

auto Bindless::addSampledCube(const gfx::ImageView& view) -> std::optional<uint32_t> {
    const auto slot = sampledCube_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of sampled cube slots ({})", kMaxSampledCube);
        return std::nullopt;
    }
    writeSampledCube(*slot, view);
    return slot;
}

auto Bindless::addStorage(const gfx::ImageView& view) -> std::optional<uint32_t> {
    const auto slot = storage_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of storage image slots ({})", storageCap_);
        return std::nullopt;
    }
    if (*slot < impl_->storage.size()) {
        impl_->storage[*slot] = view;
        ++generation_;
    }
    return slot;
}

auto Bindless::addSampler(const gfx::Sampler& sampler) -> uint32_t {
    const auto slot = samplers_.alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of sampler slots ({}), using slot 0", samplerCap_);
        return 0;
    }
    if (*slot < impl_->samplers.size()) {
        impl_->samplers[*slot] = sampler;
        ++generation_;
    }
    return *slot;
}

auto Bindless::addHeapBuffer(const BufferHeapKind kind, const gfx::Buffer& buffer, const uint64_t byteOffset)
    -> std::optional<uint32_t> {
    const uint32_t kindIndex = static_cast<uint32_t>(kind);
    const auto slot = heapBuffers_[kindIndex].alloc();
    if (!slot) {
        std::println(stderr, "bindless: out of buffer heap slots kind {} ({})", kindIndex, kBufferHeapCaps[kindIndex]);
        return std::nullopt;
    }
    impl_->heapBuffers[kindIndex][*slot] = buffer;
    impl_->heapOffsets[kindIndex][*slot] = byteOffset;
    ++generation_;
    return slot;
}

void Bindless::removeHeapBuffer(const BufferHeapKind kind, const uint32_t slot) {
    heapBuffers_[static_cast<uint32_t>(kind)].retire(slot, currentFrame_);
}

void Bindless::setTlas(const uint32_t, const gfx::AccelerationStructure&) {}

void Bindless::remove(uint32_t sampledIdx) {
    sampled_.retire(sampledIdx, currentFrame_);
    ++generation_;
}

void Bindless::removeCube(uint32_t cubeIdx) {
    sampledCube_.retire(cubeIdx, currentFrame_);
    ++generation_;
}

void Bindless::removeStorage(uint32_t storageIdx) {
    storage_.retire(storageIdx, currentFrame_);
    ++generation_;
}

void Bindless::recycle(const std::vector<uint32_t>& slots) {
    for (const uint32_t slot : slots) {
        if (slot == 0 || slot >= impl_->sampled.size()) {
            continue;
        }
        impl_->sampled[slot] = fallback_.view;
    }
    if (!slots.empty()) {
        ++generation_;
    }
}

void Bindless::advanceFrame(uint64_t frame) {
    currentFrame_ = std::max(currentFrame_, frame);
    recycle(sampled_.collect(currentFrame_, kRetireDelay));
    (void)sampledCube_.collect(currentFrame_, kRetireDelay);
    (void)storage_.collect(currentFrame_, kRetireDelay);
    for (auto& allocator : heapBuffers_) {
        (void)allocator.collect(currentFrame_, kRetireDelay);
    }
    for (auto& allocator : heapBuffers_) {
        (void)allocator;
    }
    ++generation_;
}

void Bindless::flushRetired() {
    recycle(sampled_.collectAll());
    (void)sampledCube_.collectAll();
    (void)storage_.collectAll();
    for (auto& allocator : heapBuffers_) {
        (void)allocator.collectAll();
    }
    ++generation_;
}

auto Bindless::sampledViewAt(uint32_t slot) const -> const gfx::ImageView& {
    return slot < impl_->sampled.size() ? impl_->sampled[slot] : emptyView();
}

auto Bindless::storageViewAt(uint32_t slot) const -> const gfx::ImageView& {
    return slot < impl_->storage.size() ? impl_->storage[slot] : emptyView();
}

auto Bindless::samplerAt(uint32_t slot) const -> const gfx::Sampler& {
    return slot < impl_->samplers.size() ? impl_->samplers[slot] : emptySampler();
}

auto Bindless::heapBufferAt(BufferHeapKind kind, uint32_t slot) const -> const gfx::Buffer& {
    const uint32_t kindIndex = static_cast<uint32_t>(kind);
    return slot < impl_->heapBuffers[kindIndex].size() ? impl_->heapBuffers[kindIndex][slot] : emptyBuffer();
}

auto Bindless::heapBufferOffsetAt(BufferHeapKind kind, uint32_t slot) const -> uint64_t {
    const uint32_t kindIndex = static_cast<uint32_t>(kind);
    return slot < impl_->heapOffsets[kindIndex].size() ? impl_->heapOffsets[kindIndex][slot] : 0;
}
