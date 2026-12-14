#pragma once

#include <cassert>
#include <compare>
#include <cstdint>

#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include "gfx/api/command_encoder.hpp"
#include "gfx/api/types.hpp"


using ResId = uint32_t;

struct TexRead;
struct TexWrite;
struct TexReadWrite;


struct BufferUse {
    ResId res = 0;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;
};

struct ImageUse {
    ResId res = 0;
    gfx::SubresourceRange range{};  // aspectMask is overridden by the aspect given to importImage
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;
    gfx::ImageState layout = gfx::ImageState::Undefined;  // UNDEFINED here means "keep the current layout"
};

struct PassDecl {
    std::string name;
    std::vector<BufferUse> buffers;
    std::vector<ImageUse> images;
    std::function<void(gfx::CommandEncoder&)> record;  // may be empty (barrier-only pass, e.g. the present transition)
};

struct BufferBarrierDesc {
    ResId res = 0;
    gfx::Stage srcStage = gfx::Stage::None;
    gfx::Access srcAccess = gfx::Access::None;
    gfx::Stage dstStage = gfx::Stage::None;
    gfx::Access dstAccess = gfx::Access::None;
};

struct ImageBarrierDesc {
    ResId res = 0;
    gfx::SubresourceRange range{};
    gfx::Stage srcStage = gfx::Stage::None;
    gfx::Access srcAccess = gfx::Access::None;
    gfx::Stage dstStage = gfx::Stage::None;
    gfx::Access dstAccess = gfx::Access::None;
    gfx::ImageState oldLayout = gfx::ImageState::Undefined;
    gfx::ImageState newLayout = gfx::ImageState::Undefined;
};

struct PassBarriers {
    std::vector<gfx::MemoryBarrier> memory;  // reserved: the solver emits per-resource barriers only
    std::vector<BufferBarrierDesc> buffers;
    std::vector<ImageBarrierDesc> images;
};

// A (stage, access) pair a write has already been made visible to by an emitted barrier.
struct StateScope {
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;
    auto operator==(const StateScope&) const -> bool = default;
};

struct ImageRegionState {
    uint32_t mip0 = 0;
    uint32_t mip1 = UINT32_MAX;
    uint32_t layer0 = 0;
    uint32_t layer1 = UINT32_MAX;
    gfx::Stage stage = gfx::Stage::TopOfPipe;
    gfx::Access access = gfx::Access::None;
    gfx::ImageState layout = gfx::ImageState::Undefined;
    bool written = false;
    std::vector<StateScope> visible;
    gfx::Stage readStages = gfx::Stage::None;
};

struct ResourceState {
    gfx::Stage stage = gfx::Stage::TopOfPipe;
    gfx::Access access = gfx::Access::None;
    gfx::ImageState layout = gfx::ImageState::Undefined;
    bool written = false;  // a write/transition happened that later accesses may need to synchronize with
    std::vector<StateScope> visible;
    gfx::Stage readStages = gfx::Stage::None;
    std::vector<ImageRegionState> regions;
    uint32_t mipLevels = 0;
    uint32_t arrayLayers = 0;
};

auto solveBarriers(std::span<const PassDecl> passes, std::unordered_map<ResId, ResourceState>& state)
    -> std::vector<PassBarriers>;

namespace rg {

inline constexpr uint32_t kInvalidHandle = UINT32_MAX;

// Handle tags (declared before Handle so the conversion operators can name TextureTag).
struct TextureTag {};
struct BufferTag {};
struct AccelerationStructureTag {};

template <typename Tag>
struct Handle {
    uint32_t id = kInvalidHandle;
    uint32_t version = 0;

    [[nodiscard]] constexpr explicit operator bool() const {
        return id != kInvalidHandle;
    }
    friend constexpr auto operator<=>(const Handle&, const Handle&) -> std::strong_ordering = default;
};

using TextureHandle = Handle<TextureTag>;
using BufferHandle = Handle<BufferTag>;
using AccelerationStructureHandle = Handle<AccelerationStructureTag>;

enum class ResourceKind : uint8_t { Texture, Buffer, AccelerationStructure };

struct ImportBinding {
    ResourceKind kind = ResourceKind::Texture;
    const gfx::Image* image = nullptr;
    gfx::ImageView view;
    uint32_t sampledSlot = kInvalidHandle;
    uint32_t storageSlot = kInvalidHandle;
    const gfx::Buffer* buffer = nullptr;
    gfx::DeviceAddress address = 0;
    gfx::AccelerationStructure accelerationStructure;
    gfx::Extent2D extent{};
    ResourceState initialState;
};
using ImportBindings = std::unordered_map<ResId, ImportBinding>;
// Final tracked states after execute(), keyed by resource id (see ExecuteResult).
using FinalStates = std::unordered_map<uint32_t, ResourceState>;

inline auto findFinalState(const FinalStates& states, const uint32_t id) -> const ResourceState* {
    const auto it = states.find(id);
    return it != states.end() ? &it->second : nullptr;
}

struct SizeSpec {
    enum class Mode : uint8_t { Absolute, Relative };

    Mode mode = Mode::Absolute;
    uint32_t width = 0;
    uint32_t height = 0;
    float scaleX = 1.0f;
    float scaleY = 1.0f;
    uint32_t divisor = 1;

    static auto absolute(uint32_t w, uint32_t h) -> SizeSpec;
    static auto relative(float sx, float sy) -> SizeSpec;
    // Uniform relative size: relative(scale) == relative(scale, scale).
    static auto relative(float scale) -> SizeSpec;
    static auto divided(uint32_t d) -> SizeSpec;

    [[nodiscard]] auto resolve(gfx::Extent2D reference) const -> gfx::Extent2D;

    auto operator==(const SizeSpec&) const -> bool = default;
};

// Free helpers so a call site can read `rg::Relative(0.5F)` / `rg::Absolute(1920, 1080)`.
inline auto Relative(float scale) -> SizeSpec {
    return SizeSpec::relative(scale);
}
inline auto Relative(float sx, float sy) -> SizeSpec {
    return SizeSpec::relative(sx, sy);
}
inline auto Absolute(uint32_t width, uint32_t height) -> SizeSpec {
    return SizeSpec::absolute(width, height);
}

struct TextureDesc {
    SizeSpec size;
    gfx::Format format = gfx::Format::Undefined;
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    uint32_t samples = 1;
    gfx::ImageUsage usage = gfx::ImageUsage::None;
    gfx::Aspect aspect = gfx::Aspect::Color;
    gfx::ImageState initialLayout = gfx::ImageState::Undefined;
    // Skip aliasing for this resource (also implied for imported resources).
    bool dedicated = false;
    // Optional overrides for the CPU-side alias planner. 0 = estimate.
    uint64_t memorySize = 0;
    uint64_t memoryAlignment = 0;

    auto operator==(const TextureDesc&) const -> bool = default;
};

struct BufferDesc {
    uint64_t size = 0;
    gfx::BufferUsage usage = gfx::BufferUsage::None;
    bool dedicated = false;
    uint64_t memoryAlignment = 0;

    auto operator==(const BufferDesc&) const -> bool = default;
};

// The ergonomic transient form: format + size + name, with usage/aspect inferred (0 = infer).
struct TransientDesc {
    gfx::Format format = gfx::Format::Undefined;
    SizeSpec size;
    std::string name;
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    uint32_t samples = 1;
    gfx::ImageUsage usage = gfx::ImageUsage::None;
    gfx::Aspect aspect = gfx::Aspect::None;
};

struct TextureImport {
    gfx::ImageView view;
    uint32_t sampledSlot = kInvalidHandle;
    uint32_t storageSlot = kInvalidHandle;
};

struct AccelerationStructureDesc {
    uint64_t size = 0;
    gfx::AccelerationStructureType type = gfx::AccelerationStructureType::TopLevel;
    const gfx::Buffer* storageBuffer = nullptr;
    bool dedicated = true;

    auto operator==(const AccelerationStructureDesc&) const -> bool = default;
};

enum class UsageMode : uint8_t { Read, Write, ReadWrite };

enum class PassKind : uint8_t { Custom, Compute, Graphics, Mesh, Transfer };

// The pipeline stage a pass kind runs in (used when a use declares no stage).
auto passKindStage(PassKind kind) -> gfx::Stage;

struct TextureUse {
    TextureHandle handle;
    UsageMode mode = UsageMode::Read;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;
    gfx::ImageState layout = gfx::ImageState::Undefined;
    gfx::SubresourceRange range = kColorAll;
};

struct BufferUse {
    BufferHandle handle;
    UsageMode mode = UsageMode::Read;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;
};

struct AccelerationStructureUse {
    AccelerationStructureHandle handle;
    UsageMode mode = UsageMode::Read;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;
};

struct PassUsageVisitor {
    std::vector<TextureUse> textures;
    std::vector<BufferUse> buffers;
    std::vector<AccelerationStructureUse> accelerationStructures;

    void texture(TextureHandle handle, UsageMode mode, gfx::Stage stage, gfx::Access access,
                 gfx::ImageState layout = gfx::ImageState::Undefined, gfx::SubresourceRange range = kColorAll);
    void buffer(BufferHandle handle, UsageMode mode, gfx::Stage stage, gfx::Access access);
    void accelerationStructure(AccelerationStructureHandle handle, UsageMode mode, gfx::Stage stage,
                               gfx::Access access);
};

struct TexRead {
    TextureHandle handle;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;
    gfx::ImageState layout = gfx::ImageState::Undefined;
    gfx::SubresourceRange range = kColorAll;

    void visit(PassUsageVisitor& visitor) const {
        visitor.texture(handle, UsageMode::Read, stage, access, layout, range);
    }
};

struct TexWrite {
    TextureHandle handle;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;
    gfx::ImageState layout = gfx::ImageState::Undefined;
    gfx::SubresourceRange range = kColorAll;

    void visit(PassUsageVisitor& visitor) const {
        visitor.texture(handle, UsageMode::Write, stage, access, layout, range);
    }
};

struct TexReadWrite {
    TextureHandle handle;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;
    gfx::ImageState layout = gfx::ImageState::Undefined;
    gfx::SubresourceRange range = kColorAll;

    void visit(PassUsageVisitor& visitor) const {
        visitor.texture(handle, UsageMode::ReadWrite, stage, access, layout, range);
    }
};

using StorageImage = TexReadWrite;


struct BufRead {
    BufferHandle handle;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;

    void visit(PassUsageVisitor& visitor) const {
        visitor.buffer(handle, UsageMode::Read, stage, access);
    }
};

struct BufWrite {
    BufferHandle handle;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;

    void visit(PassUsageVisitor& visitor) const {
        visitor.buffer(handle, UsageMode::Write, stage, access);
    }
};

struct BufReadWrite {
    BufferHandle handle;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;

    void visit(PassUsageVisitor& visitor) const {
        visitor.buffer(handle, UsageMode::ReadWrite, stage, access);
    }
};

struct ASRead {
    AccelerationStructureHandle handle;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;

    void visit(PassUsageVisitor& visitor) const {
        visitor.accelerationStructure(handle, UsageMode::Read, stage, access);
    }
};



// Sampled read (SHADER_READ_ONLY_OPTIMAL).
inline auto sampled(TextureHandle handle, gfx::Stage stage, gfx::SubresourceRange range = kColorAll)
    -> TexRead {
    return {.handle = handle,
            .stage = stage,
            .access = gfx::Access::ShaderSampledRead,
            .layout = gfx::ImageState::ShaderReadOnly,
            .range = range};
}

// Storage read (GENERAL): a sampled/lookup path that needs the general layout.
inline auto storageRead(TextureHandle handle, gfx::Stage stage, gfx::SubresourceRange range = kColorAll)
    -> TexRead {
    return {.handle = handle,
            .stage = stage,
            .access = gfx::Access::ShaderStorageRead,
            .layout = gfx::ImageState::General,
            .range = range};
}

// Storage image write (GENERAL).
inline auto storageWrite(TextureHandle handle, gfx::Stage stage, gfx::SubresourceRange range = kColorAll)
    -> TexWrite {
    return {.handle = handle,
            .stage = stage,
            .access = gfx::Access::ShaderStorageWrite,
            .layout = gfx::ImageState::General,
            .range = range};
}

// Storage read + write (GENERAL).
inline auto readWrite(TextureHandle handle, gfx::Stage stage, gfx::SubresourceRange range = kColorAll)
    -> TexReadWrite {
    return {.handle = handle,
            .stage = stage,
            .access = gfx::Access::ShaderStorageRead | gfx::Access::ShaderStorageWrite,
            .layout = gfx::ImageState::General,
            .range = range};
}

inline auto colorAttachment(TextureHandle handle, gfx::Stage stage,
                            gfx::LoadOp loadOp = gfx::LoadOp::Load,
                            gfx::SubresourceRange range = kColorAll) -> TexReadWrite {
    gfx::Access access = gfx::Access::ColorAttachmentWrite;
    if (loadOp == gfx::LoadOp::Load) {
        access |= gfx::Access::ColorAttachmentRead;
    }
    return {.handle = handle,
            .stage = stage,
            .access = access,
            .layout = gfx::ImageState::ColorAttachment,
            .range = range};
}

// Depth attachment (DEPTH_STENCIL_ATTACHMENT_OPTIMAL, whole depth range).
inline auto depthAttachment(TextureHandle handle, gfx::Stage stage,
                            gfx::SubresourceRange range = kDepthAll) -> TexWrite {
    return {.handle = handle,
            .stage = stage,
            .access = gfx::Access::DepthStencilAttachmentWrite,
            .layout = gfx::ImageState::DepthStencilAttachment,
            .range = range};
}

inline auto sampled(TextureHandle handle, gfx::SubresourceRange range = kColorAll) -> TexRead {
    return sampled(handle, gfx::Stage::None, range);
}

inline auto storageRead(TextureHandle handle, gfx::SubresourceRange range = kColorAll) -> TexRead {
    return storageRead(handle, gfx::Stage::None, range);
}

inline auto storageWrite(TextureHandle handle, gfx::SubresourceRange range = kColorAll) -> TexWrite {
    return storageWrite(handle, gfx::Stage::None, range);
}

inline auto readWrite(TextureHandle handle, gfx::SubresourceRange range = kColorAll) -> TexReadWrite {
    return readWrite(handle, gfx::Stage::None, range);
}

struct ASWrite {
    AccelerationStructureHandle handle;
    gfx::Stage stage = gfx::Stage::None;
    gfx::Access access = gfx::Access::None;

    void visit(PassUsageVisitor& visitor) const {
        visitor.accelerationStructure(handle, UsageMode::Write, stage, access);
    }
};

using PassId = uint32_t;

struct ExecutedResource {
    uint32_t id = kInvalidHandle;
    uint32_t version = 0;
    ResourceKind kind = ResourceKind::Texture;
    bool imported = false;
    const gfx::Image* image = nullptr;
    gfx::ImageView view;
    gfx::Aspect aspect = gfx::Aspect::None;
    gfx::Extent2D extent{};
    const gfx::Buffer* buffer = nullptr;
    gfx::DeviceAddress address = 0;
    gfx::AccelerationStructure accelerationStructure;
    uint32_t sampledSlot = kInvalidHandle;
    uint32_t storageSlot = kInvalidHandle;
    // Single-mip storage views of a multi-mip transient (empty otherwise).
    std::vector<uint32_t> mipStorageSlots;
};

class PassContext {
   public:
    PassContext() = default;
    PassContext(gfx::CommandEncoder& cmd, uint64_t frameIndex, uint32_t frameSlot,
                const std::unordered_map<uint32_t, ExecutedResource>* resources, const void* runtime = nullptr,
                const void* tooling = nullptr)
        : cmd_(&cmd), frameIndex_(frameIndex), frameSlot_(frameSlot), resources_(resources), runtime_(runtime),
          tooling_(tooling) {}

    [[nodiscard]] auto runtime() const -> const void* {
        return runtime_;
    }
    template <typename T>
    [[nodiscard]] auto tooling() const -> const T* {
        return tooling_ != nullptr ? static_cast<const T*>(tooling_) : nullptr;
    }
    template <typename T>
    [[nodiscard]] auto frame() const -> const T* {
        if (runtime_ == nullptr) {
            return nullptr;
        }
        const auto* typed = static_cast<const T*>(runtime_);
        assert(typed->version == T::kVersion && "PassContext runtime has the wrong FrameRuntime version");
        return typed;
    }

    [[nodiscard]] auto cmd() const -> gfx::CommandEncoder& {
        return *cmd_;
    }
    [[nodiscard]] auto frameIndex() const -> uint64_t {
        return frameIndex_;
    }
    [[nodiscard]] auto frameSlot() const -> uint32_t {
        return frameSlot_;
    }

    [[nodiscard]] auto texture(TextureHandle handle) const -> const ExecutedResource* {
        return find(handle.id, handle.version);
    }
    [[nodiscard]] auto buffer(BufferHandle handle) const -> const ExecutedResource* {
        return find(handle.id, handle.version);
    }
    [[nodiscard]] auto accelerationStructure(AccelerationStructureHandle handle) const -> const ExecutedResource* {
        return find(handle.id, handle.version);
    }

    [[nodiscard]] auto image(TextureHandle handle) const -> const gfx::Image* {
        const ExecutedResource* resource = texture(handle);
        return resource != nullptr ? resource->image : nullptr;
    }
    [[nodiscard]] auto view(TextureHandle handle) const -> gfx::ImageView {
        const ExecutedResource* resource = texture(handle);
        return resource != nullptr ? resource->view : gfx::ImageView{};
    }
    [[nodiscard]] auto extent(TextureHandle handle) const -> gfx::Extent2D {
        const ExecutedResource* resource = texture(handle);
        return resource != nullptr ? resource->extent : gfx::Extent2D{};
    }
    [[nodiscard]] auto sampledSlot(TextureHandle handle) const -> uint32_t {
        const ExecutedResource* resource = texture(handle);
        return resource != nullptr ? resource->sampledSlot : kInvalidHandle;
    }
    [[nodiscard]] auto storageSlot(TextureHandle handle) const -> uint32_t {
        const ExecutedResource* resource = texture(handle);
        return resource != nullptr ? resource->storageSlot : kInvalidHandle;
    }
    [[nodiscard]] auto storageSlot(TextureHandle handle, uint32_t mip) const -> uint32_t {
        const ExecutedResource* resource = texture(handle);
        if (resource == nullptr) {
            return kInvalidHandle;
        }
        return mip < resource->mipStorageSlots.size() ? resource->mipStorageSlots[mip] : resource->storageSlot;
    }
    [[nodiscard]] auto bufferObject(BufferHandle handle) const -> const gfx::Buffer* {
        const ExecutedResource* resource = buffer(handle);
        return resource != nullptr ? resource->buffer : nullptr;
    }
    [[nodiscard]] auto bufferAddress(BufferHandle handle) const -> gfx::DeviceAddress {
        const ExecutedResource* resource = buffer(handle);
        return resource != nullptr ? resource->address : 0;
    }
    [[nodiscard]] auto accelerationStructureObject(AccelerationStructureHandle handle) const
        -> const gfx::AccelerationStructure& {
        const ExecutedResource* resource = accelerationStructure(handle);
        static const gfx::AccelerationStructure empty;
        return resource != nullptr ? resource->accelerationStructure : empty;
    }

   private:
    [[nodiscard]] auto find(uint32_t id, uint32_t version) const -> const ExecutedResource* {
        if (resources_ == nullptr) {
            return nullptr;
        }
        const auto it = resources_->find(id);
        if (it == resources_->end() || it->second.version != version) {
            return nullptr;
        }
        return &it->second;
    }

    gfx::CommandEncoder* cmd_ = nullptr;
    uint64_t frameIndex_ = 0;
    uint32_t frameSlot_ = 0;
    const std::unordered_map<uint32_t, ExecutedResource>* resources_ = nullptr;
    const void* runtime_ = nullptr;
    const void* tooling_ = nullptr;
};

using RecordFn = std::function<void(gfx::CommandEncoder&, const PassContext&)>;

struct PassOptions {
    std::vector<std::string> after;
    std::vector<std::string> before;
    // Root of the graph: keep this pass even when nothing reads its outputs.
    bool sideEffect = false;
    // Keep for diagnostics/timing even if it would be culled.
    bool neverCull = false;
    // Declared scope of the pass (see PassKind): fills stage/access/layout left empty by a use.
    PassKind kind = PassKind::Custom;
};

struct Lifetime {
    uint32_t firstPass = UINT32_MAX;
    uint32_t lastPass = 0;
    bool used = false;

    [[nodiscard]] auto valid() const -> bool {
        return used;
    }
};

struct AliasAssignment {
    uint32_t resourceId = kInvalidHandle;
    uint32_t version = 0;
    ResourceKind kind = ResourceKind::Texture;
    uint32_t group = 0;  // one memory block per alias class
    uint64_t offset = 0;
    uint64_t size = 0;
    uint64_t alignment = 1;
    bool dedicated = false;
    bool aliased = false;
};

struct AliasPlan {
    std::vector<AliasAssignment> assignments;
    uint64_t totalSize = 0;
    uint64_t aliasBytesSaved = 0;
    uint32_t aliasCount = 0;
    uint32_t dedicatedCount = 0;
    uint32_t blockCount = 0;

    [[nodiscard]] auto find(uint32_t resourceId, uint32_t version) const -> const AliasAssignment*;
};

struct GraphStats {
    uint32_t createdTextures = 0;
    uint32_t createdBuffers = 0;
    uint32_t createdAccelerationStructures = 0;
    uint32_t importedResources = 0;
    uint32_t transientResources = 0;
    uint32_t passesDeclared = 0;
    uint32_t passesCulled = 0;
    uint32_t passesExecuted = 0;
    uint32_t aliasableResources = 0;
    uint32_t aliasedResources = 0;
    uint32_t dedicatedResources = 0;
    uint64_t barrierCount = 0;

    uint64_t transientBytesSummed = 0;  // one dedicated allocation per used transient
    uint64_t transientBytesPeak = 0;    // maximum bytes live at once, from the pass lifetimes
    uint64_t transientBytesSaved = 0;   // bytes reclaimed by aliasing (aliasPlan().aliasBytesSaved)
};

struct CompiledResource {
    uint32_t id = kInvalidHandle;
    uint32_t version = 0;
    ResourceKind kind = ResourceKind::Texture;
    std::string name;
    bool imported = false;
    bool transient = true;
    bool used = false;
    TextureDesc texture;
    BufferDesc buffer;
    AccelerationStructureDesc accelerationStructure;
    const gfx::Image* image = nullptr;
    gfx::ImageView view;
    const gfx::Buffer* bufferObject = nullptr;
    gfx::AccelerationStructure accelerationStructureObject;
    uint32_t sampledSlot = kInvalidHandle;
    uint32_t storageSlot = kInvalidHandle;
    ResourceState initialState;
    ResourceState finalState;
    Lifetime lifetime;
    bool hasAlias = false;
    AliasAssignment alias;
};

struct CompiledPass {
    std::string name;
    uint32_t sourceIndex = 0;
    RecordFn record;
    std::vector<TextureUse> textures;
    std::vector<BufferUse> buffers;
    std::vector<AccelerationStructureUse> accelerationStructures;
    std::vector<uint32_t> dependencies;  // source pass indices this pass must follow
    PassBarriers barriers;
};

class CompiledGraph {
   public:
    [[nodiscard]] auto resources() const -> std::span<const CompiledResource> {
        return resources_;
    }
    [[nodiscard]] auto passes() const -> std::span<const CompiledPass> {
        return passes_;
    }
    [[nodiscard]] auto aliasPlan() const -> const AliasPlan& {
        return alias_;
    }
    [[nodiscard]] auto stats() const -> const GraphStats& {
        return stats_;
    }
    [[nodiscard]] auto culledPasses() const -> std::span<const std::string> {
        return culledPasses_;
    }
    [[nodiscard]] auto referenceExtent() const -> gfx::Extent2D {
        return referenceExtent_;
    }
    [[nodiscard]] auto finalState(uint32_t resourceId) const -> const ResourceState*;
    // Compile-time final states (used by one-off debug graphs that commit without a frame execute).
    [[nodiscard]] auto finalStates() const -> const std::unordered_map<uint32_t, ResourceState>&;

    [[nodiscard]] auto findTexture(TextureHandle handle) const -> const CompiledResource*;
    [[nodiscard]] auto findBuffer(BufferHandle handle) const -> const CompiledResource*;
    [[nodiscard]] auto findAccelerationStructure(AccelerationStructureHandle handle) const -> const CompiledResource*;

    // Deterministic, human-readable description of the compiled frame.
    [[nodiscard]] auto dump() const -> std::string;

   private:
    friend class RenderGraph;

    [[nodiscard]] auto find(uint32_t id, uint32_t version) const -> const CompiledResource*;

    std::vector<CompiledResource> resources_;
    std::vector<CompiledPass> passes_;
    std::unordered_map<uint32_t, size_t> indexById_;
    std::unordered_map<uint32_t, ResourceState> finalStates_;
    AliasPlan alias_;
    GraphStats stats_;
    std::vector<std::string> culledPasses_;
    gfx::Extent2D referenceExtent_{};
};

auto solveFrameBarriers(const CompiledGraph& graph, const ImportBindings& imports,
                        std::unordered_map<ResId, ResourceState>& state) -> std::vector<PassBarriers>;

class RenderGraph {
   public:
    RenderGraph();
    ~RenderGraph();
    RenderGraph(RenderGraph&&) noexcept;
    auto operator=(RenderGraph&&) noexcept -> RenderGraph&;
    RenderGraph(const RenderGraph&) = delete;
    auto operator=(const RenderGraph&) -> RenderGraph& = delete;

    // Drops all resources and passes. Existing handles become stale.
    void reset();

    // Reference extent used to resolve relative SizeSpecs (normally the swapchain).
    void setReferenceExtent(gfx::Extent2D extent);
    [[nodiscard]] auto referenceExtent() const -> gfx::Extent2D;

    [[nodiscard]] auto createTexture(const TextureDesc& desc, std::string name = {}) -> TextureHandle;
    // Transient from the ergonomic description (name travels in the desc).
    [[nodiscard]] auto createTransient(const TransientDesc& desc) -> TextureHandle;
    [[nodiscard]] auto createBuffer(const BufferDesc& desc, std::string name = {}) -> BufferHandle;
    [[nodiscard]] auto createAccelerationStructure(const AccelerationStructureDesc& desc, std::string name = {})
        -> AccelerationStructureHandle;

    [[nodiscard]] auto importTexture(const gfx::Image& image, const TextureDesc& desc, ResourceState init = {},
                                     std::string name = {}) -> TextureHandle;
    [[nodiscard]] auto importTexture(const gfx::Image& image, const gfx::ImageView& view, const TextureDesc& desc,
                                     ResourceState init = {}, std::string name = {}) -> TextureHandle;
    [[nodiscard]] auto importTexture(const gfx::Image& image, const TextureDesc& desc, const TextureImport& import,
                                     ResourceState init = {}, std::string name = {}) -> TextureHandle;
    [[nodiscard]] auto importBuffer(const gfx::Buffer& buffer, const BufferDesc& desc, ResourceState init = {},
                                    std::string name = {}) -> BufferHandle;
    [[nodiscard]] auto importAccelerationStructure(const gfx::AccelerationStructure& accelerationStructure,
                                                   const AccelerationStructureDesc& desc, std::string name = {})
        -> AccelerationStructureHandle;

    auto addPass(std::string name, PassUsageVisitor usages, RecordFn record, PassOptions options = {}) -> PassId;
    auto addPass(std::string name, RecordFn record, PassOptions options = {}) -> PassId;

    auto addPass(std::string name, PassKind kind, PassUsageVisitor usages, RecordFn record, PassOptions options = {})
        -> PassId;

    template <typename Params>
    auto addPass(std::string name, const Params& params, RecordFn record, PassOptions options = {}) -> PassId {
        PassUsageVisitor visitor;
        params.visit(visitor);
        return addPass(std::move(name), std::move(visitor), std::move(record), std::move(options));
    }

    template <typename Params>
    auto addPass(std::string name, PassKind kind, const Params& params, RecordFn record, PassOptions options = {})
        -> PassId {
        PassUsageVisitor visitor;
        params.visit(visitor);
        return addPass(std::move(name), kind, std::move(visitor), std::move(record), std::move(options));
    }

    template <typename Params, typename Fn>
        requires(requires(const Params& params, PassUsageVisitor& visitor) { params.visit(visitor); } &&
                 (std::is_invocable_v<Fn&, PassContext&, const Params&> ||
                  std::is_invocable_v<Fn&, gfx::CommandEncoder&, PassContext&, const Params&>))
    auto addPass(std::string name, Params params, Fn record, PassOptions options = {}) -> PassId {
        return addPass<Params, Fn>(std::move(name), PassKind::Custom, std::move(params), std::move(record),
                                   std::move(options));
    }

    template <typename Params, typename Fn>
        requires(requires(const Params& params, PassUsageVisitor& visitor) { params.visit(visitor); } &&
                 (std::is_invocable_v<Fn&, PassContext&, const Params&> ||
                  std::is_invocable_v<Fn&, gfx::CommandEncoder&, PassContext&, const Params&>))
    auto addPass(std::string name, PassKind kind, Params params, Fn record, PassOptions options = {}) -> PassId {
        static_assert(std::is_trivially_copyable_v<Params>,
                      "addPass<Params>: Params is copied into the record callback; keep it trivially copyable "
                      "(handles and declaration-time values only, no per-frame state)");
        PassUsageVisitor visitor;
        params.visit(visitor);
        RecordFn callback = [params, record = std::move(record)](gfx::CommandEncoder& cmd,
                                                                const PassContext& declared) mutable {
            // A mutable copy lets a callback take `PassContext&` or `const PassContext&`.
            PassContext ctx = declared;
            if constexpr (std::is_invocable_v<Fn&, gfx::CommandEncoder&, PassContext&, const Params&>) {
                record(cmd, ctx, params);
            } else {
                record(ctx, params);
            }
        };
        return addPass(std::move(name), kind, std::move(visitor), std::move(callback), std::move(options));
    }

    // Validates, culls, computes lifetimes, plans aliasing and solves barriers.
    [[nodiscard]] auto compile() const -> std::expected<CompiledGraph, std::string>;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rg
