#include "gfx/graph.hpp"

#include "gfx/api/types.hpp"

#include "gfx/resources.hpp"

#include <cassert>
#include <cstdio>
#include <cmath>
#include <cstddef>

#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace {

using Cells = std::vector<ImageRegionState>;

constexpr gfx::Access kWriteAccess =
    gfx::Access::ShaderWrite | gfx::Access::ShaderStorageWrite | gfx::Access::TransferWrite |
    gfx::Access::ColorAttachmentWrite | gfx::Access::DepthStencilAttachmentWrite |
    gfx::Access::HostWrite | gfx::Access::MemoryWrite | gfx::Access::AccelerationStructureWrite |
    gfx::Access::VideoDecodeWrite | gfx::Access::VideoEncodeWrite;

auto isWrite(gfx::Access access) -> bool {
    return (access & kWriteAccess) != gfx::Access::None;
}

// One state transition of one region by one use. `barrier` is false when nothing has to be emitted.
struct Step {
    bool barrier = false;
    gfx::Stage srcStage = gfx::Stage::None;
    gfx::Access srcAccess = gfx::Access::None;
    gfx::ImageState oldLayout = gfx::ImageState::Undefined;
    gfx::ImageState newLayout = gfx::ImageState::Undefined;
};

auto covered(const std::vector<StateScope>& visible, gfx::Stage stage, gfx::Access access) -> bool {
    return std::ranges::any_of(
        visible, [&](const StateScope& v) { return (stage & ~v.stage) == gfx::Stage::None && (access & ~v.access) == gfx::Access::None; });
}

auto step(ImageRegionState& s, gfx::Stage stage, gfx::Access access, gfx::ImageState layout) -> Step {
    const gfx::ImageState newLayout = layout != gfx::ImageState::Undefined ? layout : s.layout;
    const bool write = isWrite(access);
    Step r{.oldLayout = s.layout, .newLayout = newLayout};

    if (newLayout != s.layout) {
        // Layout transition: waits for the last write and every reader since, then acts as a write.
        r.barrier = true;
        r.srcStage = (s.written ? s.stage : gfx::Stage::None) | s.readStages;
        r.srcAccess = s.written ? s.access : gfx::Access::None;
        s.stage = stage;
        s.access = access;
        s.layout = newLayout;
        s.written = true;
        s.readStages = gfx::Stage::None;
        s.visible.clear();
        if (!write) {
            s.visible.push_back({stage, access});  // the transition is already visible to this read scope
            s.readStages = stage;                  // and this use is a reader the next write must wait for
        }
    } else if (write) {
        if (s.written || s.readStages != gfx::Stage::None) {  // WAW / WAR / WAW-after-RAW; a first write has nothing to wait for
            r.barrier = true;
            r.srcStage = (s.written ? s.stage : gfx::Stage::None) | s.readStages;
            r.srcAccess = s.written ? s.access : gfx::Access::None;
        }
        s.stage = stage;
        s.access = access;
        s.written = true;
        s.readStages = gfx::Stage::None;
        s.visible.clear();
    } else {
        if (s.written && !covered(s.visible, stage, access)) {  // RAW
            r.barrier = true;
            r.srcStage = s.stage;
            r.srcAccess = s.access;
            s.visible.push_back({stage, access});
        }
        s.readStages |= stage;
    }
    return r;
}

auto sameState(const ImageRegionState& a, const ImageRegionState& b) -> bool {
    return a.stage == b.stage && a.access == b.access && a.layout == b.layout && a.written == b.written &&
           a.readStages == b.readStages && a.visible == b.visible;
}

auto isWhole(const ImageRegionState& c, uint32_t mips, uint32_t layers) -> bool {
    return c.mip0 == 0 && c.mip1 == mips && c.layer0 == 0 && c.layer1 == layers;
}

// Unknown counts (0) mean "unbounded".
auto boundOf(uint32_t count) -> uint32_t {
    return count == 0 ? UINT32_MAX : count;
}

auto fromResource(const ResourceState& rs, uint32_t mips, uint32_t layers) -> Cells {
    if (!rs.regions.empty()) {
        return rs.regions;
    }
    ImageRegionState whole;
    whole.mip1 = mips;
    whole.layer1 = layers;
    whole.stage = rs.stage;
    whole.access = rs.access;
    whole.layout = rs.layout;
    whole.written = rs.written;
    whole.visible = rs.visible;
    whole.readStages = rs.readStages;
    return {std::move(whole)};
}

void toResource(Cells cells, ResourceState& rs, uint32_t mips, uint32_t layers) {
    const ImageRegionState& first = cells.front();
    rs.stage = first.stage;
    rs.access = first.access;
    rs.layout = first.layout;
    rs.written = first.written;
    rs.visible = first.visible;
    rs.readStages = first.readStages;
    if (cells.size() == 1 && isWhole(first, mips, layers)) {
        rs.regions.clear();
    } else {
        rs.regions = std::move(cells);
    }
}

void sortCells(Cells& cells) {
    std::ranges::sort(cells, [](const ImageRegionState& a, const ImageRegionState& b) {
        return a.mip0 != b.mip0 ? a.mip0 < b.mip0 : a.layer0 < b.layer0;
    });
}

void mergeCells(Cells& cells) {
    bool merged = true;
    while (merged) {
        merged = false;
        for (size_t i = 0; i < cells.size() && !merged; ++i) {
            for (size_t j = i + 1; j < cells.size() && !merged; ++j) {
                ImageRegionState& a = cells[i];
                const ImageRegionState& b = cells[j];
                if (!sameState(a, b)) {
                    continue;
                }
                if (a.layer0 == b.layer0 && a.layer1 == b.layer1 && a.mip1 == b.mip0) {
                    a.mip1 = b.mip1;
                } else if (a.layer0 == b.layer0 && a.layer1 == b.layer1 && b.mip1 == a.mip0) {
                    a.mip0 = b.mip0;
                } else if (a.mip0 == b.mip0 && a.mip1 == b.mip1 && a.layer1 == b.layer0) {
                    a.layer1 = b.layer1;
                } else if (a.mip0 == b.mip0 && a.mip1 == b.mip1 && b.layer1 == a.layer0) {
                    a.layer0 = b.layer0;
                } else {
                    continue;
                }
                cells.erase(cells.begin() + static_cast<std::ptrdiff_t>(j));
                merged = true;
            }
        }
    }
    sortCells(cells);
}

auto endOf(uint32_t base, uint32_t count) -> uint32_t {
    if (count == gfx::kRemaining) {  // == gfx::kRemaining
        return UINT32_MAX;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(uint64_t{base} + count, UINT32_MAX));
}

auto countOf(uint32_t begin, uint32_t end) -> uint32_t {
    return end == UINT32_MAX ? gfx::kRemaining : end - begin;
}

// Debug check: a resource is listed once per pass (images: once per disjoint mip/layer range).
[[maybe_unused]] auto passUsesAreDistinct(const PassDecl& pass) -> bool {
    for (size_t i = 0; i < pass.buffers.size(); ++i) {
        for (size_t j = i + 1; j < pass.buffers.size(); ++j) {
            if (pass.buffers[i].res == pass.buffers[j].res) {
                return false;
            }
        }
        for (const ImageUse& img : pass.images) {
            if (img.res == pass.buffers[i].res) {
                return false;
            }
        }
    }
    for (size_t i = 0; i < pass.images.size(); ++i) {
        const ImageUse& a = pass.images[i];
        for (size_t j = i + 1; j < pass.images.size(); ++j) {
            const ImageUse& b = pass.images[j];
            if (a.res != b.res) {
                continue;
            }
            const bool mipsOverlap = a.range.baseMipLevel < endOf(b.range.baseMipLevel, b.range.mipLevelCount) &&
                                     b.range.baseMipLevel < endOf(a.range.baseMipLevel, a.range.mipLevelCount);
            const bool layersOverlap = a.range.baseArrayLayer < endOf(b.range.baseArrayLayer, b.range.layerCount) &&
                                       b.range.baseArrayLayer < endOf(a.range.baseArrayLayer, a.range.layerCount);
            if (mipsOverlap && layersOverlap) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

auto solveBarriers(std::span<const PassDecl> passes, std::unordered_map<ResId, ResourceState>& state)
    -> std::vector<PassBarriers> {
    std::vector<PassBarriers> out;
    out.reserve(passes.size());
    struct Work {
        Cells cells;
        uint32_t mips = UINT32_MAX;
        uint32_t layers = UINT32_MAX;
    };
    std::unordered_map<ResId, Work> work;  // resources touched so far in this solve

    const auto workOf = [&](ResId res) -> Work& {
        auto it = work.find(res);
        if (it == work.end()) {
            Work w;
            const auto st = state.find(res);
            if (st != state.end()) {
                w.mips = boundOf(st->second.mipLevels);
                w.layers = boundOf(st->second.arrayLayers);
            }
            w.cells = st == state.end() ? Cells{ImageRegionState{}} : fromResource(st->second, w.mips, w.layers);
            it = work.emplace(res, std::move(w)).first;
        }
        return it->second;
    };

    for (const PassDecl& pass : passes) {
        assert(passUsesAreDistinct(pass) && "a pass lists the same resource twice");
        PassBarriers& pb = out.emplace_back();

        for (const BufferUse& use : pass.buffers) {
            ImageRegionState& s = workOf(use.res).cells.front();  // buffers are never split
            const Step st = step(s, use.stage, use.access, gfx::ImageState::Undefined);
            if (st.barrier) {
                pb.buffers.push_back({.res = use.res,
                                      .srcStage = st.srcStage,
                                      .srcAccess = st.srcAccess,
                                      .dstStage = use.stage,
                                      .dstAccess = use.access});
            }
        }

        for (const ImageUse& use : pass.images) {
            Work& w = workOf(use.res);
            Cells& cells = w.cells;
            // REMAINING and over-long counts resolve against the real image size.
            const uint32_t um0 = use.range.baseMipLevel;
            const uint32_t um1 = std::min(endOf(um0, use.range.mipLevelCount), w.mips);
            const uint32_t ul0 = use.range.baseArrayLayer;
            const uint32_t ul1 = std::min(endOf(ul0, use.range.layerCount), w.layers);
            assert(um0 < um1 && ul0 < ul1 && "image use outside the imported image");

            Cells next;
            next.reserve(cells.size() + 4);
            const auto keep = [&](const ImageRegionState& base, uint32_t m0, uint32_t m1, uint32_t l0, uint32_t l1) {
                if (m0 < m1 && l0 < l1) {
                    ImageRegionState& c = next.emplace_back(base);
                    c.mip0 = m0;
                    c.mip1 = m1;
                    c.layer0 = l0;
                    c.layer1 = l1;
                }
            };
            for (const ImageRegionState& c : cells) {
                const uint32_t i0 = std::max(c.mip0, um0);
                const uint32_t i1 = std::min(c.mip1, um1);
                const uint32_t j0 = std::max(c.layer0, ul0);
                const uint32_t j1 = std::min(c.layer1, ul1);
                if (i0 >= i1 || j0 >= j1) {
                    next.push_back(c);  // not touched by this use
                    continue;
                }
                // Split the untouched remainder off, then apply the use to the intersection.
                keep(c, c.mip0, i0, c.layer0, c.layer1);
                keep(c, i1, c.mip1, c.layer0, c.layer1);
                keep(c, i0, i1, c.layer0, j0);
                keep(c, i0, i1, j1, c.layer1);
                ImageRegionState& hit = next.emplace_back(c);
                hit.mip0 = i0;
                hit.mip1 = i1;
                hit.layer0 = j0;
                hit.layer1 = j1;
                const Step st = step(hit, use.stage, use.access, use.layout);
                if (st.barrier) {
                    pb.images.push_back({.res = use.res,
                                         .range = {.aspect = use.range.aspect,
                                                   .baseMipLevel = i0,
                                                   .mipLevelCount = countOf(i0, i1),
                                                   .baseArrayLayer = j0,
                                                   .layerCount = countOf(j0, j1)},
                                         .srcStage = st.srcStage,
                                         .srcAccess = st.srcAccess,
                                         .dstStage = use.stage,
                                         .dstAccess = use.access,
                                         .oldLayout = st.oldLayout,
                                         .newLayout = st.newLayout});
                }
            }
            cells = std::move(next);
            mergeCells(cells);
        }
    }

    for (auto& [res, w] : work) {
        toResource(std::move(w.cells), state[res], w.mips, w.layers);
    }
    return out;
}

namespace rg {
namespace {

struct ResourceRecord {
    uint32_t id = kInvalidHandle;
    uint32_t version = 0;
    bool alive = false;
    bool imported = false;
    ResourceKind kind = ResourceKind::Texture;
    std::string name;
    TextureDesc texture;
    BufferDesc buffer;
    AccelerationStructureDesc accelerationStructure;
    gfx::Image image;
    gfx::ImageView view;
    gfx::Buffer vkBuffer;
    gfx::AccelerationStructure vkAccelerationStructure;
    uint32_t sampledSlot = kInvalidHandle;
    uint32_t storageSlot = kInvalidHandle;
    ResourceState initialState;
};

struct PassRecord {
    std::string name;
    PassUsageVisitor usages;
    RecordFn record;
    PassOptions options;
    uint32_t index = 0;
};

auto allocateResource(std::vector<ResourceRecord>& resources, ResourceKind kind) -> ResourceRecord& {
    for (size_t i = 0; i < resources.size(); ++i) {
        ResourceRecord& record = resources[i];
        if (record.alive) {
            continue;
        }
        const uint32_t nextVersion = record.version + 1;
        record = ResourceRecord{};
        record.id = static_cast<uint32_t>(i);
        record.version = nextVersion == 0 ? 1 : nextVersion;
        record.kind = kind;
        record.alive = true;
        return record;
    }
    resources.push_back({.id = static_cast<uint32_t>(resources.size()), .version = 1, .alive = true, .kind = kind});
    return resources.back();
}

auto alignUp(uint64_t value, uint64_t alignment) -> uint64_t {
    if (alignment <= 1) {
        return value;
    }
    return (value + alignment - 1) / alignment * alignment;
}


auto estimateTextureSize(const TextureDesc& desc, gfx::Extent2D reference) -> uint64_t {
    const gfx::Extent2D extent = desc.size.resolve(reference);
    uint64_t width = extent.width == 0 ? 1 : extent.width;
    uint64_t height = extent.height == 0 ? 1 : extent.height;
    const uint64_t bytesPerPixel = formatPixelBytes(desc.format);
    const uint32_t mipLevels = desc.mipLevels == 0 ? 1 : desc.mipLevels;
    uint64_t total = 0;
    for (uint32_t mip = 0; mip < mipLevels; ++mip) {
        total += width * height * bytesPerPixel;
        width = std::max<uint64_t>(1, width / 2);
        height = std::max<uint64_t>(1, height / 2);
    }
    total *= desc.arrayLayers == 0 ? 1 : desc.arrayLayers;
    total *= static_cast<uint64_t>(desc.samples);
    return total;
}

auto resourceSize(const ResourceRecord& resource, gfx::Extent2D reference) -> uint64_t {
    switch (resource.kind) {
        case ResourceKind::Texture:
            return resource.texture.memorySize != 0 ? resource.texture.memorySize
                                                    : estimateTextureSize(resource.texture, reference);
        case ResourceKind::Buffer:
            return resource.buffer.size;
        case ResourceKind::AccelerationStructure:
            return resource.accelerationStructure.size;
    }
    return 0;
}

auto resourceAlignment(const ResourceRecord& resource) -> uint64_t {
    switch (resource.kind) {
        case ResourceKind::Texture:
            return resource.texture.memoryAlignment != 0 ? resource.texture.memoryAlignment : 256;
        case ResourceKind::Buffer:
            return resource.buffer.memoryAlignment != 0 ? resource.buffer.memoryAlignment : 256;
        case ResourceKind::AccelerationStructure:
            return 256;
    }
    return 256;
}

auto resourceDedicated(const ResourceRecord& resource) -> bool {
    switch (resource.kind) {
        case ResourceKind::Texture:
            return resource.texture.dedicated;
        case ResourceKind::Buffer:
            return resource.buffer.dedicated;
        case ResourceKind::AccelerationStructure:
            return resource.accelerationStructure.dedicated;
    }
    return true;
}

auto kindName(ResourceKind kind) -> const char* {
    switch (kind) {
        case ResourceKind::Texture:
            return "texture";
        case ResourceKind::Buffer:
            return "buffer";
        case ResourceKind::AccelerationStructure:
            return "acceleration-structure";
    }
    return "unknown";
}

auto modeName(UsageMode mode) -> const char* {
    switch (mode) {
        case UsageMode::Read:
            return "read";
        case UsageMode::Write:
            return "write";
        case UsageMode::ReadWrite:
            return "readwrite";
    }
    return "unknown";
}

auto endOfRange(uint32_t base, uint32_t count) -> uint32_t {
    if (count == gfx::kRemaining) {
        return UINT32_MAX;
    }
    const uint64_t end = static_cast<uint64_t>(base) + count;
    return end > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(end);
}


auto resolveTextureRange(gfx::SubresourceRange range, uint32_t mips, uint32_t layers) -> gfx::SubresourceRange {
    if (range.mipLevelCount == gfx::kRemaining) {
        range.mipLevelCount = mips - range.baseMipLevel;
    }
    if (range.layerCount == gfx::kRemaining) {
        range.layerCount = layers - range.baseArrayLayer;
    }
    return range;
}

auto textureRangeCovered(const gfx::SubresourceRange& read, const std::vector<gfx::SubresourceRange>& written,
                         uint32_t mips, uint32_t layers) -> bool {
    const gfx::SubresourceRange r = resolveTextureRange(read, mips, layers);
    for (gfx::Aspect aspect = gfx::Aspect::Color; aspect <= gfx::Aspect::Stencil;
         aspect = static_cast<gfx::Aspect>(static_cast<uint32_t>(aspect) << 1)) {
        if ((r.aspect & aspect) == gfx::Aspect::None) {
            continue;
        }
        for (uint32_t mip = r.baseMipLevel; mip < r.baseMipLevel + r.mipLevelCount; ++mip) {
            for (uint32_t layer = r.baseArrayLayer; layer < r.baseArrayLayer + r.layerCount; ++layer) {
                bool covered = false;
                for (const gfx::SubresourceRange& w0 : written) {
                    const gfx::SubresourceRange w = resolveTextureRange(w0, mips, layers);
                    if ((w.aspect & aspect) != gfx::Aspect::None && mip >= w.baseMipLevel && mip < w.baseMipLevel + w.mipLevelCount &&
                        layer >= w.baseArrayLayer && layer < w.baseArrayLayer + w.layerCount) {
                        covered = true;
                        break;
                    }
                }
                if (!covered) {
                    return false;
                }
            }
        }
    }
    return true;
}

auto rangesOverlap(const gfx::SubresourceRange& a, const gfx::SubresourceRange& b) -> bool {
    const bool mipsOverlap = a.baseMipLevel < endOfRange(b.baseMipLevel, b.mipLevelCount) &&
                             b.baseMipLevel < endOfRange(a.baseMipLevel, a.mipLevelCount);
    const bool layersOverlap = a.baseArrayLayer < endOfRange(b.baseArrayLayer, b.layerCount) &&
                               b.baseArrayLayer < endOfRange(a.baseArrayLayer, a.layerCount);
    return mipsOverlap && layersOverlap;
}

auto lookupResource(const std::vector<ResourceRecord>& resources, uint32_t id, uint32_t version, ResourceKind expected,
                    std::string_view pass, std::string& error) -> const ResourceRecord* {
    if (id >= resources.size()) {
        error = "pass '" + std::string(pass) + "' references a resource that does not exist";
        return nullptr;
    }
    const ResourceRecord& resource = resources[id];
    if (!resource.alive) {
        error = "pass '" + std::string(pass) + "' references a destroyed resource";
        return nullptr;
    }
    if (resource.version != version) {
        error = "pass '" + std::string(pass) + "' references a stale resource";
        return nullptr;
    }
    if (resource.kind != expected) {
        error = "pass '" + std::string(pass) + "' uses a " + kindName(expected) + " handle for a " +
                kindName(resource.kind);
        return nullptr;
    }
    return &resource;
}

struct AliasKey {
    uint32_t kind = 0;
    uint32_t format = 0;
    uint32_t samples = 0;
    uint32_t imageUsage = 0;
    uint32_t bufferUsage = 0;

    friend auto operator<=>(const AliasKey&, const AliasKey&) -> std::strong_ordering = default;
};

struct AliasItem {
    const ResourceRecord* resource = nullptr;
    const Lifetime* lifetime = nullptr;
    uint64_t size = 0;
    uint64_t alignment = 1;
};

}  // namespace

struct RenderGraph::Impl {
    std::vector<ResourceRecord> resources;
    std::vector<PassRecord> passes;
    gfx::Extent2D referenceExtent{};
};

auto SizeSpec::absolute(uint32_t w, uint32_t h) -> SizeSpec {
    SizeSpec spec;
    spec.mode = Mode::Absolute;
    spec.width = w;
    spec.height = h;
    return spec;
}

auto SizeSpec::relative(float sx, float sy) -> SizeSpec {
    SizeSpec spec;
    spec.mode = Mode::Relative;
    spec.scaleX = sx;
    spec.scaleY = sy;
    return spec;
}

auto SizeSpec::relative(float scale) -> SizeSpec {
    return relative(scale, scale);
}

auto SizeSpec::divided(uint32_t d) -> SizeSpec {
    SizeSpec spec;
    spec.mode = Mode::Relative;
    spec.divisor = d == 0 ? 1 : d;
    return spec;
}

auto SizeSpec::resolve(gfx::Extent2D reference) const -> gfx::Extent2D {
    if (mode == Mode::Absolute) {
        return {.width = width, .height = height};
    }
    const float divisorValue = static_cast<float>(divisor == 0 ? 1 : divisor);
    const auto scale = [](float value, float factor) {
        const float scaled = value * factor;
        return scaled <= 1.0f ? 1u : static_cast<uint32_t>(std::lround(scaled));
    };
    return {.width = scale(static_cast<float>(reference.width), scaleX / divisorValue),
            .height = scale(static_cast<float>(reference.height), scaleY / divisorValue)};
}

void PassUsageVisitor::texture(TextureHandle handle, UsageMode mode, gfx::Stage stage, gfx::Access access,
                               gfx::ImageState layout, gfx::SubresourceRange range) {
    textures.push_back(
        {.handle = handle, .mode = mode, .stage = stage, .access = access, .layout = layout, .range = range});
}

void PassUsageVisitor::buffer(BufferHandle handle, UsageMode mode, gfx::Stage stage, gfx::Access access) {
    buffers.push_back({.handle = handle, .mode = mode, .stage = stage, .access = access});
}

auto passKindStage(const PassKind kind) -> gfx::Stage {
    switch (kind) {
        case PassKind::Custom:
            return gfx::Stage::None;
        case PassKind::Compute:
            return gfx::Stage::ComputeShader;
        case PassKind::Graphics:
        case PassKind::Mesh:
            return gfx::Stage::AllGraphics;
        case PassKind::Transfer:
            return gfx::Stage::AllTransfer;
    }
    return gfx::Stage::None;
}

namespace {

auto fillTextureUse(const PassKind kind, TextureUse& use) -> void {
    if (use.stage == gfx::Stage::None) {
        use.stage = passKindStage(kind);
    }
    const bool needAccess = use.access == gfx::Access::None;
    const bool needLayout = use.layout == gfx::ImageState::Undefined;
    if (!needAccess && !needLayout) {
        return;
    }
    gfx::Access access = gfx::Access::None;
    gfx::ImageState layout = gfx::ImageState::Undefined;
    switch (kind) {
        case PassKind::Compute:
            switch (use.mode) {
                case UsageMode::Read:
                    access = gfx::Access::ShaderSampledRead;
                    layout = gfx::ImageState::ShaderReadOnly;
                    break;
                case UsageMode::Write:
                    access = gfx::Access::ShaderStorageWrite;
                    layout = gfx::ImageState::General;
                    break;
                case UsageMode::ReadWrite:
                    access = gfx::Access::ShaderStorageRead | gfx::Access::ShaderStorageWrite;
                    layout = gfx::ImageState::General;
                    break;
            }
            break;
        case PassKind::Graphics:
        case PassKind::Mesh:
            switch (use.mode) {
                case UsageMode::Read:
                    access = gfx::Access::ShaderSampledRead;
                    layout = gfx::ImageState::ShaderReadOnly;
                    break;
                case UsageMode::Write:
                    access = gfx::Access::ColorAttachmentWrite;
                    layout = gfx::ImageState::ColorAttachment;
                    break;
                case UsageMode::ReadWrite:
                    access = gfx::Access::ColorAttachmentRead | gfx::Access::ColorAttachmentWrite;
                    layout = gfx::ImageState::ColorAttachment;
                    break;
            }
            break;
        case PassKind::Transfer:
            switch (use.mode) {
                case UsageMode::Read:
                    access = gfx::Access::TransferRead;
                    layout = gfx::ImageState::TransferSrc;
                    break;
                case UsageMode::Write:
                case UsageMode::ReadWrite:
                    access = gfx::Access::TransferWrite;
                    layout = gfx::ImageState::TransferDst;
                    break;
            }
            break;
        case PassKind::Custom:
            break;
    }
    if (needAccess) {
        use.access = access;
    }
    if (needLayout) {
        use.layout = layout;
    }
}

auto fillBufferUse(const PassKind kind, BufferUse& use) -> void {
    if (use.stage == gfx::Stage::None) {
        use.stage = passKindStage(kind);
    }
    if (use.access != gfx::Access::None) {
        return;
    }
    switch (use.mode) {
        case UsageMode::Read:
            use.access = gfx::Access::ShaderStorageRead;
            break;
        case UsageMode::Write:
            use.access = gfx::Access::ShaderStorageWrite;
            break;
        case UsageMode::ReadWrite:
            use.access = gfx::Access::ShaderStorageRead | gfx::Access::ShaderStorageWrite;
            break;
    }
}

auto fillAccelerationStructureUse(const PassKind kind, AccelerationStructureUse& use) -> void {
    if (use.stage == gfx::Stage::None) {
        use.stage = passKindStage(kind);
    }
    if (use.access == gfx::Access::None) {
        use.access = gfx::Access::AccelerationStructureRead;
    }
}

// Fills empty stage/access/layout of every use from the pass kind. Custom = no-op.
auto resolveUsages(const PassKind kind, PassUsageVisitor& usages) -> void {
    if (kind == PassKind::Custom) {
        return;
    }
    for (TextureUse& use : usages.textures) {
        fillTextureUse(kind, use);
    }
    for (BufferUse& use : usages.buffers) {
        fillBufferUse(kind, use);
    }
    for (AccelerationStructureUse& use : usages.accelerationStructures) {
        fillAccelerationStructureUse(kind, use);
    }
}

}  // namespace

void PassUsageVisitor::accelerationStructure(AccelerationStructureHandle handle, UsageMode mode,
                                             gfx::Stage stage, gfx::Access access) {
    accelerationStructures.push_back({.handle = handle, .mode = mode, .stage = stage, .access = access});
}

auto AliasPlan::find(uint32_t resourceId, uint32_t version) const -> const AliasAssignment* {
    for (const AliasAssignment& assignment : assignments) {
        if (assignment.resourceId == resourceId && assignment.version == version) {
            return &assignment;
        }
    }
    return nullptr;
}

auto CompiledGraph::find(uint32_t id, uint32_t version) const -> const CompiledResource* {
    const auto it = indexById_.find(id);
    if (it == indexById_.end()) {
        return nullptr;
    }
    const CompiledResource& resource = resources_[it->second];
    return resource.version == version ? &resource : nullptr;
}

auto CompiledGraph::findTexture(TextureHandle handle) const -> const CompiledResource* {
    return find(handle.id, handle.version);
}

auto CompiledGraph::findBuffer(BufferHandle handle) const -> const CompiledResource* {
    return find(handle.id, handle.version);
}

auto CompiledGraph::findAccelerationStructure(AccelerationStructureHandle handle) const -> const CompiledResource* {
    return find(handle.id, handle.version);
}

auto CompiledGraph::finalState(uint32_t resourceId) const -> const ResourceState* {
    const auto it = finalStates_.find(resourceId);
    return it == finalStates_.end() ? nullptr : &it->second;
}

auto CompiledGraph::finalStates() const -> const std::unordered_map<uint32_t, ResourceState>& {
    return finalStates_;
}

auto CompiledGraph::dump() const -> std::string {
    std::ostringstream out;
    out << "render graph\n";
    out << "resources: " << resources_.size() << "\n";
    const auto nameOf = [&](uint32_t id) -> std::string {
        const auto it = indexById_.find(id);
        return it == indexById_.end() ? "<missing>" : resources_[it->second].name;
    };
    for (const CompiledResource& resource : resources_) {
        out << "  [" << resource.id << ":" << resource.version << "] \"" << resource.name << "\" "
            << kindName(resource.kind) << (resource.imported ? " imported" : " transient")
            << (resource.used ? " used" : " unused");
        if (resource.lifetime.used) {
            out << " lifetime=[" << resource.lifetime.firstPass << "," << resource.lifetime.lastPass << "]";
        }
        out << "\n";
        if (resource.kind == ResourceKind::Texture) {
            out << "    format=" << static_cast<uint32_t>(resource.texture.format)
                << " mips=" << resource.texture.mipLevels << " layers=" << resource.texture.arrayLayers
                << " samples=" << static_cast<uint32_t>(resource.texture.samples) << "\n";
        } else if (resource.kind == ResourceKind::Buffer) {
            out << "    size=" << resource.buffer.size << "\n";
        } else {
            out << "    size=" << resource.accelerationStructure.size << "\n";
        }
        if (resource.hasAlias) {
            out << "    alias group=" << resource.alias.group << " offset=" << resource.alias.offset
                << " size=" << resource.alias.size << " align=" << resource.alias.alignment
                << (resource.alias.dedicated ? " dedicated" : "") << (resource.alias.aliased ? " aliased" : "") << "\n";
        }
    }
    out << "passes: " << passes_.size() << "\n";
    for (const CompiledPass& pass : passes_) {
        out << "  [" << pass.sourceIndex << "] \"" << pass.name << "\" deps=[";
        for (size_t i = 0; i < pass.dependencies.size(); ++i) {
            if (i != 0) {
                out << ",";
            }
            out << pass.dependencies[i];
        }
        out << "]\n";
        for (const TextureUse& use : pass.textures) {
            out << "    texture \"" << nameOf(use.handle.id) << "\" " << modeName(use.mode) << " stage=" << static_cast<uint32_t>(use.stage)
                << " access=" << static_cast<uint32_t>(use.access) << " layout=" << static_cast<uint32_t>(use.layout) << " range=["
                << use.range.baseMipLevel << "+" << use.range.mipLevelCount << "," << use.range.baseArrayLayer << "+"
                << use.range.layerCount << "]\n";
        }
        for (const BufferUse& use : pass.buffers) {
            out << "    buffer \"" << nameOf(use.handle.id) << "\" " << modeName(use.mode) << " stage=" << static_cast<uint32_t>(use.stage)
                << " access=" << static_cast<uint32_t>(use.access) << "\n";
        }
        for (const AccelerationStructureUse& use : pass.accelerationStructures) {
            out << "    acceleration-structure \"" << nameOf(use.handle.id) << "\" " << modeName(use.mode)
                << " stage=" << static_cast<uint32_t>(use.stage) << " access=" << static_cast<uint32_t>(use.access) << "\n";
        }
        out << "    barriers buffers=" << pass.barriers.buffers.size() << " images=" << pass.barriers.images.size()
            << " memory=" << pass.barriers.memory.size() << "\n";
    }
    out << "alias: total=" << alias_.totalSize << " saved=" << alias_.aliasBytesSaved
        << " aliased=" << alias_.aliasCount << " dedicated=" << alias_.dedicatedCount << " blocks=" << alias_.blockCount
        << "\n";
    out << "stats: passes=" << stats_.passesExecuted << "/" << stats_.passesDeclared
        << " culled=" << stats_.passesCulled << " transient=" << stats_.transientResources
        << " imported=" << stats_.importedResources << " aliasable=" << stats_.aliasableResources
        << " aliased=" << stats_.aliasedResources << " dedicated=" << stats_.dedicatedResources
        << " barriers=" << stats_.barrierCount << "\n";
    out << "bytes: transient summed=" << stats_.transientBytesSummed << " peak=" << stats_.transientBytesPeak
        << " saved=" << stats_.transientBytesSaved << " planTotal=" << alias_.totalSize << "\n";
    out << "culled passes:";
    for (const std::string& name : culledPasses_) {
        out << " \"" << name << "\"";
    }
    out << "\n";
    return out.str();
}

auto solveFrameBarriers(const CompiledGraph& graph, const ImportBindings& imports,
                        std::unordered_map<ResId, ResourceState>& state) -> std::vector<PassBarriers> {
    state.clear();
    state.reserve(graph.resources().size());
    for (const CompiledResource& resource : graph.resources()) {
        if (!resource.used) {
            continue;
        }
        ResourceState resourceState;
        if (resource.imported) {
            const auto binding = imports.find(resource.id);
            if (binding == imports.end()) {
                std::fprintf(stderr, "blutmond: imported resource '%s' (id %u v%u) is used by the graph but has no per-frame binding\n",
                             resource.name.c_str(), resource.id, resource.version);
            }
            assert(binding != imports.end() && "a used imported resource has no per-frame binding");
            resourceState = binding != imports.end() ? binding->second.initialState : resource.initialState;
        }
        if (resource.kind == ResourceKind::Texture) {
            resourceState.mipLevels = resource.texture.mipLevels;
            resourceState.arrayLayers = resource.texture.arrayLayers;
            // Transients are created UNDEFINED; their previous contents are discarded every frame.
            if (!resource.imported) {
                resourceState.layout = gfx::ImageState::Undefined;
            }
        }
        state.emplace(resource.id, std::move(resourceState));
    }

    std::vector<PassDecl> declarations;
    declarations.reserve(graph.passes().size());
    for (const CompiledPass& pass : graph.passes()) {
        PassDecl declaration;
        declaration.name = pass.name;
        for (const TextureUse& use : pass.textures) {
            declaration.images.push_back({.res = use.handle.id,
                                          .range = use.range,
                                          .stage = use.stage,
                                          .access = use.access,
                                          .layout = use.layout});
        }
        for (const BufferUse& use : pass.buffers) {
            declaration.buffers.push_back({.res = use.handle.id, .stage = use.stage, .access = use.access});
        }
        for (const AccelerationStructureUse& use : pass.accelerationStructures) {
            declaration.buffers.push_back({.res = use.handle.id, .stage = use.stage, .access = use.access});
        }
        declarations.push_back(std::move(declaration));
    }
    return solveBarriers(declarations, state);
}

RenderGraph::RenderGraph() : impl_(std::make_unique<Impl>()) {}
RenderGraph::~RenderGraph() = default;
RenderGraph::RenderGraph(RenderGraph&&) noexcept = default;
auto RenderGraph::operator=(RenderGraph&&) noexcept -> RenderGraph& = default;

void RenderGraph::reset() {
    for (ResourceRecord& resource : impl_->resources) {
        resource.alive = false;
    }
    impl_->passes.clear();
}

void RenderGraph::setReferenceExtent(gfx::Extent2D extent) {
    impl_->referenceExtent = extent;
}

auto RenderGraph::referenceExtent() const -> gfx::Extent2D {
    return impl_->referenceExtent;
}

auto RenderGraph::createTexture(const TextureDesc& desc, std::string name) -> TextureHandle {
    ResourceRecord& resource = allocateResource(impl_->resources, ResourceKind::Texture);
    resource.name = std::move(name);
    resource.texture = desc;
    resource.texture.mipLevels = desc.mipLevels == 0 ? 1 : desc.mipLevels;
    resource.texture.arrayLayers = desc.arrayLayers == 0 ? 1 : desc.arrayLayers;
    return {.id = resource.id, .version = resource.version};
}

auto RenderGraph::createTransient(const TransientDesc& desc) -> TextureHandle {
    const bool depth = desc.format == gfx::Format::D32Sfloat || desc.format == gfx::Format::D32SfloatS8Uint ||
                       desc.format == gfx::Format::D24UnormS8Uint || desc.format == gfx::Format::D16Unorm;
    constexpr gfx::ImageUsage kDefaultUsage = gfx::ImageUsage::Sampled | gfx::ImageUsage::Storage |
                                                gfx::ImageUsage::ColorAttachment | gfx::ImageUsage::TransferSrc |
                                                gfx::ImageUsage::TransferDst;
    TextureDesc texture;
    texture.size = desc.size;
    texture.format = desc.format;
    texture.mipLevels = desc.mipLevels == 0 ? 1 : desc.mipLevels;
    texture.arrayLayers = desc.arrayLayers == 0 ? 1 : desc.arrayLayers;
    texture.samples = desc.samples;
    texture.usage = desc.usage != gfx::ImageUsage::None ? desc.usage
                                    : (depth ? (kDefaultUsage | gfx::ImageUsage::DepthAttachment)
                                             : kDefaultUsage);
    texture.aspect = desc.aspect != gfx::Aspect::None ? desc.aspect
                                      : (depth ? gfx::Aspect::Depth : gfx::Aspect::Color);
    return createTexture(texture, desc.name);
}

auto RenderGraph::createBuffer(const BufferDesc& desc, std::string name) -> BufferHandle {
    ResourceRecord& resource = allocateResource(impl_->resources, ResourceKind::Buffer);
    resource.name = std::move(name);
    resource.buffer = desc;
    return {.id = resource.id, .version = resource.version};
}

auto RenderGraph::createAccelerationStructure(const AccelerationStructureDesc& desc, std::string name)
    -> AccelerationStructureHandle {
    ResourceRecord& resource = allocateResource(impl_->resources, ResourceKind::AccelerationStructure);
    resource.name = std::move(name);
    resource.accelerationStructure = desc;
    return {.id = resource.id, .version = resource.version};
}

auto RenderGraph::importTexture(const gfx::Image& image, const TextureDesc& desc, ResourceState init,
                                  std::string name)
    -> TextureHandle {
    return importTexture(image, gfx::ImageView{}, desc, std::move(init), std::move(name));
}

auto RenderGraph::importTexture(const gfx::Image& image, const gfx::ImageView& view, const TextureDesc& desc,
                                  ResourceState init,
                                std::string name) -> TextureHandle {
    return importTexture(image, desc, TextureImport{.view = view}, std::move(init), std::move(name));
}

auto RenderGraph::importTexture(const gfx::Image& image, const TextureDesc& desc, const TextureImport& import,
                                  ResourceState init,
                                std::string name) -> TextureHandle {
    ResourceRecord& resource = allocateResource(impl_->resources, ResourceKind::Texture);
    resource.name = std::move(name);
    resource.imported = true;
    resource.image = image;
    resource.view = import.view;
    resource.sampledSlot = import.sampledSlot;
    resource.storageSlot = import.storageSlot;
    resource.texture = desc;
    resource.texture.mipLevels = desc.mipLevels == 0 ? 1 : desc.mipLevels;
    resource.texture.arrayLayers = desc.arrayLayers == 0 ? 1 : desc.arrayLayers;
    resource.initialState = std::move(init);
    return {.id = resource.id, .version = resource.version};
}

auto RenderGraph::importBuffer(const gfx::Buffer& buffer, const BufferDesc& desc, ResourceState init,
                                 std::string name)
    -> BufferHandle {
    ResourceRecord& resource = allocateResource(impl_->resources, ResourceKind::Buffer);
    resource.name = std::move(name);
    resource.imported = true;
    resource.vkBuffer = buffer;
    resource.buffer = desc;
    resource.initialState = std::move(init);
    return {.id = resource.id, .version = resource.version};
}

auto RenderGraph::importAccelerationStructure(const gfx::AccelerationStructure& accelerationStructure,
                                              const AccelerationStructureDesc& desc, std::string name)
    -> AccelerationStructureHandle {
    ResourceRecord& resource = allocateResource(impl_->resources, ResourceKind::AccelerationStructure);
    resource.name = std::move(name);
    resource.imported = true;
    resource.vkAccelerationStructure = accelerationStructure;
    resource.vkBuffer = desc.storageBuffer != nullptr ? *desc.storageBuffer : gfx::Buffer{};
    resource.accelerationStructure = desc;
    return {.id = resource.id, .version = resource.version};
}

auto RenderGraph::addPass(std::string name, PassUsageVisitor usages, RecordFn record, PassOptions options) -> PassId {
    const auto id = static_cast<PassId>(impl_->passes.size());
    impl_->passes.push_back({.name = std::move(name),
                             .usages = std::move(usages),
                             .record = std::move(record),
                             .options = std::move(options),
                             .index = id});
    return id;
}

auto RenderGraph::addPass(std::string name, PassKind kind, PassUsageVisitor usages, RecordFn record,
                          PassOptions options) -> PassId {
    resolveUsages(kind, usages);
    options.kind = kind;
    return addPass(std::move(name), std::move(usages), std::move(record), std::move(options));
}

auto RenderGraph::addPass(std::string name, RecordFn record, PassOptions options) -> PassId {
    return addPass(std::move(name), PassUsageVisitor{}, std::move(record), std::move(options));
}

auto RenderGraph::compile() const -> std::expected<CompiledGraph, std::string> {
    const auto& resources = impl_->resources;
    const auto& passes = impl_->passes;
    const gfx::Extent2D reference = impl_->referenceExtent;

    const auto fail = [](std::string message) -> std::expected<CompiledGraph, std::string> {
        return std::unexpected(std::move(message));
    };

    std::unordered_map<std::string, uint32_t> passNames;
    for (const PassRecord& pass : passes) {
        if (!passNames.emplace(pass.name, pass.index).second) {
            return fail("duplicate pass name '" + pass.name + "'");
        }
    }

    for (const PassRecord& pass : passes) {
        for (const std::string& after : pass.options.after) {
            const auto it = passNames.find(after);
            if (it == passNames.end()) {
                return fail("pass '" + pass.name + "' has unknown after dependency '" + after + "'");
            }
            if (it->second >= pass.index) {
                return fail("pass '" + pass.name + "' after dependency '" + after + "' must be declared earlier");
            }
        }
        for (const std::string& before : pass.options.before) {
            const auto it = passNames.find(before);
            if (it == passNames.end()) {
                return fail("pass '" + pass.name + "' has unknown before dependency '" + before + "'");
            }
            if (it->second <= pass.index) {
                return fail("pass '" + pass.name + "' before dependency '" + before + "' must be declared later");
            }
        }
    }

    for (const PassRecord& pass : passes) {
        std::vector<const TextureUse*> seenTextures;
        std::unordered_set<uint32_t> seenBuffers;
        std::unordered_set<uint32_t> seenAccelerationStructures;

        for (const TextureUse& use : pass.usages.textures) {
            std::string error;
            const ResourceRecord* resource =
                lookupResource(resources, use.handle.id, use.handle.version, ResourceKind::Texture, pass.name, error);
            if (resource == nullptr) {
                return fail(std::move(error));
            }
            if (use.range.baseMipLevel >= resource->texture.mipLevels ||
                use.range.baseArrayLayer >= resource->texture.arrayLayers) {
                return fail("pass '" + pass.name + "' uses texture '" + resource->name + "' outside its extent");
            }
            if (use.range.mipLevelCount != gfx::kRemaining && use.range.mipLevelCount == 0) {
                return fail("pass '" + pass.name + "' uses texture '" + resource->name + "' with an empty mip range");
            }
            if (use.range.layerCount != gfx::kRemaining && use.range.layerCount == 0) {
                return fail("pass '" + pass.name + "' uses texture '" + resource->name + "' with an empty layer range");
            }
            if (use.range.mipLevelCount != gfx::kRemaining &&
                static_cast<uint64_t>(use.range.baseMipLevel) + use.range.mipLevelCount > resource->texture.mipLevels) {
                return fail("pass '" + pass.name + "' uses texture '" + resource->name + "' outside its mip levels");
            }
            if (use.range.layerCount != gfx::kRemaining &&
                static_cast<uint64_t>(use.range.baseArrayLayer) + use.range.layerCount >
                    resource->texture.arrayLayers) {
                return fail("pass '" + pass.name + "' uses texture '" + resource->name + "' outside its array layers");
            }
            for (const TextureUse* previous : seenTextures) {
                if (previous->handle.id == use.handle.id && rangesOverlap(previous->range, use.range)) {
                    return fail("pass '" + pass.name + "' uses texture '" + resource->name + "' more than once");
                }
            }
            seenTextures.push_back(&use);
        }

        for (const BufferUse& use : pass.usages.buffers) {
            std::string error;
            const ResourceRecord* resource =
                lookupResource(resources, use.handle.id, use.handle.version, ResourceKind::Buffer, pass.name, error);
            if (resource == nullptr) {
                return fail(std::move(error));
            }
            if (!seenBuffers.insert(use.handle.id).second) {
                return fail("pass '" + pass.name + "' uses buffer '" + resource->name + "' more than once");
            }
        }

        for (const AccelerationStructureUse& use : pass.usages.accelerationStructures) {
            std::string error;
            const ResourceRecord* resource = lookupResource(resources, use.handle.id, use.handle.version,
                                                            ResourceKind::AccelerationStructure, pass.name, error);
            if (resource == nullptr) {
                return fail(std::move(error));
            }
            if (!seenAccelerationStructures.insert(use.handle.id).second) {
                return fail("pass '" + pass.name + "' uses acceleration structure '" + resource->name +
                            "' more than once");
            }
        }
    }

    std::unordered_set<uint32_t> written;
    std::unordered_map<uint32_t, std::vector<gfx::SubresourceRange>> writtenTextures;
    for (const PassRecord& pass : passes) {
        for (const TextureUse& use : pass.usages.textures) {
            const ResourceRecord& resource = resources[use.handle.id];
            if (resource.imported) {
                continue;
            }
            if (use.mode != UsageMode::Write &&
                !textureRangeCovered(use.range, writtenTextures[use.handle.id], resource.texture.mipLevels,
                                     resource.texture.arrayLayers)) {
                return fail("pass '" + pass.name + "' reads transient texture '" + resource.name +
                            "' before any write of the used mip/layer range");
            }
            if (use.mode != UsageMode::Read) {
                writtenTextures[use.handle.id].push_back(use.range);
            }
        }
        for (const BufferUse& use : pass.usages.buffers) {
            const ResourceRecord& resource = resources[use.handle.id];
            if (resource.imported) {
                continue;
            }
            if (use.mode != UsageMode::Write && !written.contains(use.handle.id)) {
                return fail("pass '" + pass.name + "' reads transient buffer '" + resource.name + "' before any write");
            }
            if (use.mode != UsageMode::Read) {
                written.insert(use.handle.id);
            }
        }
        for (const AccelerationStructureUse& use : pass.usages.accelerationStructures) {
            const ResourceRecord& resource = resources[use.handle.id];
            if (resource.imported) {
                continue;
            }
            if (use.mode != UsageMode::Write && !written.contains(use.handle.id)) {
                return fail("pass '" + pass.name + "' reads transient acceleration structure '" + resource.name +
                            "' before any write");
            }
            if (use.mode != UsageMode::Read) {
                written.insert(use.handle.id);
            }
        }
    }

    std::vector<std::unordered_set<uint32_t>> incoming(passes.size());
    std::vector<std::unordered_set<uint32_t>> readProducers(passes.size());
    std::unordered_map<uint32_t, uint32_t> lastWriter;
    std::unordered_map<uint32_t, std::vector<uint32_t>> textureWriters;
    std::unordered_map<uint32_t, std::unordered_set<uint32_t>> readersSinceWrite;

    const auto addEdges = [&](uint32_t id, uint32_t pass, bool texture) {
        if (texture) {
            for (uint32_t writer : textureWriters[id]) {
                if (writer != pass) {
                    incoming[pass].insert(writer);
                    readProducers[pass].insert(writer);
                }
            }
        } else {
            const auto writer = lastWriter.find(id);
            if (writer != lastWriter.end() && writer->second != pass) {
                incoming[pass].insert(writer->second);
                readProducers[pass].insert(writer->second);
            }
        }
        readersSinceWrite[id].insert(pass);
    };
    const auto onRead = [&](uint32_t id, uint32_t pass, bool texture) {
        addEdges(id, pass, texture);
    };
    const auto onWrite = [&](uint32_t id, uint32_t pass, bool texture) {
        if (!texture) {
            const auto writer = lastWriter.find(id);
            if (writer != lastWriter.end() && writer->second != pass) {
                incoming[pass].insert(writer->second);
            }
        }
        const auto readers = readersSinceWrite.find(id);
        if (readers != readersSinceWrite.end()) {
            for (uint32_t reader : readers->second) {
                if (reader != pass) {
                    incoming[pass].insert(reader);
                }
            }
            readers->second.clear();
        }
        if (texture) {
            textureWriters[id].push_back(pass);
        } else {
            lastWriter[id] = pass;
        }
    };

    for (const PassRecord& pass : passes) {
        for (const TextureUse& use : pass.usages.textures) {
            if (use.mode != UsageMode::Write) {
                onRead(use.handle.id, pass.index, true);
            }
            if (use.mode != UsageMode::Read) {
                onWrite(use.handle.id, pass.index, true);
            }
        }
        for (const BufferUse& use : pass.usages.buffers) {
            if (use.mode != UsageMode::Write) {
                onRead(use.handle.id, pass.index, false);
            }
            if (use.mode != UsageMode::Read) {
                onWrite(use.handle.id, pass.index, false);
            }
        }
        for (const AccelerationStructureUse& use : pass.usages.accelerationStructures) {
            if (use.mode != UsageMode::Write) {
                onRead(use.handle.id, pass.index, false);
            }
            if (use.mode != UsageMode::Read) {
                onWrite(use.handle.id, pass.index, false);
            }
        }
    }

    for (const PassRecord& pass : passes) {
        for (const std::string& after : pass.options.after) {
            incoming[pass.index].insert(passNames.at(after));
        }
        for (const std::string& before : pass.options.before) {
            incoming[passNames.at(before)].insert(pass.index);
        }
    }

    std::vector<bool> live(passes.size(), false);
    std::vector<uint32_t> work;
    for (const PassRecord& pass : passes) {
        if (pass.options.sideEffect || pass.options.neverCull) {
            live[pass.index] = true;
            work.push_back(pass.index);
        }
    }
    while (!work.empty()) {
        const uint32_t pass = work.back();
        work.pop_back();
        for (uint32_t producer : readProducers[pass]) {
            if (!live[producer]) {
                live[producer] = true;
                work.push_back(producer);
            }
        }
    }

    std::unordered_map<uint32_t, Lifetime> lifetimes;
    const auto touch = [&](uint32_t id, uint32_t pass) {
        Lifetime& lifetime = lifetimes[id];
        lifetime.used = true;
        lifetime.firstPass = std::min(lifetime.firstPass, pass);
        lifetime.lastPass = std::max(lifetime.lastPass, pass);
    };
    for (const PassRecord& pass : passes) {
        if (!live[pass.index]) {
            continue;
        }
        for (const TextureUse& use : pass.usages.textures) {
            touch(use.handle.id, pass.index);
        }
        for (const BufferUse& use : pass.usages.buffers) {
            touch(use.handle.id, pass.index);
        }
        for (const AccelerationStructureUse& use : pass.usages.accelerationStructures) {
            touch(use.handle.id, pass.index);
        }
    }

    AliasPlan alias;
    std::map<AliasKey, std::vector<AliasItem>> groups;
    uint64_t dedicatedBytes = 0;
    uint32_t aliasableCount = 0;
    uint64_t transientBytesSummed = 0;
    // Delta events over pass indices: +size at the first pass, -size after the last one.
    std::vector<int64_t> liveBytesDelta(passes.size() + 1, 0);
    const auto addTransientBytes = [&](uint64_t bytes, const Lifetime& lifetime) {
        transientBytesSummed += bytes;
        liveBytesDelta[lifetime.firstPass] += static_cast<int64_t>(bytes);
        liveBytesDelta[lifetime.lastPass + 1] -= static_cast<int64_t>(bytes);
    };
    for (const ResourceRecord& resource : resources) {
        if (!resource.alive || resource.imported) {
            continue;
        }
        const auto lifetimeIt = lifetimes.find(resource.id);
        if (lifetimeIt == lifetimes.end() || !lifetimeIt->second.used) {
            continue;
        }
        const uint64_t size = resourceSize(resource, reference);
        const uint64_t alignment = resourceAlignment(resource);
        if (resource.kind == ResourceKind::AccelerationStructure || resourceDedicated(resource)) {
            dedicatedBytes = alignUp(dedicatedBytes, alignment);
            AliasAssignment assignment{.resourceId = resource.id,
                                       .version = resource.version,
                                       .kind = resource.kind,
                                       .group = UINT32_MAX,
                                       .offset = dedicatedBytes,
                                       .size = size,
                                       .alignment = alignment,
                                       .dedicated = true,
                                       .aliased = false};
            dedicatedBytes += size;
            alias.assignments.push_back(assignment);
            ++alias.dedicatedCount;
            addTransientBytes(size, lifetimeIt->second);
            continue;
        }
        AliasKey key{.kind = static_cast<uint32_t>(resource.kind),
                     .format = static_cast<uint32_t>(resource.texture.format),
                     .samples = static_cast<uint32_t>(resource.texture.samples),
                     .imageUsage = static_cast<uint32_t>(resource.texture.usage),
                     .bufferUsage = static_cast<uint32_t>(resource.buffer.usage)};
        groups[key].push_back(
            {.resource = &resource, .lifetime = &lifetimeIt->second, .size = size, .alignment = alignment});
        ++aliasableCount;
        addTransientBytes(size, lifetimeIt->second);
    }

    uint64_t aliasBytes = 0;
    uint32_t nextGroup = 0;
    for (auto& [key, items] : groups) {
        (void)key;
        std::ranges::sort(items, [](const AliasItem& a, const AliasItem& b) {
            if (a.lifetime->firstPass != b.lifetime->firstPass) {
                return a.lifetime->firstPass < b.lifetime->firstPass;
            }
            return a.resource->id < b.resource->id;
        });
        struct Placement {
            uint64_t offset = 0;
            uint64_t size = 0;
            uint32_t lastPass = 0;
        };
        std::vector<Placement> placements;
        uint64_t nextOffset = 0;
        const uint32_t group = nextGroup++;
        for (const AliasItem& item : items) {
            std::optional<size_t> reuse;
            for (size_t i = 0; i < placements.size(); ++i) {
                const Placement& placement = placements[i];
                if (placement.lastPass < item.lifetime->firstPass && placement.size >= item.size &&
                    placement.offset % item.alignment == 0) {
                    reuse = i;
                    break;
                }
            }
            AliasAssignment assignment{.resourceId = item.resource->id,
                                       .version = item.resource->version,
                                       .kind = item.resource->kind,
                                       .group = group,
                                       .offset = 0,
                                       .size = item.size,
                                       .alignment = item.alignment,
                                       .dedicated = false,
                                       .aliased = false};
            if (reuse.has_value()) {
                Placement& placement = placements[*reuse];
                assignment.offset = placement.offset;
                assignment.aliased = true;
                placement.size = item.size;
                placement.lastPass = item.lifetime->lastPass;
                ++alias.aliasCount;
                alias.aliasBytesSaved += item.size;
            } else {
                assignment.offset = alignUp(nextOffset, item.alignment);
                nextOffset = assignment.offset + item.size;
                placements.push_back(
                    {.offset = assignment.offset, .size = item.size, .lastPass = item.lifetime->lastPass});
            }
            alias.assignments.push_back(assignment);
        }
        aliasBytes += nextOffset;
        ++alias.blockCount;
    }
    alias.totalSize = aliasBytes + dedicatedBytes;

    int64_t runningBytes = 0;
    uint64_t transientBytesPeak = 0;
    for (const int64_t delta : liveBytesDelta) {
        runningBytes += delta;
        transientBytesPeak = std::max(transientBytesPeak, static_cast<uint64_t>(std::max<int64_t>(runningBytes, 0)));
    }

    std::vector<std::string> culledPasses;
    for (const PassRecord& pass : passes) {
        if (!live[pass.index]) {
            culledPasses.push_back(pass.name);
        }
    }

    std::vector<uint32_t> livePasses;
    for (const PassRecord& pass : passes) {
        if (live[pass.index]) {
            livePasses.push_back(pass.index);
        }
    }

    std::vector<::PassDecl> declarations;
    declarations.reserve(livePasses.size());
    std::unordered_map<ResId, ResourceState> state;
    for (uint32_t passIndex : livePasses) {
        const PassRecord& pass = passes[passIndex];
        ::PassDecl declaration;
        declaration.name = pass.name;
        for (const TextureUse& use : pass.usages.textures) {
            declaration.images.push_back({.res = use.handle.id,
                                          .range = use.range,
                                          .stage = use.stage,
                                          .access = use.access,
                                          .layout = use.layout});
        }
        for (const BufferUse& use : pass.usages.buffers) {
            declaration.buffers.push_back({.res = use.handle.id, .stage = use.stage, .access = use.access});
        }
        for (const AccelerationStructureUse& use : pass.usages.accelerationStructures) {
            declaration.buffers.push_back({.res = use.handle.id, .stage = use.stage, .access = use.access});
        }
        declarations.push_back(std::move(declaration));
    }

    const auto initializeState = [&](uint32_t id) {
        if (state.contains(id)) {
            return;
        }
        const ResourceRecord& resource = resources[id];
        ResourceState resourceState = resource.imported ? resource.initialState : ResourceState{};
        if (resource.kind == ResourceKind::Texture) {
            resourceState.mipLevels = resource.texture.mipLevels;
            resourceState.arrayLayers = resource.texture.arrayLayers;
            if (!resource.imported) {
                resourceState.layout = gfx::ImageState::Undefined;
            }
        }
        state[id] = std::move(resourceState);
    };
    for (uint32_t passIndex : livePasses) {
        const PassRecord& pass = passes[passIndex];
        for (const TextureUse& use : pass.usages.textures) {
            initializeState(use.handle.id);
        }
        for (const BufferUse& use : pass.usages.buffers) {
            initializeState(use.handle.id);
        }
        for (const AccelerationStructureUse& use : pass.usages.accelerationStructures) {
            initializeState(use.handle.id);
        }
    }

    std::vector<PassBarriers> barriers = solveBarriers(declarations, state);
    assert(barriers.size() == declarations.size());

    CompiledGraph graph;
    graph.alias_ = std::move(alias);
    graph.finalStates_ = state;
    graph.referenceExtent_ = reference;

    GraphStats stats;
    stats.passesDeclared = static_cast<uint32_t>(passes.size());
    stats.passesExecuted = static_cast<uint32_t>(livePasses.size());
    stats.passesCulled = stats.passesDeclared - stats.passesExecuted;
    stats.aliasableResources = aliasableCount;
    stats.aliasedResources = graph.alias_.aliasCount;
    stats.dedicatedResources = graph.alias_.dedicatedCount;
    stats.transientBytesSummed = transientBytesSummed;
    stats.transientBytesPeak = transientBytesPeak;
    stats.transientBytesSaved = graph.alias_.aliasBytesSaved;

    graph.resources_.reserve(resources.size());
    for (const ResourceRecord& resource : resources) {
        if (!resource.alive) {
            continue;
        }
        CompiledResource compiled;
        compiled.id = resource.id;
        compiled.version = resource.version;
        compiled.kind = resource.kind;
        compiled.name = resource.name;
        compiled.imported = resource.imported;
        compiled.transient = !resource.imported;
        compiled.texture = resource.texture;
        compiled.buffer = resource.buffer;
        compiled.accelerationStructure = resource.accelerationStructure;
        compiled.image = resource.image;
        compiled.view = resource.view;
        compiled.bufferObject = resource.vkBuffer;
        compiled.accelerationStructureObject = resource.vkAccelerationStructure;
        compiled.sampledSlot = resource.sampledSlot;
        compiled.storageSlot = resource.storageSlot;
        compiled.initialState = resource.initialState;
        const auto lifetimeIt = lifetimes.find(resource.id);
        if (lifetimeIt != lifetimes.end()) {
            compiled.lifetime = lifetimeIt->second;
        }
        compiled.used = compiled.lifetime.used;
        if (const AliasAssignment* assignment = graph.alias_.find(resource.id, resource.version);
            assignment != nullptr) {
            compiled.hasAlias = true;
            compiled.alias = *assignment;
        }
        if (const auto finalIt = state.find(resource.id); finalIt != state.end()) {
            compiled.finalState = finalIt->second;
        }
        if (resource.imported) {
            ++stats.importedResources;
        } else {
            ++stats.transientResources;
        }
        switch (resource.kind) {
            case ResourceKind::Texture:
                ++stats.createdTextures;
                break;
            case ResourceKind::Buffer:
                ++stats.createdBuffers;
                break;
            case ResourceKind::AccelerationStructure:
                ++stats.createdAccelerationStructures;
                break;
        }
        graph.indexById_[resource.id] = graph.resources_.size();
        graph.resources_.push_back(std::move(compiled));
    }

    graph.passes_.reserve(livePasses.size());
    for (size_t i = 0; i < livePasses.size(); ++i) {
        const PassRecord& pass = passes[livePasses[i]];
        CompiledPass compiled;
        compiled.name = pass.name;
        compiled.sourceIndex = pass.index;
        compiled.record = pass.record;
        compiled.textures = pass.usages.textures;
        compiled.buffers = pass.usages.buffers;
        compiled.accelerationStructures = pass.usages.accelerationStructures;
        for (uint32_t dependency : incoming[pass.index]) {
            if (live[dependency]) {
                compiled.dependencies.push_back(dependency);
            }
        }
        std::ranges::sort(compiled.dependencies);
        compiled.barriers = std::move(barriers[i]);
        stats.barrierCount +=
            compiled.barriers.memory.size() + compiled.barriers.buffers.size() + compiled.barriers.images.size();
        graph.passes_.push_back(std::move(compiled));
    }

    graph.stats_ = stats;
    graph.culledPasses_ = std::move(culledPasses);
    return graph;
}

}  // namespace rg
