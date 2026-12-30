#include "scene/scene.hpp"

#include <chrono>
#include <cmath>
#include <cctype>
#include <cstring>
#include <fstream>

#include "render/cull.hpp"
#include "scene/bc_encode.hpp"
#include "scene/blas_input.hpp"
#include "scene/material_rules.hpp"
#include "scene/mesh_arena.hpp"
#include "scene/meshlets.hpp"
#include "scene/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <format>
#include <future>
#include <span>
#include <print>
#include <stb_image.h>

using vkw::chk;

namespace {

using Clock = std::chrono::steady_clock;

auto secondsSince(Clock::time_point t) -> double {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

// MeshInstancesHead is 16 bytes; the instances start right behind it (16-byte aligned).
constexpr size_t kInstanceHeadBytes = sizeof(MeshInstancesHead);

constexpr size_t kEncodeLutSize = 8192;

struct SrgbTables {
    std::array<float, 256> decode{};
    std::array<uint8_t, kEncodeLutSize> encode{};

    SrgbTables() {
        for (size_t i = 0; i < 256; ++i) {
            const float c = static_cast<float>(i) / 255.0F;
            decode[i] = c <= 0.04045F ? c / 12.92F : std::pow((c + 0.055F) / 1.055F, 2.4F);
        }
        for (size_t i = 0; i < kEncodeLutSize; ++i) {
            const float l = static_cast<float>(i) / static_cast<float>(kEncodeLutSize - 1);
            const float c = l <= 0.0031308F ? l * 12.92F : (1.055F * std::pow(l, 1.0F / 2.4F)) - 0.055F;
            encode[i] = static_cast<uint8_t>(std::clamp(std::lround(c * 255.0F), 0L, 255L));
        }
    }
};

auto srgbTables() -> const SrgbTables& {
    static const SrgbTables tables;  // thread-safe init (magic static)
    return tables;
}

constexpr float kBudgetBytes = 10.0F * 1024.0F * 1024.0F * 1024.0F;

}  // namespace

auto boxDownscale(const DecodedImage& src, bool srgb) -> DecodedImage {
    DecodedImage dst;
    dst.width = std::max(1U, src.width / 2);
    dst.height = std::max(1U, src.height / 2);
    dst.rgba.resize(static_cast<size_t>(dst.width) * dst.height * 4);
    const SrgbTables& t = srgbTables();
    for (uint32_t y = 0; y < dst.height; ++y) {
        const uint32_t y0 = std::min(2 * y, src.height - 1);
        const uint32_t y1 = std::min((2 * y) + 1, src.height - 1);
        for (uint32_t x = 0; x < dst.width; ++x) {
            const uint32_t x0 = std::min(2 * x, src.width - 1);
            const uint32_t x1 = std::min((2 * x) + 1, src.width - 1);
            const std::array<const uint8_t*, 4> p{
                &src.rgba[((static_cast<size_t>(y0) * src.width) + x0) * 4],
                &src.rgba[((static_cast<size_t>(y0) * src.width) + x1) * 4],
                &src.rgba[((static_cast<size_t>(y1) * src.width) + x0) * 4],
                &src.rgba[((static_cast<size_t>(y1) * src.width) + x1) * 4],
            };
            uint8_t* out = &dst.rgba[((static_cast<size_t>(y) * dst.width) + x) * 4];
            for (size_t c = 0; c < 4; ++c) {
                if (srgb && c < 3) {
                    const float lin =
                        0.25F * (t.decode[p[0][c]] + t.decode[p[1][c]] + t.decode[p[2][c]] + t.decode[p[3][c]]);
                    out[c] = t.encode[static_cast<size_t>(lin * static_cast<float>(kEncodeLutSize - 1) + 0.5F)];
                } else {
                    out[c] =
                        static_cast<uint8_t>((static_cast<uint32_t>(p[0][c]) + p[1][c] + p[2][c] + p[3][c] + 2U) / 4U);
                }
            }
        }
    }
    return dst;
}

void limitSize(DecodedImage& image, uint32_t maxSize, bool srgb) {
    maxSize = std::max(1U, maxSize);
    while (std::max(image.width, image.height) > maxSize && (image.width > 1 || image.height > 1)) {
        image = boxDownscale(image, srgb);
    }
}

auto readU32Le(const std::byte* p) -> uint32_t {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

auto isDdsTexture(const CpuTexture& texture) -> bool {
    if (!texture.path.empty()) {
        std::string ext = texture.path.extension().string();
        for (char& ch : ext) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        return ext == ".dds";
    }
    if (texture.embedded.size() >= 4) {
        return std::memcmp(texture.embedded.data(), "DDS ", 4) == 0;
    }
    return false;
}

auto ddsFormatOf(const std::byte* hdr, size_t size, bool srgb, size_t& dataOffset) -> gfx::Format {
    const uint32_t fourcc = readU32Le(hdr + 84);
    auto makeFourCc = [](const char a, const char b, const char c, const char d) -> uint32_t {
        return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
               (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8U) |
               (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16U) |
               (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24U);
    };
    dataOffset = 128;
    if (fourcc == makeFourCc('D', 'X', 'T', '1')) {
        return srgb ? gfx::Format::Bc1RgbaSrgbBlock : gfx::Format::Bc1RgbaUnormBlock;
    }
    if (fourcc == makeFourCc('D', 'X', 'T', '5')) {
        return srgb ? gfx::Format::Bc3SrgbBlock : gfx::Format::Bc3UnormBlock;
    }
    if (fourcc == makeFourCc('A', 'T', 'I', '2') ||
        fourcc == makeFourCc('B', 'C', '5', 'U')) {
        return gfx::Format::Bc5UnormBlock;
    }
    if (fourcc == makeFourCc('B', 'C', '5', 'S')) {
        return gfx::Format::Bc5SnormBlock;
    }
    if (fourcc == makeFourCc('D', 'X', '1', '0') && size >= 148) {
        dataOffset = 148;
        const uint32_t dxgi = readU32Le(hdr + 128);
        switch (dxgi) {
            case 70:
            case 71:
                return srgb ? gfx::Format::Bc1RgbaSrgbBlock : gfx::Format::Bc1RgbaUnormBlock;
            case 72:
                return gfx::Format::Bc1RgbaSrgbBlock;
            case 76:
            case 77:
                return srgb ? gfx::Format::Bc3SrgbBlock : gfx::Format::Bc3UnormBlock;
            case 78:
                return gfx::Format::Bc3SrgbBlock;
            case 82:
            case 83:
                return gfx::Format::Bc5UnormBlock;
            case 84:
                return gfx::Format::Bc5SnormBlock;
            case 97:
            case 98:
                return srgb ? gfx::Format::Bc7SrgbBlock : gfx::Format::Bc7UnormBlock;
            case 99:
                return gfx::Format::Bc7SrgbBlock;
            default:
                return gfx::Format::Undefined;
        }
    }
    return gfx::Format::Undefined;
}

auto loadDdsTexture(const CpuTexture& texture, uint32_t maxSize) -> std::optional<BcImage> {
    if (!texture.valid || !isDdsTexture(texture)) {
        return std::nullopt;
    }
    std::vector<std::byte> fileBytes;
    const std::byte* bytes = nullptr;
    size_t size = 0;
    if (!texture.path.empty()) {
        std::ifstream in(texture.path, std::ios::binary | std::ios::ate);
        if (!in) {
            return std::nullopt;
        }
        const std::streamsize fileSize = in.tellg();
        if (fileSize < 128) {
            return std::nullopt;
        }
        fileBytes.resize(static_cast<size_t>(fileSize));
        in.seekg(0, std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(fileBytes.data()), fileSize)) {
            return std::nullopt;
        }
        bytes = fileBytes.data();
        size = fileBytes.size();
    } else {
        bytes = texture.embedded.data();
        size = texture.embedded.size();
    }
    if (size < 128 || std::memcmp(bytes, "DDS ", 4) != 0) {
        return std::nullopt;
    }
    const uint32_t headerSize = readU32Le(bytes + 4);
    if (headerSize != 124) {
        return std::nullopt;
    }
    uint32_t height = readU32Le(bytes + 12);
    uint32_t width = readU32Le(bytes + 16);
    uint32_t mips = std::max(1U, readU32Le(bytes + 28));
    if (width == 0 || height == 0) {
        return std::nullopt;
    }
    size_t offset = 128;
    const gfx::Format format = ddsFormatOf(bytes, size, texture.srgb, offset);
    if (format == gfx::Format::Undefined || offset >= size) {
        return std::nullopt;
    }
    const uint64_t totalChain = gfx::blockChainBytes(format, width, height, mips);
    if (offset + totalChain > size) {
        return std::nullopt;
    }
    maxSize = std::max(1U, maxSize);
    while (std::max(width, height) > maxSize && mips > 1) {
        const uint64_t skip = gfx::blockMipBytes(format, width, height, 0);
        offset += static_cast<size_t>(skip);
        width = std::max(1U, width / 2U);
        height = std::max(1U, height / 2U);
        --mips;
    }
    const uint64_t usedBytes = gfx::blockChainBytes(format, width, height, mips);
    if (offset + usedBytes > size) {
        return std::nullopt;
    }
    BcImage out;
    out.format = format;
    out.width = width;
    out.height = height;
    out.mips = mips;
    out.data.assign(bytes + offset, bytes + offset + usedBytes);
    return out;
}

auto decodeTexture(const CpuTexture& texture, uint32_t maxSize) -> std::optional<DecodedImage> {
    if (!texture.valid || (texture.path.empty() && texture.embedded.empty())) {
        return std::nullopt;
    }
    int w = 0;
    int h = 0;
    int channels = 0;
    stbi_uc* pixels = nullptr;
    if (!texture.path.empty()) {
        pixels = stbi_load(texture.path.string().c_str(), &w, &h, &channels, 4);
    } else {
        pixels = stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(texture.embedded.data()),
                                       static_cast<int>(texture.embedded.size()), &w, &h, &channels, 4);
    }
    if (pixels == nullptr || w <= 0 || h <= 0) {
        std::println(stderr, "texture: cannot decode '{}': {}", texture.path.string(), stbi_failure_reason());
        return std::nullopt;
    }
    DecodedImage image;
    image.width = static_cast<uint32_t>(w);
    image.height = static_cast<uint32_t>(h);
    image.rgba.assign(pixels, pixels + (static_cast<size_t>(w) * static_cast<size_t>(h) * 4));
    stbi_image_free(pixels);
    limitSize(image, maxSize, texture.srgb);
    return image;
}

auto loadTexture2D(const Context& ctx, Bindless& bindless, UploadContext& upload,
                   const std::filesystem::path& path, bool srgb) -> std::expected<LoadedTexture2D, std::string> {
    int w = 0;
    int h = 0;
    int channels = 0;
    stbi_uc* pixels = stbi_load(path.string().c_str(), &w, &h, &channels, 4);
    if (pixels == nullptr || w <= 0 || h <= 0) {
        return std::unexpected(std::format("cannot decode texture '{}': {}", path.string(), stbi_failure_reason()));
    }
    const gfx::Extent3D extent{.width = static_cast<uint32_t>(w),
                               .height = static_cast<uint32_t>(h),
                               .depth = 1};
    Image image = createImage(ctx, ImageDesc{.format = srgb ? Format::R8G8B8A8Srgb : Format::R8G8B8A8Unorm,
                                             .extent = extent,
                                             .mips = mipCount(extent),
                                             .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst});
    upload.uploadImage2D(image, std::as_bytes(std::span{pixels, static_cast<size_t>(w) * static_cast<size_t>(h) * 4U}));
    upload.flush();
    stbi_image_free(pixels);
    const auto slot = bindless.addSampled(image.view);
    if (!slot) {
        return std::unexpected(std::format("texture '{}': no bindless sampled slot", path.string()));
    }
    return LoadedTexture2D{.image = std::move(image), .slot = *slot};
}

auto mipChainBytes(uint32_t width, uint32_t height) -> uint64_t {
    uint64_t total = 0;
    while (true) {
        total += static_cast<uint64_t>(width) * height * 4;
        if (width == 1 && height == 1) {
            break;
        }
        width = std::max(1U, width / 2);
        height = std::max(1U, height / 2);
    }
    return total;
}

Scene::Scene(const Context& ctx, Bindless& bindless, UploadContext& upload, MeshArena& arena)
    : ctx_(&ctx), bindless_(&bindless), upload_(&upload), arena_(&arena) {}

Scene::~Scene() {
    clear(true);
}

void Scene::clear(bool shutdown) {
    if (textureSlots_.empty() && textures_.empty() && lodRanges_.empty() && meshManifest.addr == 0) {
        return;
    }
    // Nothing may still read what is about to be destroyed. The destructor must not abort.
    const bool idle = gfx::tryWaitIdle(*ctx_);
    if (!idle) {
        if (!shutdown) {
            std::abort();
        }
        std::println(stderr, "scene: device idle wait failed while destroying the scene");
    }
    for (const uint32_t slot : textureSlots_) {
        bindless_->remove(slot);
    }
    bindless_->flushRetired();
    textureSlots_.clear();
    textures_.clear();
    for (const scene::runtime::ArenaCore::Range& range : lodRanges_) {
        arena_->free(range);
    }
    lodRanges_.clear();
    lodCounts_.clear();
    cpuMeshes_.clear();
    cpuMaterials_.clear();
    cpuMaterialNames_.clear();
    cpuEntityGroups_.clear();
    cpuEntityNodes_.clear();
    cpuEntitySkins_.clear();
    cpuEntityAssetGroups_.clear();
    cpuEntityWorld_.clear();
    cpuEntityRadius_.clear();
    instanceRing_ = {};
    meshManifest = {};
    materialManifest = {};
    entityTransforms = {};
    entityMeshGroups = {};
    meshGroupLodCounts = {};
    registerHeapBuffer(bindless_, BufferHeapKind::GPUMesh, meshManifest, meshesSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::GPUMaterial, materialManifest, materialsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Transform3x4, entityTransforms, entityTransformsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, entityMeshGroups, entityMeshGroupsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, meshGroupLodCounts, meshGroupLodCountsSlot_);
    counts_ = {};
}

auto Scene::gpuScenePointers() const -> GPUScenePointers {
    return {.meshes = {.slot = meshesSlot_, .elem = 0},
            .materials = {.slot = materialsSlot_, .elem = 0},
            .entity_transforms = {.slot = entityTransformsSlot_, .elem = 0},
            .entity_mesh_groups = {.slot = entityMeshGroupsSlot_, .elem = 0},
            .mesh_group_lod_counts = {.slot = meshGroupLodCountsSlot_, .elem = 0}};
}

void Scene::createSamplers() {
    if (samplers_[0]) {
        return;
    }
    constexpr std::array<gfx::AddressMode, 3> modes{
        gfx::AddressMode::Repeat, gfx::AddressMode::ClampToEdge, gfx::AddressMode::MirroredRepeat};
    const float maxAniso = std::min(16.0F, gfx::maxSamplerAnisotropy(*ctx_));
    for (size_t i = 0; i < modes.size(); ++i) {
        const SamplerDesc ci{
            .magFilter = gfx::Filter::Linear,
            .minFilter = gfx::Filter::Linear,
            .mipmapMode = gfx::MipmapMode::Linear,
            .addressU = modes[i],
            .addressV = modes[i],
            .addressW = modes[i],
            .anisotropy = true,
            .maxAnisotropy = maxAniso,
            .maxLod = 1000.0F,
        };
        samplers_[i] = createSampler(*ctx_, ci);
        samplerSlots_[i] = bindless_->addSampler(samplers_[i]);
    }
}

void Scene::load(const CpuScene& scene, const std::vector<std::vector<BuiltLod>>& lods, uint32_t maxTextureSize,
                 const glm::mat4& worldTransform, const TransparencyMode mode, bool compressTextures,
                 const std::filesystem::path& textureCacheDir, bool allowTextureEncode) {
    clear(false);
    const auto start = Clock::now();
    const SceneLimits limits;
    createSamplers();

    // Capacity limits: never index past the manifests the shaders know about.
    const CountLimit groupLimit = limitCount(scene.meshGroups.size(), limits.maxGroups);
    if (groupLimit.dropped != 0) {
        std::println(stderr, "scene: {} mesh groups exceed MAX_MESHES ({} slots / {} LODs); dropping the last {}",
                     scene.meshGroups.size(), MAX_MESHES, MAX_LODS, groupLimit.dropped);
    }
    const CountLimit materialLimit = limitCount(scene.materials.size(), limits.maxMaterials);
    if (materialLimit.dropped != 0) {
        std::println(stderr,
                     "scene: {} materials exceed MAX_MATERIALS ({}); materials beyond it use the default material",
                     scene.materials.size(), MAX_MATERIALS);
    }
    const uint32_t materialCount = materialLimit.kept;

    std::vector<uint32_t> slotOf;  // CpuScene texture index -> bindless slot (0 = white)
    const auto texStart = Clock::now();
    loadTextures(scene, maxTextureSize, compressTextures, textureCacheDir, allowTextureEncode, slotOf);
    counts_.textureSeconds = secondsSince(texStart);

    // Materials.
    std::vector<GPUMaterial> gpuMaterials(std::max(1U, materialCount));
    auto slot = [&](uint32_t texIndex) -> uint32_t { return texIndex < slotOf.size() ? slotOf[texIndex] : 0U; };
    std::vector<uint8_t> invisibleMaterial(std::max(1U, materialCount),
                                           0);  // BLEND materials that can never pass their cutoff
    uint32_t blendRemapped = 0;
    for (uint32_t i = 0; i < materialCount; ++i) {
        const CpuMaterial& m = scene.materials[i];
        const BlendDecision blend = decideBlendMaterial(m.flags, m.baseColor.a, m.alphaCutoff);
        const MaterialClassification materialClass =
            routeMaterial({.blendMode = m.blendMode, .materialClass = m.materialClass}, mode);
        blendRemapped += blend.blend ? 1U : 0U;
        invisibleMaterial[i] = blend.invisible ? 1 : 0;
        gpuMaterials[i] = {.diffuse_tex = slot(m.diffuseTex),
                           .opacity_tex = slot(m.opacityTex),
                           .normal_tex = slot(m.normalTex),
                           .roughness_metalness_tex = slot(m.roughnessMetalnessTex),
                           .base_color = m.baseColor,
                           .emissive = m.emissive,
                           .roughness = m.roughness,
                           .metalness = m.metalness,
                           .flags = blend.flags,
                           .alpha_cutoff = m.alphaCutoff,
                           .emissive_tex = slot(m.emissiveTex),
                           .sampler_index = samplerSlots_[static_cast<size_t>(m.samplerKind)],
                           .normal_scale = m.normalScale,
                           .transmission = m.transmission,
                           .ior = m.ior,
                           .specular_factor = m.specularFactor,
                           .specular_color = float3{m.specularColor},
                           .clearcoat = m.clearcoat,
                           .clearcoat_roughness = m.clearcoatRoughness,
                           .volume_thickness = m.volumeThickness,
                           .attenuation_distance = m.attenuationDistance,
                           .attenuation_color = float3{m.attenuationColor},
                           .blend_mode = materialClass.blendMode,
                           .material_class = materialClass.materialClass,
                           .flags2 = 0U,
                           .transmission_tex = slot(m.transmissionTex),
                           .thickness_tex = slot(m.thicknessTex),
                           .clearcoat_tex = slot(m.clearcoatTex),
                           .clearcoat_roughness_tex = slot(m.clearcoatRoughnessTex),
                           .clearcoat_normal_tex = slot(m.clearcoatNormalTex),
                           .clearcoat_normal_scale = m.clearcoatNormalScale,
                           .specular_tex = slot(m.specularTex),
                           .specular_color_tex = slot(m.specularColorTex),
                           .pad_ = 0U};
    }
    if (materialCount == 0) {
        gpuMaterials[0] = defaultGPUMaterial();  // empty scene: valid default
    }
    counts_.materials = materialCount;
    if (blendRemapped != 0 || mode == TransparencyMode::Forward) {
        if (mode == TransparencyMode::Forward) {
            std::println(
                "scene: transparency routing forward: {} alpha-BLEND material(s) kept on the blended path "
                "(routed to the transparent list)",
                blendRemapped);
        } else {
            std::println(
                "scene: transparency routing legacy-cutout: {} alpha-BLEND material(s) take the alpha-masked "
                "path (no blend pass)",
                blendRemapped);
        }
    }
    cpuMaterials_ = gpuMaterials;
    cpuMaterialNames_.resize(std::max(1U, materialCount));
    for (uint32_t i = 0; i < materialCount; ++i) {
        cpuMaterialNames_[i] = scene.materials[i].name.empty() ? "material" + std::to_string(i) : scene.materials[i].name;
    }
    if (materialCount == 0) {
        cpuMaterialNames_[0] = "default";
    }
    materialManifest = createBuffer(*ctx_, gpuMaterials.size() * sizeof(GPUMaterial),
                                    gfx::BufferUsage::Storage, MemKind::Device);
    upload_->uploadBuffer(materialManifest, 0, std::as_bytes(std::span{gpuMaterials}));
    registerHeapBuffer(bindless_, BufferHeapKind::GPUMaterial, materialManifest, materialsSlot_);

    std::vector<uint8_t> inputLodCounts;
    std::vector<GPUMesh> inputEntries;
    const auto meshStart = Clock::now();
    loadMeshes(scene, lods, groupLimit.kept, materialCount, inputLodCounts, inputEntries);
    counts_.meshSeconds = secondsSince(meshStart);

    const GroupRemap remap = buildGroupRemap(inputLodCounts, limits.maxGroups);
    if (remap.droppedEmpty != 0) {
        std::println(stderr, "scene: {} mesh group(s) produced no LODs and are dropped with their entities",
                     remap.droppedEmpty);
    }
    counts_.meshGroups = remap.kept;
    lodCounts_.assign(remap.kept, 0);
    std::vector<GPUMesh> gpuMeshes(std::max<size_t>(1, static_cast<size_t>(remap.kept) * MAX_LODS));
    for (size_t g = 0; g < remap.newIndex.size(); ++g) {
        if (remap.newIndex[g] == kDroppedGroup) {
            continue;
        }
        const size_t dst = static_cast<size_t>(remap.newIndex[g]) * MAX_LODS;
        std::copy_n(inputEntries.begin() + static_cast<std::ptrdiff_t>(g * MAX_LODS), MAX_LODS,
                    gpuMeshes.begin() + static_cast<std::ptrdiff_t>(dst));
        lodCounts_[remap.newIndex[g]] = inputLodCounts[g];
    }
    cpuMeshes_ = gpuMeshes;
    meshManifest =
        createBuffer(*ctx_, gpuMeshes.size() * sizeof(GPUMesh), gfx::BufferUsage::Storage, MemKind::Device);
    upload_->uploadBuffer(meshManifest, 0, std::as_bytes(std::span{gpuMeshes}));
    registerHeapBuffer(bindless_, BufferHeapKind::GPUMesh, meshManifest, meshesSlot_);

    std::vector<uint32_t> lodCountsGpu(std::max<size_t>(1, lodCounts_.size()), 0U);
    std::ranges::copy(lodCounts_, lodCountsGpu.begin());
    meshGroupLodCounts = createBuffer(*ctx_, lodCountsGpu.size() * sizeof(uint32_t), gfx::BufferUsage::Storage,
                                      MemKind::Device);
    upload_->uploadBuffer(meshGroupLodCounts, 0, std::as_bytes(std::span{lodCountsGpu}));
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, meshGroupLodCounts, meshGroupLodCountsSlot_);

    // Entities.
    std::vector<uint32_t> entityGroups;
    entityGroups.reserve(scene.entities.size());
    for (const CpuEntity& e : scene.entities) {
        entityGroups.push_back(e.meshGroupIndex);
    }
    std::vector<uint8_t> hiddenGroup(scene.meshGroups.size(), 0);
    for (size_t g = 0; g < scene.meshGroups.size(); ++g) {
        hiddenGroup[g] = invisibleMaterial[clampMaterialIndex(scene.meshGroups[g].materialIndex, materialCount)];
    }
    const uint64_t hiddenEntities = hideEntitiesOfGroups(entityGroups, hiddenGroup);
    if (hiddenEntities != 0) {
        std::println(
            "scene: {} entit(ies) skipped: alpha-BLEND material with base alpha below its cutoff (invisible on the "
            "masked path)",
            hiddenEntities);
    }
    const EntityFilter filter = filterEntities(entityGroups, remap.newIndex, limits.maxEntities);
    if (filter.droppedNoGroup > hiddenEntities) {
        std::println(stderr, "scene: {} entit(ies) dropped: their mesh group is missing or empty",
                     filter.droppedNoGroup - hiddenEntities);
    }
    if (filter.droppedOverLimit != 0) {
        std::println(stderr, "scene: more than MAX_ENTITIES ({}) entities; dropped {}", MAX_ENTITIES,
                     filter.droppedOverLimit);
    }
    std::vector<Transform3x4> transforms;
    transforms.reserve(filter.kept.size());
    cpuEntityGroups_ = filter.groups;
    cpuEntityNodes_.reserve(filter.kept.size());
    cpuEntitySkins_.reserve(filter.kept.size());
    cpuEntityAssetGroups_.reserve(filter.kept.size());
    cpuEntityWorld_.reserve(filter.kept.size());
    for (const uint32_t i : filter.kept) {
        const glm::mat4 world = scene.entities[i].world * worldTransform;
        transforms.push_back(toTransform3x4(world));
        cpuEntityWorld_.push_back(world);
        cpuEntityRadius_.push_back(worldRadiusScale(world));
        cpuEntityNodes_.push_back(scene.entities[i].nodeIndex);
        cpuEntitySkins_.push_back(scene.entities[i].skinIndex);
        cpuEntityAssetGroups_.push_back(scene.entities[i].meshGroupIndex);
    }
    counts_.entities = static_cast<uint32_t>(transforms.size());
    counts_.lights = static_cast<uint32_t>(scene.lights.size());
    std::vector<uint32_t> groups = filter.groups;
    transforms.resize(std::max<size_t>(1, transforms.size()));
    groups.resize(transforms.size());
    entityTransforms = createBuffer(*ctx_, transforms.size() * sizeof(Transform3x4), gfx::BufferUsage::Storage,
                                    MemKind::Device);
    entityMeshGroups =
        createBuffer(*ctx_, groups.size() * sizeof(uint32_t), gfx::BufferUsage::Storage, MemKind::Device);
    upload_->uploadBuffer(entityTransforms, 0, std::as_bytes(std::span{transforms}));
    upload_->uploadBuffer(entityMeshGroups, 0, std::as_bytes(std::span{groups}));
    registerHeapBuffer(bindless_, BufferHeapKind::Transform3x4, entityTransforms, entityTransformsSlot_);
    registerHeapBuffer(bindless_, BufferHeapKind::Uint, entityMeshGroups, entityMeshGroupsSlot_);

    for (Buffer& b : instanceRing_) {
        b = createBuffer(*ctx_, kInstanceHeadBytes + (std::max<size_t>(1, transforms.size()) * sizeof(MeshInstance)),
                         gfx::BufferUsage::Storage, MemKind::HostSequential);
    }
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        registerHeapBuffer(bindless_, BufferHeapKind::MeshInstancesHead, instanceRing_[i], instanceHeadSlots_[i]);
        registerHeapBuffer(bindless_, BufferHeapKind::MeshInstance, instanceRing_[i], instanceSlots_[i],
                           kInstanceHeadBytes);
    }

    upload_->flush();
    counts_.totalSeconds = secondsSince(start);
}

auto Scene::buildInstances(const CameraInfo& camera, uint32_t frameIndex, float pixelErrorThreshold,
                           float viewportHeight) -> InstanceUpload {
    const Buffer& ring = instanceRing_[frameIndex % kFramesInFlight];
    if (ring.mapped == nullptr) {
        return {};
    }
    const InstanceSource source = instanceSource();
    std::vector<MeshInstance>& instances = instancesScratch_;
    buildMeshInstances(source, camera, pixelErrorThreshold, viewportHeight, instances);
    const size_t capacity = (ring.size - kInstanceHeadBytes) / sizeof(MeshInstance);
    instances.resize(
        std::min(instances.size(), capacity));  // cannot happen (one per entity), but never write past the buffer

    const MeshInstancesHead head{.count = static_cast<uint32_t>(instances.size()),
                                 .instances = {.slot = instanceSlots_[frameIndex % kFramesInFlight], .elem = 0}};
    std::memcpy(ring.mapped, &head, sizeof(head));
    if (!instances.empty()) {
        std::memcpy(static_cast<std::byte*>(ring.mapped) + kInstanceHeadBytes, instances.data(),
                    instances.size() * sizeof(MeshInstance));
    }
    flushBuffer(*ctx_, ring, 0, kInstanceHeadBytes + (instances.size() * sizeof(MeshInstance)));
    return {.head = {.slot = instanceHeadSlots_[frameIndex % kFramesInFlight], .elem = 0}, .count = head.count, .maxMeshletsPerMesh = maxMeshletsPerMesh(instances, cpuMeshes_)};
}

void Scene::loadTextures(const CpuScene& scene, uint32_t maxTextureSize, bool compress,
                         const std::filesystem::path& cacheDir, bool allowEncode, std::vector<uint32_t>& slotOf) {
    slotOf.assign(scene.textures.size(), 0);

    std::vector<bool> isNormal(scene.textures.size(), false);
    for (const CpuMaterial& m : scene.materials) {
        for (const uint32_t index : {m.normalTex, m.clearcoatNormalTex}) {
            if (index < isNormal.size()) {
                isNormal[index] = true;
            }
        }
    }

    struct Prepared {
        std::optional<DecodedImage> rgba;
        std::optional<BcImage> bc;
    };

    ThreadPool pool;
    const size_t window = pool.size() * 2;
    struct Pending {
        size_t index;
        std::future<Prepared> result;
    };
    std::deque<Pending> pending;
    size_t next = 1;  // [0] is the white placeholder
    bool bindlessFull = false;
    uint32_t skippedFull = 0;

    auto submitMore = [&] {
        while (!bindlessFull && pending.size() < window && next < scene.textures.size()) {
            const size_t i = next++;
            if (!scene.textures[i].valid) {
                continue;
            }
            const CpuTexture* tex = &scene.textures[i];
            const BcUsage usage = isNormal[i] ? BcUsage::Normal : BcUsage::Color;
            const bool srgb = tex->srgb;
            const std::filesystem::path& cacheDirCopy = cacheDir;
            pending.push_back(
                {.index = i,
                 .result = pool.submit([tex, maxTextureSize, compress, usage, srgb, cacheDirCopy, allowEncode] {
                     Prepared prepared;
                     if (std::optional<BcImage> dds = loadDdsTexture(*tex, maxTextureSize)) {
                         prepared.bc = std::move(dds);
                         return prepared;
                     }
                     std::optional<DecodedImage> decoded = decodeTexture(*tex, maxTextureSize);
                     if (!decoded) {
                         return prepared;
                     }
                     if (!compress) {
                         prepared.rgba = std::move(decoded);
                         return prepared;
                     }
                     prepared.bc = encodeBcCached(decoded->rgba, decoded->width, decoded->height, usage, srgb,
                                                  cacheDirCopy, allowEncode);
                     if (!prepared.bc) {
                         prepared.rgba = std::move(decoded);
                     }
                     return prepared;
                 })});
        }
    };

    submitMore();
    while (!pending.empty()) {
        Pending job = std::move(pending.front());
        pending.pop_front();
        submitMore();  // keep the pool busy while this one is uploaded
        Prepared prepared = job.result.get();
        if (bindlessFull) {  // the array filled up while this one was in flight: do not even upload it
            ++skippedFull;
            continue;
        }
        if (!prepared.rgba && !prepared.bc) {
            ++counts_.texturesFailed;
            continue;
        }
        const bool srgb = scene.textures[job.index].srgb;
        Image image;
        if (prepared.bc) {
            const BcImage& bc = *prepared.bc;
            const gfx::Extent3D bcExtent{.width = bc.width, .height = bc.height, .depth = 1};
            image = createImage(*ctx_, {.format = bc.format,
                                        .extent = bcExtent,
                                        .mips = bc.mips,
                                        .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst});
            upload_->uploadImage2DCompressed(image, std::as_bytes(std::span{bc.data}));
            counts_.textureBytes += blockChainBytes(bc.format, bc.width, bc.height, bc.mips);
        } else {
            const gfx::Extent3D extent{.width = prepared.rgba->width, .height = prepared.rgba->height, .depth = 1};
            image = createImage(*ctx_, {.format = srgb ? gfx::Format::R8G8B8A8Srgb : gfx::Format::R8G8B8A8Unorm,
                                        .extent = extent,
                                        .mips = mipCount(extent),
                                        .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::TransferDst});
            upload_->uploadImage2D(image, std::as_bytes(std::span{prepared.rgba->rgba}));
            counts_.textureBytes += mipChainBytes(extent.width, extent.height);
        }
        prepared = {};
        const auto bindlessSlot = bindless_->addSampled(image.view);
        if (!bindlessSlot) {
            std::println(stderr, "bindless sampled-image array full; using fallback");
            upload_->flush();  // the pending copy still references the image we are about to destroy
            ++counts_.texturesFailed;
            bindlessFull = true;
            continue;
        }
        slotOf[job.index] = *bindlessSlot;
        textureSlots_.push_back(*bindlessSlot);
        ++counts_.textures;
        textures_.push_back(std::move(image));
    }
    upload_->flush();
    if (bindlessFull) {
        uint32_t remaining = skippedFull;
        for (size_t i = next; i < scene.textures.size(); ++i) {
            remaining += scene.textures[i].valid ? 1U : 0U;
        }
        counts_.texturesFailed += remaining;
        std::println(stderr, "scene: {} further texture(s) skipped because the bindless array is full", remaining);
    }

    const double mb = static_cast<double>(counts_.textureBytes) / (1024.0 * 1024.0);
    std::println("textures: {} uploaded, {} fell back to white, {:.1f} MB GPU memory including mips (max size {})",
                 counts_.textures, counts_.texturesFailed, mb, maxTextureSize);
    if (static_cast<float>(counts_.textureBytes) > kBudgetBytes) {
        std::println(stderr, "warning: texture memory exceeds the ~10 GB budget; lower --max-texture-size");
    }
}

void Scene::loadMeshes(const CpuScene& scene, const std::vector<std::vector<BuiltLod>>& lods, uint32_t groupCount,
                       uint32_t materialLimit, std::vector<uint8_t>& lodCounts, std::vector<GPUMesh>& entries) {
    lodCounts.assign(groupCount, 0);
    entries.assign(static_cast<size_t>(groupCount) * MAX_LODS, GPUMesh{});
    uint32_t clampedMaterials = 0;

    for (uint32_t g = 0; g < groupCount; ++g) {
        if (g >= lods.size() || lods[g].empty()) {
            std::println(stderr, "scene: mesh group {} ('{}') produced no LODs", g, scene.meshGroups[g].name);
            continue;
        }
        const std::vector<BuiltLod>& groupLods = lods[g];
        if (groupLods.size() > MAX_LODS) {
            std::println(stderr, "scene: mesh group {} ('{}') has {} LODs; dropping those beyond {}", g,
                         scene.meshGroups[g].name, groupLods.size(), MAX_LODS);
        }
        const uint32_t requested = scene.meshGroups[g].materialIndex;
        const uint32_t material = clampMaterialIndex(requested, materialLimit);
        if (material != requested) {
            ++clampedMaterials;
        }
        const size_t lodTotal = std::min<size_t>(groupLods.size(), MAX_LODS);
        lodCounts[g] = static_cast<uint8_t>(lodTotal);
        for (size_t l = 0; l < lodTotal; ++l) {
            const BuiltLod& lod = groupLods[l];
            const auto range = arena_->alloc(lod.blob.size());
            if (!range) {
                std::println(stderr, "scene: mesh arena is full; dropping a LOD of group {}", g);
                break;
            }
            arena_->upload(*range, lod.blob);
            const BlasGeometry blas = blasGeometryDesc(lod);  // the positions / primitive sections the BLAS build reads
            GPUMesh& out = entries[(static_cast<size_t>(g) * MAX_LODS) + l];
            out = {.material_index = material,
                   .meshlet_count = lod.meshletCount,
                   .vertex_count = lod.vertexCount,
                   .primitive_count = lod.triangleCount,
                   .lod_error = lod.lodError,
                   .aabb = lod.aabb,
                   .bounding_sphere = lod.sphere,
                   .meshlets = arena_->refFor<Meshlet>(*range, lod.offsets.meshlets, BufferHeapKind::Meshlet),
                   .meshlet_bounds =
                       arena_->refFor<BoundingSphere>(*range, lod.offsets.bounds, BufferHeapKind::BoundingSphere),
                   .meshlet_aabbs = arena_->refFor<Aabb>(*range, lod.offsets.aabbs, BufferHeapKind::Aabb),
                   .micro_indices = arena_->refFor<uint32_t>(*range, lod.offsets.micro, BufferHeapKind::Uint),
                   .indirect_vertices =
                       arena_->refFor<uint32_t>(*range, lod.offsets.indirect, BufferHeapKind::Uint),
                   .primitive_indices = arena_->refFor<uint32_t>(*range, blas.indexOffset, BufferHeapKind::Uint),
                    .positions = arena_->refFor<float3>(*range, blas.vertexOffset, BufferHeapKind::Float3),
                    .uvs = lod.hasUvs ? arena_->refFor<float2>(*range, lod.offsets.uvs, BufferHeapKind::Float2)
                                       : DeviceRef<float2>{},
                    .normals = lod.hasNormals
                                   ? arena_->refFor<float3>(*range, lod.offsets.normals, BufferHeapKind::Float3)
                                   : DeviceRef<float3>{},
                    .joints = lod.hasJoints
                                  ? arena_->refFor<uint4>(*range, lod.offsets.joints, BufferHeapKind::Uint4)
                                  : DeviceRef<uint4>{},
                    .weights = lod.hasJoints
                                   ? arena_->refFor<float4>(*range, lod.offsets.weights, BufferHeapKind::Float4)
                                   : DeviceRef<float4>{},
                    .morph_positions = lod.morphCount != 0
                                           ? arena_->refFor<float3>(*range, lod.offsets.morphPositions,
                                                                    BufferHeapKind::Float3)
                                           : DeviceRef<float3>{},
                    .morph_normals = lod.morphCount != 0
                                         ? arena_->refFor<float3>(*range, lod.offsets.morphNormals,
                                                                  BufferHeapKind::Float3)
                                         : DeviceRef<float3>{},
                    .colors = lod.hasColors
                                  ? arena_->refFor<float4>(*range, lod.offsets.colors, BufferHeapKind::Float4)
                                  : DeviceRef<float4>{},
                    .morph_count = lod.morphCount,
                    .pad_ = 0U};
            counts_.meshBytes += lod.blob.size();
            counts_.meshlets += lod.meshletCount;
            counts_.triangles += lod.triangleCount;
            if (l == 0) {
                counts_.trianglesLod0 += lod.triangleCount;
            }
            ++counts_.meshLods;
            lodRanges_.push_back(*range);
        }
    }
    if (clampedMaterials != 0) {
        std::println(stderr,
                     "scene: {} mesh group(s) referenced a material beyond MAX_MATERIALS; using the default material",
                     clampedMaterials);
    }
}
