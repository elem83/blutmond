#include "scene/fbx_loader.hpp"

#include "scene/material_rules.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <format>
#include <map>
#include <memory>
#include <print>
#include <tuple>
#include <ufbx.h>
#include <utility>
#include <vector>

namespace {

struct SceneDeleter {
    void operator()(ufbx_scene* scene) const noexcept {
        if (scene != nullptr) {
            ufbx_free_scene(scene);
        }
    }
};

using ScenePtr = std::unique_ptr<ufbx_scene, SceneDeleter>;

struct FbxVertex {
    float3 position{0.0F};
    float3 normal{0.0F, 0.0F, 1.0F};
    float2 uv{0.0F};
    float4 color{1.0F};
};

auto toLower(std::string s) -> std::string {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

auto toGlm(const ufbx_vec3& v) -> glm::vec3 {
    return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
}

auto toGlm(const ufbx_vec4& v) -> glm::vec4 {
    return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z), static_cast<float>(v.w)};
}

auto toGlm(const ufbx_vec2& v) -> glm::vec2 {
    return {static_cast<float>(v.x), static_cast<float>(v.y)};
}

auto toGlm(const ufbx_quat& q) -> glm::vec4 {
    return {static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z), static_cast<float>(q.w)};
}

auto toGlm(const ufbx_matrix& m) -> glm::mat4 {
    glm::mat4 g{1.0F};
    g[0] = {static_cast<float>(m.cols[0].x), static_cast<float>(m.cols[0].y), static_cast<float>(m.cols[0].z), 0.0F};
    g[1] = {static_cast<float>(m.cols[1].x), static_cast<float>(m.cols[1].y), static_cast<float>(m.cols[1].z), 0.0F};
    g[2] = {static_cast<float>(m.cols[2].x), static_cast<float>(m.cols[2].y), static_cast<float>(m.cols[2].z), 0.0F};
    g[3] = {static_cast<float>(m.cols[3].x), static_cast<float>(m.cols[3].y), static_cast<float>(m.cols[3].z), 1.0F};
    return g;
}

auto formatError(const ufbx_error& error) -> std::string {
    char buf[512]{};
    ufbx_format_error(buf, sizeof(buf), &error);
    return std::string{buf};
}

void generateNormals(MeshInput& mesh) {
    std::vector<glm::vec3> acc(mesh.positions.size(), glm::vec3{0.0F});
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        const uint32_t a = mesh.indices[i];
        const uint32_t b = mesh.indices[i + 1];
        const uint32_t c = mesh.indices[i + 2];
        const glm::vec3 n = glm::cross(mesh.positions[b] - mesh.positions[a], mesh.positions[c] - mesh.positions[a]);
        acc[a] += n;
        acc[b] += n;
        acc[c] += n;
    }
    mesh.normals.resize(acc.size());
    for (size_t i = 0; i < acc.size(); ++i) {
        const float len = glm::length(acc[i]);
        mesh.normals[i] = (len > 1e-20F && std::isfinite(len)) ? acc[i] / len : glm::vec3{0.0F, 0.0F, 1.0F};
    }
}

auto ddsHasAlphaCutout(const std::filesystem::path& path) -> bool {
    if (path.empty() || toLower(path.extension().string()) != ".dds") {
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::byte hdr[128]{};
    if (!in.read(reinterpret_cast<char*>(hdr), 128)) {
        return false;
    }
    if (std::memcmp(hdr, "DDS ", 4) != 0 || std::memcmp(hdr + 84, "DXT5", 4) != 0) {
        return false;
    }
    uint32_t height = 0;
    uint32_t width = 0;
    std::memcpy(&height, hdr + 12, sizeof(height));
    std::memcpy(&width, hdr + 16, sizeof(width));
    if (width == 0 || height == 0) {
        return false;
    }
    const uint64_t blocks = static_cast<uint64_t>((width + 3U) / 4U) * static_cast<uint64_t>((height + 3U) / 4U);
    const uint64_t limit = std::min<uint64_t>(blocks, 262144ULL);
    std::vector<std::byte> buf(16 * 1024);
    uint64_t checked = 0;
    while (checked < limit && in) {
        const uint64_t batch = std::min<uint64_t>(limit - checked, 1024ULL);
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(batch * 16));
        const std::streamsize got = in.gcount();
        const uint64_t gotBlocks = static_cast<uint64_t>(got) / 16ULL;
        if (gotBlocks == 0) {
            break;
        }
        for (uint64_t i = 0; i < gotBlocks; ++i) {
            const uint8_t a0 = static_cast<uint8_t>(buf[static_cast<size_t>(i * 16)]);
            const uint8_t a1 = static_cast<uint8_t>(buf[static_cast<size_t>(i * 16 + 1)]);
            if (a0 < 128U || a1 < 128U) {
                return true;
            }
        }
        checked += gotBlocks;
    }
    return false;
}

auto makeOpts() -> ufbx_load_opts {
    ufbx_load_opts opts{};
    opts.target_axes = ufbx_axes_right_handed_y_up;
    opts.target_unit_meters = 1.0;
    opts.space_conversion = UFBX_SPACE_CONVERSION_TRANSFORM_ROOT;
    opts.generate_missing_normals = true;
    opts.normalize_normals = true;
    opts.ignore_missing_external_files = true;
    opts.path_separator = '/';
    return opts;
}

class FbxConverter {
   public:
    FbxConverter(const ufbx_scene& scene, std::filesystem::path baseDir)
        : fbx_(scene), baseDir_(std::move(baseDir)) {}

    auto run() -> std::expected<CpuScene, std::string> {
        scene_.textures.push_back({.valid = true});
        scene_.materials.push_back(CpuMaterial{.name = "default"});
        buildNodes();
        for (size_t i = 0; i < fbx_.nodes.count; ++i) {
            const ufbx_node* node = fbx_.nodes.data[i];
            if (node->mesh != nullptr) {
                convertMeshNode(node, static_cast<uint32_t>(i));
            }
            if (node->light != nullptr) {
                convertLightNode(node, static_cast<uint32_t>(i));
            }
        }
        if (skippedParts_ > 0) {
            std::println(stderr, "fbx: skipped {} unusable mesh part(s)", skippedParts_);
        }
        return std::move(scene_);
    }

   private:
    void buildNodes() {
        scene_.nodes.resize(fbx_.nodes.count);
        for (size_t i = 0; i < fbx_.nodes.count; ++i) {
            const ufbx_node* src = fbx_.nodes.data[i];
            CpuNode& dst = scene_.nodes[i];
            dst.translation = toGlm(src->local_transform.translation);
            dst.rotation = toGlm(src->local_transform.rotation);
            dst.scale = toGlm(src->local_transform.scale);
            dst.parent = src->parent != nullptr ? static_cast<int32_t>(src->parent->typed_id) : -1;
            dst.children.reserve(src->children.count);
            for (size_t c = 0; c < src->children.count; ++c) {
                dst.children.push_back(static_cast<uint32_t>(src->children.data[c]->typed_id));
            }
        }
    }

    auto resolveTexturePath(const ufbx_texture* tex) const -> std::filesystem::path {
        std::error_code ec;
        if (tex->filename.length > 0) {
            const std::filesystem::path p{std::string{tex->filename.data, tex->filename.length}};
            if (std::filesystem::is_regular_file(p, ec)) {
                return p;
            }
        }
        if (tex->relative_filename.length > 0) {
            const std::filesystem::path rel{std::string{tex->relative_filename.data, tex->relative_filename.length}};
            const std::filesystem::path joined = baseDir_ / rel;
            if (std::filesystem::is_regular_file(joined, ec)) {
                return joined;
            }
            const std::filesystem::path flat = baseDir_ / rel.filename();
            if (std::filesystem::is_regular_file(flat, ec)) {
                return flat;
            }
        }
        if (tex->filename.length > 0) {
            const std::filesystem::path p{std::string{tex->filename.data, tex->filename.length}};
            const std::filesystem::path flat = baseDir_ / p.filename();
            if (std::filesystem::is_regular_file(flat, ec)) {
                return flat;
            }
        }
        return {};
    }

    auto texture(const ufbx_texture* tex, const bool srgb) -> uint32_t {
        if (tex == nullptr) {
            return 0;
        }
        const auto key = std::make_pair(tex, srgb);
        if (const auto it = textureMap_.find(key); it != textureMap_.end()) {
            return it->second;
        }
        CpuTexture out;
        out.srgb = srgb;
        if (tex->content.size > 0 && tex->content.data != nullptr) {
            const auto* begin = static_cast<const std::byte*>(tex->content.data);
            out.embedded.assign(begin, begin + tex->content.size);
            out.valid = !out.embedded.empty();
        } else {
            out.path = resolveTexturePath(tex);
            out.valid = !out.path.empty();
        }
        if (!out.valid) {
            textureMap_[key] = 0;
            return 0;
        }
        const uint32_t slot = static_cast<uint32_t>(scene_.textures.size());
        scene_.textures.push_back(std::move(out));
        textureMap_[key] = slot;
        return slot;
    }

    static auto samplerKindOf(const ufbx_texture* tex) -> SamplerKind {
        if (tex == nullptr) {
            return SamplerKind::Repeat;
        }
        if (tex->wrap_u == UFBX_WRAP_CLAMP && tex->wrap_v == UFBX_WRAP_CLAMP) {
            return SamplerKind::Clamp;
        }
        return SamplerKind::Repeat;
    }

    auto material(const ufbx_material* mat) -> uint32_t {
        if (mat == nullptr) {
            return 0;
        }
        if (const auto it = materialMap_.find(mat); it != materialMap_.end()) {
            return it->second;
        }
        CpuMaterial out;
        out.name = std::string{mat->name.data, mat->name.length};

        const auto& pbr = mat->pbr;
        const auto& fbxMat = mat->fbx;

        if (pbr.base_color.has_value) {
            out.baseColor = toGlm(pbr.base_color.value_vec4);
        } else if (fbxMat.diffuse_color.has_value) {
            out.baseColor = toGlm(fbxMat.diffuse_color.value_vec4);
        }

        if (pbr.base_factor.has_value) {
            const float f = static_cast<float>(pbr.base_factor.value_real);
            out.baseColor.r *= f;
            out.baseColor.g *= f;
            out.baseColor.b *= f;
        }

        const ufbx_texture* diffuseSrc =
            pbr.base_color.texture != nullptr ? pbr.base_color.texture : fbxMat.diffuse_color.texture;
        if (diffuseSrc != nullptr) {
            out.diffuseTex = texture(diffuseSrc, true);
            out.samplerKind = samplerKindOf(diffuseSrc);
        }

        const ufbx_texture* normalSrc = pbr.normal_map.texture != nullptr   ? pbr.normal_map.texture
                                        : fbxMat.normal_map.texture != nullptr ? fbxMat.normal_map.texture
                                                                               : fbxMat.bump.texture;
        if (normalSrc != nullptr) {
            out.normalTex = texture(normalSrc, false);
        }

        if (pbr.roughness.has_value) {
            out.roughness = static_cast<float>(pbr.roughness.value_real);
        }
        if (pbr.metalness.has_value) {
            out.metalness = static_cast<float>(pbr.metalness.value_real);
        }
        const ufbx_texture* mrSrc =
            pbr.roughness.texture != nullptr ? pbr.roughness.texture : pbr.metalness.texture;
        if (mrSrc != nullptr) {
            out.roughnessMetalnessTex = texture(mrSrc, false);
        }

        const float emissionFactor = pbr.emission_factor.has_value ? static_cast<float>(pbr.emission_factor.value_real) : 1.0F;
        if (pbr.emission_color.has_value) {
            out.emissive = toGlm(pbr.emission_color.value_vec3) * emissionFactor;
        } else if (fbxMat.emission_color.has_value) {
            out.emissive = toGlm(fbxMat.emission_color.value_vec3) * emissionFactor;
        }
        const ufbx_texture* emissiveSrc =
            pbr.emission_color.texture != nullptr ? pbr.emission_color.texture : fbxMat.emission_color.texture;
        if (emissiveSrc != nullptr) {
            out.emissiveTex = texture(emissiveSrc, true);
        }

        const ufbx_texture* opacitySrc =
            pbr.opacity.texture != nullptr ? pbr.opacity.texture : fbxMat.transparency_color.texture;
        MaterialAlphaMode alpha = MaterialAlphaMode::Opaque;
        if (opacitySrc != nullptr) {
            out.opacityTex = texture(opacitySrc, false);
            if (out.opacityTex != 0) {
                alpha = MaterialAlphaMode::Mask;
                out.flags |= kMaterialFlagAlphaDiscard;
            }
        } else if (pbr.opacity.has_value && pbr.opacity.value_real > 0.001 && pbr.opacity.value_real < 0.999) {
            out.baseColor.a = static_cast<float>(pbr.opacity.value_real);
            alpha = MaterialAlphaMode::Blend;
            out.flags |= kMaterialFlagBlend;
        } else if (fbxMat.transparency_color.has_value && fbxMat.transparency_factor.has_value) {
            const auto& tc = fbxMat.transparency_color.value_vec3;
            const double tcMax = std::max({tc.x, tc.y, tc.z});
            const double t = tcMax * fbxMat.transparency_factor.value_real;
            if (t > 0.001 && t < 0.999) {
                out.baseColor.a = static_cast<float>(1.0 - t);
                alpha = MaterialAlphaMode::Blend;
                out.flags |= kMaterialFlagBlend;
            }
        }

        if (alpha == MaterialAlphaMode::Opaque && out.diffuseTex != 0) {
            const auto& texPath = scene_.textures[out.diffuseTex].path;
            auto it = ddsAlphaCache_.find(texPath);
            bool hasCutout = false;
            if (it != ddsAlphaCache_.end()) {
                hasCutout = it->second;
            } else {
                hasCutout = ddsHasAlphaCutout(texPath);
                ddsAlphaCache_.emplace(texPath, hasCutout);
            }
            if (hasCutout) {
                out.opacityTex = out.diffuseTex;
                alpha = MaterialAlphaMode::Mask;
                out.flags |= kMaterialFlagAlphaDiscard | kMaterialFlagDoubleSided;
            }
        }

        const MaterialClassification cls = classifyMaterial(alpha, out.transmission, out.volumeThickness);
        out.blendMode = cls.blendMode;
        out.materialClass = cls.materialClass;

        if (mat->features.double_sided.enabled && mat->features.double_sided.is_explicit) {
            out.flags |= kMaterialFlagDoubleSided;
        }

        const uint32_t slot = static_cast<uint32_t>(scene_.materials.size());
        scene_.materials.push_back(std::move(out));
        materialMap_[mat] = slot;
        return slot;
    }

    auto buildMeshPart(const ufbx_mesh* mesh, const ufbx_mesh_part& part, const ufbx_material* mat)
        -> std::expected<CpuMeshGroup, std::string> {
        if (part.num_triangles == 0 || mesh->max_face_triangles == 0) {
            return std::unexpected("empty mesh part");
        }
        const size_t triCap = static_cast<size_t>(mesh->max_face_triangles) * 3;
        std::vector<uint32_t> triIndices(triCap);
        std::vector<FbxVertex> rawVertices;
        rawVertices.reserve(static_cast<size_t>(part.num_triangles) * 3);

        const bool hasNormals = mesh->vertex_normal.exists;
        const bool hasUvs = mesh->vertex_uv.exists;
        const bool hasColors = mesh->vertex_color.exists;

        for (size_t f = 0; f < part.face_indices.count; ++f) {
            const uint32_t faceIndex = part.face_indices.data[f];
            const ufbx_face face = mesh->faces.data[faceIndex];
            const uint32_t numTris = ufbx_triangulate_face(triIndices.data(), triCap, mesh, face);
            for (uint32_t i = 0; i < numTris * 3; ++i) {
                const uint32_t vi = triIndices[i];
                FbxVertex v{};
                v.position = toGlm(ufbx_get_vertex_vec3(&mesh->vertex_position, vi));
                if (hasNormals) {
                    const glm::vec3 n = toGlm(ufbx_get_vertex_vec3(&mesh->vertex_normal, vi));
                    const float len = glm::length(n);
                    v.normal = (len > 1e-20F && std::isfinite(len)) ? n / len : glm::vec3{0.0F, 0.0F, 1.0F};
                }
                if (hasUvs) {
                    const glm::vec2 uv = toGlm(ufbx_get_vertex_vec2(&mesh->vertex_uv, vi));
                    v.uv = {uv.x, 1.0F - uv.y};
                }
                if (hasColors) {
                    v.color = toGlm(ufbx_get_vertex_vec4(&mesh->vertex_color, vi));
                }
                rawVertices.push_back(v);
            }
        }

        if (rawVertices.empty()) {
            return std::unexpected("triangulation produced no vertices");
        }

        std::vector<uint32_t> indices(rawVertices.size());
        ufbx_vertex_stream streams[1]{};
        streams[0].data = rawVertices.data();
        streams[0].vertex_count = rawVertices.size();
        streams[0].vertex_size = sizeof(FbxVertex);

        ufbx_error err{};
        const size_t numVerts =
            ufbx_generate_indices(streams, 1, indices.data(), indices.size(), nullptr, &err);
        if (err.type != UFBX_ERROR_NONE || numVerts == 0) {
            return std::unexpected(formatError(err));
        }

        CpuMeshGroup group;
        MeshInput& m = group.mesh;
        m.positions.resize(numVerts);
        m.normals.resize(numVerts);
        m.uvs.resize(numVerts);
        if (hasColors) {
            m.colors.resize(numVerts);
        }
        for (size_t i = 0; i < numVerts; ++i) {
            m.positions[i] = rawVertices[i].position;
            m.normals[i] = rawVertices[i].normal;
            m.uvs[i] = rawVertices[i].uv;
            if (hasColors) {
                m.colors[i] = rawVertices[i].color;
            }
        }
        m.indices = std::move(indices);
        m.indices.resize(m.indices.size() - (m.indices.size() % 3));
        if (m.indices.empty()) {
            return std::unexpected("no triangles");
        }
        if (!hasNormals) {
            generateNormals(m);
        }

        group.materialIndex = material(mat);
        group.name = std::string{mesh->name.data, mesh->name.length};
        return group;
    }

    auto meshGroup(const ufbx_mesh* mesh, const ufbx_mesh_part& part, const ufbx_material* mat) -> uint32_t {
        const auto key = std::make_tuple(mesh, part.index, mat);
        if (const auto it = meshGroupMap_.find(key); it != meshGroupMap_.end()) {
            return it->second;
        }
        auto group = buildMeshPart(mesh, part, mat);
        if (!group) {
            ++skippedParts_;
            meshGroupMap_[key] = kSkipped;
            return kSkipped;
        }
        const uint32_t slot = static_cast<uint32_t>(scene_.meshGroups.size());
        scene_.meshGroups.push_back(std::move(*group));
        meshGroupMap_[key] = slot;
        return slot;
    }

    void convertMeshNode(const ufbx_node* node, const uint32_t nodeIndex) {
        const ufbx_mesh* mesh = node->mesh;
        const glm::mat4 world = toGlm(node->geometry_to_world);
        if (mesh->material_parts.count == 0) {
            return;
        }
        for (size_t p = 0; p < mesh->material_parts.count; ++p) {
            const ufbx_mesh_part& part = mesh->material_parts.data[p];
            if (part.num_triangles == 0) {
                continue;
            }
            const ufbx_material* mat =
                part.index < node->materials.count ? node->materials.data[part.index] : nullptr;
            const uint32_t group = meshGroup(mesh, part, mat);
            if (group != kSkipped) {
                scene_.entities.push_back({
                    .world = world,
                    .meshGroupIndex = group,
                    .nodeIndex = nodeIndex,
                    .skinIndex = kNoSkin,
                });
            }
        }
    }

    void convertLightNode(const ufbx_node* node, const uint32_t nodeIndex) {
        const ufbx_light* light = node->light;
        const glm::mat4 world = toGlm(node->node_to_world);
        CpuLight out;
        switch (light->type) {
            case UFBX_LIGHT_DIRECTIONAL:
                out.type = CpuLight::Type::Directional;
                break;
            case UFBX_LIGHT_SPOT:
                out.type = CpuLight::Type::Spot;
                break;
            default:
                out.type = CpuLight::Type::Point;
                break;
        }
        out.color = toGlm(light->color);
        out.intensity = static_cast<float>(light->intensity);
        out.innerConeAngle = static_cast<float>(light->inner_angle);
        out.outerConeAngle = static_cast<float>(light->outer_angle);
        out.position = glm::vec3{world[3]};
        const glm::vec3 dir = glm::mat3{world} * toGlm(light->local_direction);
        out.direction = glm::length(dir) > 1e-20F ? glm::normalize(dir) : glm::vec3{0.0F, 0.0F, -1.0F};
        out.nodeIndex = nodeIndex;
        scene_.lights.push_back(out);
    }

    static constexpr uint32_t kSkipped = 0xFFFFFFFFU;

    const ufbx_scene& fbx_;
    std::filesystem::path baseDir_;
    CpuScene scene_;
    std::map<const ufbx_material*, uint32_t> materialMap_;
    std::map<std::pair<const ufbx_texture*, bool>, uint32_t> textureMap_;
    std::map<std::filesystem::path, bool> ddsAlphaCache_;
    std::map<std::tuple<const ufbx_mesh*, uint32_t, const ufbx_material*>, uint32_t> meshGroupMap_;
    size_t skippedParts_ = 0;
};

}

auto isFbxPath(const std::filesystem::path& path) -> bool {
    return toLower(path.extension().string()) == ".fbx";
}

auto loadFbx(const std::filesystem::path& requested) -> std::expected<CpuScene, std::string> {
    std::error_code ec;
    const std::filesystem::path path = std::filesystem::canonical(requested, ec);
    if (ec || !std::filesystem::is_regular_file(path, ec)) {
        return std::unexpected(std::format("cannot open '{}'", requested.string()));
    }
    const ufbx_load_opts opts = makeOpts();
    ufbx_error error{};
    ScenePtr scene{ufbx_load_file(path.string().c_str(), &opts, &error)};
    if (!scene) {
        return std::unexpected(std::format("cannot load '{}': {}", path.string(), formatError(error)));
    }
    return FbxConverter{*scene, path.parent_path()}.run();
}

auto loadFbxFromMemory(const std::span<const std::byte> data, const std::filesystem::path& baseDir)
    -> std::expected<CpuScene, std::string> {
    if (data.empty()) {
        return std::unexpected("empty input");
    }
    const ufbx_load_opts opts = makeOpts();
    ufbx_error error{};
    ScenePtr scene{ufbx_load_memory(data.data(), data.size(), &opts, &error)};
    if (!scene) {
        return std::unexpected(formatError(error));
    }
    return FbxConverter{*scene, baseDir}.run();
}

auto loadScene(const std::filesystem::path& path) -> std::expected<CpuScene, std::string> {
    return isFbxPath(path) ? loadFbx(path) : loadGltf(path);
}
