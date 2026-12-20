#include "scene/gltf_loader.hpp"

#include <cmath>

#include "scene/material_rules.hpp"

#include "shared/lights.inl"

#include <algorithm>
#include <fastgltf/core.hpp>
#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <format>
#include <map>
#include <tuple>
#include <optional>
#include <print>
#include <utility>
#include <variant>

namespace {

constexpr size_t kMaxNodeDepth = 256;  // glTF forbids cycles; this keeps a hostile file from recursing forever

auto describe(fastgltf::Error error) -> std::string {
    return std::format("{}: {}", fastgltf::getErrorName(error), fastgltf::getErrorMessage(error));
}

auto toGlm(const fastgltf::math::fmat4x4& m) -> glm::mat4 {
    glm::mat4 g;
    for (size_t c = 0; c < 4; ++c) {
        for (size_t r = 0; r < 4; ++r) {
            g[static_cast<glm::length_t>(c)][static_cast<glm::length_t>(r)] = m[c][r];
        }
    }
    return g;
}

// Area-weighted vertex normals. Always unit length (+Z for vertices without a usable triangle).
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

// Re-triangulates strips and fans into a plain triangle list.
auto toTriangleList(fastgltf::PrimitiveType type, const std::vector<uint32_t>& in) -> std::vector<uint32_t> {
    if (type == fastgltf::PrimitiveType::Triangles) {
        return in;
    }
    std::vector<uint32_t> out;
    if (in.size() < 3) {
        return out;
    }
    for (size_t i = 0; i + 2 < in.size(); ++i) {
        if (type == fastgltf::PrimitiveType::TriangleStrip) {
            const bool odd = (i & 1U) != 0;
            out.insert(out.end(), {in[odd ? i + 1 : i], in[odd ? i : i + 1], in[i + 2]});
        } else {
            out.insert(out.end(), {in[0], in[i + 1], in[i + 2]});
        }
    }
    return out;
}

class Converter {
   public:
    Converter(const fastgltf::Asset& asset, std::filesystem::path baseDir)
        : asset_(asset), baseDir_(std::move(baseDir)) {}

    auto run() -> std::expected<CpuScene, std::string> {
        scene_.textures.push_back({.valid = true});  // [0]: white placeholder
        for (const std::string& used : asset_.extensionsUsed) {
            if (used == "KHR_materials_dispersion" || used == "KHR_materials_diffuse_transmission" ||
                used == "KHR_materials_sheen" || used == "KHR_materials_iridescence" ||
                used == "KHR_materials_anisotropy") {
                std::println(stderr, "gltf: {} is not supported; rendering without it", used);
            }
        }
        scene_.materials.push_back(CpuMaterial{.name = "default"});
        materialMap_.assign(asset_.materials.size(), kUnset);

        buildNodes();
        buildSkins();
        buildAnimations();

        std::vector<size_t> roots;
        if (!asset_.scenes.empty()) {
            const size_t sceneIndex = asset_.defaultScene.value_or(0);
            if (sceneIndex >= asset_.scenes.size()) {
                return std::unexpected("default scene index out of range");
            }
            roots = asset_.scenes[sceneIndex].nodeIndices;
        } else {
            std::vector<bool> isChild(asset_.nodes.size(), false);
            for (const auto& n : asset_.nodes) {
                for (const size_t c : n.children) {
                    if (c < isChild.size()) {
                        isChild[c] = true;
                    }
                }
            }
            for (size_t i = 0; i < asset_.nodes.size(); ++i) {
                if (!isChild[i]) {
                    roots.push_back(i);
                }
            }
        }
        visitLimit_ = (asset_.nodes.size() * 10) + 1000;
        for (const size_t root : roots) {
            if (visitLimitHit_) {
                break;
            }
            if (auto r = visit(root, glm::mat4{1.0F}, 0); !r) {
                return std::unexpected(std::move(r.error()));
            }
        }

        if (skippedPrimitives_ != 0) {
            std::println(stderr, "gltf: skipped {} unusable primitive(s)", skippedPrimitives_);
        }
        if (textureTransformIgnored_) {
            std::println(stderr,
                         "gltf: KHR_texture_transform / texCoord != 0 is ignored (not supported by GPUMaterial)");
        }
        return std::move(scene_);
    }

    private:
    void buildNodes() {
        scene_.nodes.resize(asset_.nodes.size());
        for (size_t i = 0; i < asset_.nodes.size(); ++i) {
            const fastgltf::Node& src = asset_.nodes[i];
            CpuNode& out = scene_.nodes[i];
            if (const auto* trs = std::get_if<fastgltf::TRS>(&src.transform)) {
                out.translation = {trs->translation[0], trs->translation[1], trs->translation[2]};
                out.rotation = {trs->rotation[0], trs->rotation[1], trs->rotation[2], trs->rotation[3]};
                out.scale = {trs->scale[0], trs->scale[1], trs->scale[2]};
            } else {
                glm::vec3 translation{};
                glm::vec3 scale{1.0F};
                glm::quat rotation{1.0F, 0.0F, 0.0F, 0.0F};
                glm::vec3 skew{};
                glm::vec4 perspective{0.0F, 0.0F, 0.0F, 1.0F};
                if (glm::decompose(toGlm(fastgltf::getLocalTransformMatrix(src)), scale, rotation, translation, skew,
                                   perspective)) {
                    out.translation = translation;
                    out.rotation = {rotation.x, rotation.y, rotation.z, rotation.w};
                    out.scale = scale;
                }
            }
            out.weights.reserve(src.weights.size());
            for (const auto w : src.weights) {
                out.weights.push_back(static_cast<float>(w));
            }
            out.children.reserve(src.children.size());
            for (const size_t child : src.children) {
                if (child < scene_.nodes.size()) {
                    out.children.push_back(static_cast<uint32_t>(child));
                    scene_.nodes[child].parent = static_cast<int32_t>(i);
                }
            }
        }
    }

    void buildSkins() {
        std::vector<glm::mat4> bindWorlds(scene_.nodes.size(), glm::mat4{1.0F});
        std::vector<char> done(scene_.nodes.size(), 0);
        const auto computeWorld = [&](auto&& self, uint32_t index, uint32_t depth) -> glm::mat4 {
            if (done[index] || depth > scene_.nodes.size() + 1) {
                return bindWorlds[index];
            }
            const CpuNode& node = scene_.nodes[index];
            const glm::quat rotation{node.rotation.w, node.rotation.x, node.rotation.y, node.rotation.z};
            const glm::mat4 local = glm::translate(glm::mat4{1.0F}, node.translation) * glm::mat4_cast(rotation) *
                                    glm::scale(glm::mat4{1.0F}, node.scale);
            glm::mat4 world = local;
            if (node.parent >= 0 && static_cast<uint32_t>(node.parent) < scene_.nodes.size()) {
                world = self(self, static_cast<uint32_t>(node.parent), depth + 1) * local;
            }
            bindWorlds[index] = world;
            done[index] = 1;
            return world;
        };
        for (uint32_t i = 0; i < bindWorlds.size(); ++i) {
            (void)computeWorld(computeWorld, i, 0);
        }

        scene_.skins.reserve(asset_.skins.size());
        for (size_t s = 0; s < asset_.skins.size(); ++s) {
            const fastgltf::Skin& src = asset_.skins[s];
            CpuSkin out;
            out.joints.reserve(src.joints.size());
            for (const size_t joint : src.joints) {
                out.joints.push_back(static_cast<uint32_t>(joint));
            }
            bool haveIbm = false;
            out.inverseBindMatrices.assign(out.joints.size(), glm::mat4{1.0F});
            if (src.inverseBindMatrices && *src.inverseBindMatrices < asset_.accessors.size()) {
                const fastgltf::Accessor& ibm = asset_.accessors[*src.inverseBindMatrices];
                if (ibm.type == fastgltf::AccessorType::Mat4 && ibm.count == out.joints.size()) {
                    fastgltf::iterateAccessorWithIndex<glm::mat4>(asset_, ibm, [&](const glm::mat4& v, size_t i) {
                        if (i < out.inverseBindMatrices.size()) {
                            out.inverseBindMatrices[i] = v;
                        }
                    });
                    haveIbm = true;
                }
            }
            if (!haveIbm) {
                glm::mat4 meshWorld{1.0F};
                for (size_t n = 0; n < asset_.nodes.size(); ++n) {
                    if (asset_.nodes[n].skinIndex && *asset_.nodes[n].skinIndex == s) {
                        meshWorld = bindWorlds[n];
                        break;
                    }
                }
                for (size_t j = 0; j < out.joints.size(); ++j) {
                    const uint32_t joint = out.joints[j];
                    const glm::mat4 jointWorld = joint < bindWorlds.size() ? bindWorlds[joint] : glm::mat4{1.0F};
                    out.inverseBindMatrices[j] = glm::inverse(jointWorld) * meshWorld;
                }
            }
            scene_.skins.push_back(std::move(out));
        }
    }

    void buildAnimations() {
        using fastgltf::AnimationInterpolation;
        using fastgltf::AnimationPath;
        for (const fastgltf::Animation& src : asset_.animations) {
            CpuAnimation anim;
            anim.name = src.name;
            for (const fastgltf::AnimationChannel& channel : src.channels) {
                if (!channel.nodeIndex || *channel.nodeIndex >= scene_.nodes.size() ||
                    channel.samplerIndex >= src.samplers.size()) {
                    continue;
                }
                CpuChannel out;
                out.node = static_cast<uint32_t>(*channel.nodeIndex);
                const fastgltf::AnimationSampler& sampler = src.samplers[channel.samplerIndex];
                out.sampler.interpolation = sampler.interpolation == AnimationInterpolation::Step
                                                ? AnimInterp::Step
                                                : sampler.interpolation == AnimationInterpolation::CubicSpline
                                                      ? AnimInterp::CubicSpline
                                                      : AnimInterp::Linear;
                if (sampler.inputAccessor >= asset_.accessors.size() ||
                    sampler.outputAccessor >= asset_.accessors.size()) {
                    continue;
                }
                const fastgltf::Accessor& times = asset_.accessors[sampler.inputAccessor];
                const fastgltf::Accessor& values = asset_.accessors[sampler.outputAccessor];
                if (times.type != fastgltf::AccessorType::Scalar || times.count == 0) {
                    continue;
                }
                out.sampler.times.assign(times.count, 0.0F);
                fastgltf::iterateAccessorWithIndex<float>(asset_, times,
                                                          [&](float v, size_t i) { out.sampler.times[i] = v; });
                if (channel.path == AnimationPath::Rotation) {
                    out.path = AnimPath::Rotation;
                    if (values.type != fastgltf::AccessorType::Vec4) {
                        continue;
                    }
                    out.sampler.values.assign(values.count, glm::vec4{0.0F, 0.0F, 0.0F, 1.0F});
                    fastgltf::iterateAccessorWithIndex<glm::vec4>(asset_, values, [&](const glm::vec4& v, size_t i) {
                        out.sampler.values[i] = v;
                    });
                } else if (channel.path == AnimationPath::Weights) {
                    out.path = AnimPath::Weights;
                    if (values.type != fastgltf::AccessorType::Scalar) {
                        continue;
                    }
                    out.sampler.values.assign(values.count, glm::vec4{0.0F});
                    fastgltf::iterateAccessorWithIndex<float>(asset_, values, [&](float v, size_t i) {
                        out.sampler.values[i] = {v, 0.0F, 0.0F, 0.0F};
                    });
                } else if (channel.path == AnimationPath::Translation || channel.path == AnimationPath::Scale) {
                    out.path = channel.path == AnimationPath::Translation ? AnimPath::Translation : AnimPath::Scale;
                    if (values.type != fastgltf::AccessorType::Vec3) {
                        continue;
                    }
                    out.sampler.values.assign(values.count, glm::vec4{0.0F});
                    fastgltf::iterateAccessorWithIndex<glm::vec3>(
                        asset_, values, [&](const glm::vec3& v, size_t i) { out.sampler.values[i] = {v, 0.0F}; });
                } else {
                    continue;
                }
                if (!out.sampler.values.empty()) {
                    anim.duration = std::max(anim.duration, out.sampler.times.empty() ? 0.0F : out.sampler.times.back());
                    anim.channels.push_back(std::move(out));
                }
            }
            if (!anim.channels.empty()) {
                scene_.animations.push_back(std::move(anim));
            }
        }
    }

    static constexpr uint32_t kUnset = 0xFFFFFFFFU;
    static constexpr uint32_t kSkipped = 0xFFFFFFFEU;

    auto visit(size_t nodeIndex, const glm::mat4& parent, size_t depth) -> std::expected<void, std::string> {
        if (nodeIndex >= asset_.nodes.size()) {
            return std::unexpected(std::format("node index {} out of range", nodeIndex));
        }
        if (depth > kMaxNodeDepth) {
            return std::unexpected("node hierarchy too deep (cycle?)");
        }
        if (++visited_ > visitLimit_) {
            if (!visitLimitHit_) {
                visitLimitHit_ = true;
                std::println(stderr,
                             "gltf: node traversal exceeded {} visits ({} nodes; shared children blow up the "
                             "hierarchy?); the rest of the scene is dropped",
                             visitLimit_, asset_.nodes.size());
            }
            return {};
        }
        const fastgltf::Node& node = asset_.nodes[nodeIndex];
        const glm::mat4 world = parent * toGlm(fastgltf::getLocalTransformMatrix(node));

        if (node.meshIndex) {
            if (*node.meshIndex >= asset_.meshes.size()) {
                return std::unexpected(std::format("mesh index {} out of range", *node.meshIndex));
            }
            const auto& mesh = asset_.meshes[*node.meshIndex];
            const int32_t skin = node.skinIndex ? static_cast<int32_t>(*node.skinIndex) : kNoSkin;
            for (size_t p = 0; p < mesh.primitives.size(); ++p) {
                const uint32_t group = meshGroup(*node.meshIndex, p, skin);
                if (group != kSkipped) {
                    scene_.entities.push_back(
                        {.world = world, .meshGroupIndex = group, .nodeIndex = static_cast<uint32_t>(nodeIndex), .skinIndex = skin});
                }
            }
        }
        if (node.lightIndex && *node.lightIndex < asset_.lights.size()) {
            CpuLight light = convertLight(asset_.lights[*node.lightIndex], world);
            light.nodeIndex = static_cast<uint32_t>(nodeIndex);
            scene_.lights.push_back(light);
        }
        for (const size_t child : node.children) {
            if (visitLimitHit_) {
                break;
            }
            if (auto r = visit(child, world, depth + 1); !r) {
                return r;
            }
        }
        return {};
    }

    static auto convertLight(const fastgltf::Light& l, const glm::mat4& world) -> CpuLight {
        CpuLight out;
        switch (l.type) {
            case fastgltf::LightType::Directional:
                out.type = CpuLight::Type::Directional;
                break;
            case fastgltf::LightType::Spot:
                out.type = CpuLight::Type::Spot;
                break;
            case fastgltf::LightType::Point:
                out.type = CpuLight::Type::Point;
                break;
        }
        out.color = {l.color[0], l.color[1], l.color[2]};
        out.intensity = l.intensity;
        out.range = l.range.value_or(0.0F);
        out.innerConeAngle = l.innerConeAngle.value_or(0.0F);
        out.outerConeAngle = l.outerConeAngle.value_or(0.785398163F);
        out.position = glm::vec3{world[3]};
        const glm::vec3 dir = glm::mat3{world} * glm::vec3{0.0F, 0.0F, -1.0F};
        out.direction = glm::length(dir) > 1e-20F ? glm::normalize(dir) : glm::vec3{0.0F, 0.0F, -1.0F};
        return out;
    }

    auto meshGroup(size_t meshIndex, size_t primIndex, int32_t skinIndex) -> uint32_t {
        const auto key = std::make_tuple(meshIndex, primIndex, skinIndex);
        if (const auto it = meshGroupMap_.find(key); it != meshGroupMap_.end()) {
            return it->second;
        }
        auto group = buildGroup(asset_.meshes[meshIndex].primitives[primIndex]);
        if (!group) {
            std::println(stderr, "gltf: mesh {} primitive {}: {}", meshIndex, primIndex, group.error());
            ++skippedPrimitives_;
            meshGroupMap_[key] = kSkipped;
            return kSkipped;
        }
        if (skinIndex >= 0 && !group->mesh.joints.empty()) {
            group->skinIndex = skinIndex;
        } else {
            group->mesh.joints.clear();
            group->mesh.weights.clear();
            group->mesh.joints2.clear();
            group->mesh.weights2.clear();
            group->skinIndex = kNoSkin;
        }
        group->name = asset_.meshes[meshIndex].name;
        for (const auto w : asset_.meshes[meshIndex].weights) {
            group->morphWeights.push_back(static_cast<float>(w));
        }
        const uint32_t slot = static_cast<uint32_t>(scene_.meshGroups.size());
        meshGroupMap_[key] = slot;
        scene_.meshGroups.push_back(std::move(*group));
        return slot;
    }

    template <typename T>
    auto readAccessor(size_t accessorIndex, fastgltf::AccessorType expected, std::vector<T>& out)
        -> std::expected<void, std::string> {
        if (accessorIndex >= asset_.accessors.size()) {
            return std::unexpected(std::format("accessor {} out of range", accessorIndex));
        }
        const fastgltf::Accessor& accessor = asset_.accessors[accessorIndex];
        if (accessor.type != expected) {
            return std::unexpected(std::format("accessor {} has the wrong element type", accessorIndex));
        }
        out.resize(accessor.count);
        fastgltf::copyFromAccessor<T>(asset_, accessor, out.data());
        return {};
    }

    auto buildGroup(const fastgltf::Primitive& prim) -> std::expected<CpuMeshGroup, std::string> {
        using fastgltf::PrimitiveType;
        if (prim.type != PrimitiveType::Triangles && prim.type != PrimitiveType::TriangleStrip &&
            prim.type != PrimitiveType::TriangleFan) {
            return std::unexpected("not a triangle primitive");
        }
        if (prim.dracoCompression) {
            return std::unexpected("Draco compressed primitives are not supported");
        }
        CpuMeshGroup group;
        MeshInput& m = group.mesh;

        const auto pos = prim.findAttribute("POSITION");
        if (pos == prim.attributes.cend()) {
            return std::unexpected("no POSITION attribute");
        }
        if (auto r = readAccessor<glm::vec3>(pos->accessorIndex, fastgltf::AccessorType::Vec3, m.positions); !r) {
            return std::unexpected(r.error());
        }
        if (m.positions.empty()) {
            return std::unexpected("no vertices");
        }

        std::vector<uint32_t> indices;
        if (prim.indicesAccessor) {
            if (auto r = readAccessor<uint32_t>(*prim.indicesAccessor, fastgltf::AccessorType::Scalar, indices); !r) {
                return std::unexpected(r.error());
            }
        } else {
            indices.resize(m.positions.size());
            for (size_t i = 0; i < indices.size(); ++i) {
                indices[i] = static_cast<uint32_t>(i);
            }
        }
        m.indices = toTriangleList(prim.type, indices);
        m.indices.resize(m.indices.size() - (m.indices.size() % 3));
        if (m.indices.empty()) {
            return std::unexpected("no triangles");
        }
        if (std::ranges::any_of(m.indices, [&](uint32_t i) { return i >= m.positions.size(); })) {
            return std::unexpected("index out of range");
        }

        if (const auto nrm = prim.findAttribute("NORMAL"); nrm != prim.attributes.cend()) {
            if (auto r = readAccessor<glm::vec3>(nrm->accessorIndex, fastgltf::AccessorType::Vec3, m.normals); !r) {
                return std::unexpected(r.error());
            }
            if (m.normals.size() != m.positions.size()) {
                return std::unexpected("NORMAL count differs from POSITION count");
            }
            for (auto& n : m.normals) {  // renormalise: keeps the "unit length" invariant for sloppy exporters
                const float len = glm::length(n);
                n = (len > 1e-20F && std::isfinite(len)) ? n / len : glm::vec3{0.0F, 0.0F, 1.0F};
            }
        } else {
            generateNormals(m);
        }

        if (const auto uv = prim.findAttribute("TEXCOORD_0"); uv != prim.attributes.cend()) {
            if (auto r = readAccessor<glm::vec2>(uv->accessorIndex, fastgltf::AccessorType::Vec2, m.uvs); !r) {
                return std::unexpected(r.error());
            }
            if (m.uvs.size() != m.positions.size()) {
                return std::unexpected("TEXCOORD_0 count differs from POSITION count");
            }
        } else {
            m.uvs.assign(m.positions.size(), glm::vec2{0.0F});
        }

        if (const auto col = prim.findAttribute("COLOR_0"); col != prim.attributes.cend()) {
            if (col->accessorIndex >= asset_.accessors.size()) {
                return std::unexpected("COLOR_0 accessor out of range");
            }
            const fastgltf::Accessor& colorAccessor = asset_.accessors[col->accessorIndex];
            if (colorAccessor.count != m.positions.size()) {
                return std::unexpected("COLOR_0 count differs from POSITION count");
            }
            m.colors.assign(colorAccessor.count, float4{1.0F});
            if (colorAccessor.type == fastgltf::AccessorType::Vec4) {
                fastgltf::iterateAccessorWithIndex<glm::vec4>(
                    asset_, colorAccessor, [&](const glm::vec4& v, size_t i) { m.colors[i] = float4{v.x, v.y, v.z, v.w}; });
            } else if (colorAccessor.type == fastgltf::AccessorType::Vec3) {
                fastgltf::iterateAccessorWithIndex<glm::vec3>(
                    asset_, colorAccessor, [&](const glm::vec3& v, size_t i) { m.colors[i] = float4{v.x, v.y, v.z, 1.0F}; });
            }
        }

        const auto readSkinSet = [&](const char* jointName, const char* weightName, std::vector<uint4>& jointsOut,
                                     std::vector<float4>& weightsOut) -> bool {
            const auto jnt = prim.findAttribute(jointName);
            const auto wgt = prim.findAttribute(weightName);
            if (jnt == prim.attributes.cend() || wgt == prim.attributes.cend()) {
                return false;
            }
            if (jnt->accessorIndex >= asset_.accessors.size() || wgt->accessorIndex >= asset_.accessors.size()) {
                return false;
            }
            const fastgltf::Accessor& jointAccessor = asset_.accessors[jnt->accessorIndex];
            const fastgltf::Accessor& weightAccessor = asset_.accessors[wgt->accessorIndex];
            if (jointAccessor.type != fastgltf::AccessorType::Vec4 ||
                weightAccessor.type != fastgltf::AccessorType::Vec4 ||
                jointAccessor.count != m.positions.size() || weightAccessor.count != m.positions.size()) {
                return false;
            }
            jointsOut.assign(jointAccessor.count, uint4{0U});
            fastgltf::iterateAccessorWithIndex<uint4>(asset_, jointAccessor,
                                                     [&](const uint4& v, size_t i) { jointsOut[i] = v; });
            weightsOut.assign(weightAccessor.count, float4{0.0F});
            fastgltf::iterateAccessorWithIndex<float4>(asset_, weightAccessor,
                                                       [&](const float4& v, size_t i) { weightsOut[i] = v; });
            return true;
        };
        if (readSkinSet("JOINTS_0", "WEIGHTS_0", m.joints, m.weights)) {
            (void)readSkinSet("JOINTS_1", "WEIGHTS_1", m.joints2, m.weights2);
            if (m.joints2.empty()) {
                m.joints2.assign(m.joints.size(), uint4{0U});
                m.weights2.assign(m.weights.size(), float4{0.0F});
            }
            for (size_t v = 0; v < m.weights.size(); ++v) {
                const float sum = m.weights[v].x + m.weights[v].y + m.weights[v].z + m.weights[v].w +
                                  m.weights2[v].x + m.weights2[v].y + m.weights2[v].z + m.weights2[v].w;
                if (sum > 1e-12F && std::isfinite(sum)) {
                    m.weights[v] /= sum;
                    m.weights2[v] /= sum;
                }
            }
        }

        for (size_t t = 0; t < prim.targets.size(); ++t) {
            std::vector<float3> morphPos;
            std::vector<float3> morphNrm;
            bool ok = true;
            if (const auto attr = prim.findTargetAttribute(t, "POSITION");
                attr != prim.targets[t].cend()) {
                if (attr->accessorIndex >= asset_.accessors.size()) {
                    ok = false;
                } else {
                    const fastgltf::Accessor& acc = asset_.accessors[attr->accessorIndex];
                    if (acc.type != fastgltf::AccessorType::Vec3 || acc.count != m.positions.size()) {
                        ok = false;
                    } else {
                        morphPos.assign(acc.count, float3{0.0F});
                        fastgltf::iterateAccessorWithIndex<glm::vec3>(asset_, acc, [&](const glm::vec3& v, size_t i) {
                            morphPos[i] = v;
                        });
                    }
                }
            }
            if (const auto attr = prim.findTargetAttribute(t, "NORMAL");
                attr != prim.targets[t].cend()) {
                if (attr->accessorIndex >= asset_.accessors.size()) {
                    ok = false;
                } else {
                    const fastgltf::Accessor& acc = asset_.accessors[attr->accessorIndex];
                    if (acc.type != fastgltf::AccessorType::Vec3 || acc.count != m.positions.size()) {
                        ok = false;
                    } else {
                        morphNrm.assign(acc.count, float3{0.0F});
                        fastgltf::iterateAccessorWithIndex<glm::vec3>(asset_, acc, [&](const glm::vec3& v, size_t i) {
                            morphNrm[i] = v;
                        });
                    }
                }
            }
            if (ok && !morphPos.empty()) {
                if (morphNrm.empty()) {
                    morphNrm.assign(morphPos.size(), float3{0.0F});
                }
                m.morphPositions.push_back(std::move(morphPos));
                m.morphNormals.push_back(std::move(morphNrm));
            }
        }

        group.materialIndex = prim.materialIndex ? material(*prim.materialIndex) : 0;
        return group;
    }

    auto material(size_t gltfIndex) -> uint32_t {
        if (gltfIndex >= asset_.materials.size()) {
            std::println(stderr, "gltf: material index {} out of range, using the default material", gltfIndex);
            return 0;
        }
        uint32_t& slot = materialMap_[gltfIndex];
        if (slot != kUnset) {
            return slot;
        }
        const fastgltf::Material& src = asset_.materials[gltfIndex];
        CpuMaterial out;
        out.name = src.name;
        const auto& pbr = src.pbrData;
        out.baseColor = {pbr.baseColorFactor[0], pbr.baseColorFactor[1], pbr.baseColorFactor[2],
                         pbr.baseColorFactor[3]};
        out.metalness = pbr.metallicFactor;
        out.roughness = pbr.roughnessFactor;
        out.alphaCutoff = src.alphaCutoff;
        const float strength = src.emissiveStrength;
        out.emissive = glm::vec3{src.emissiveFactor[0], src.emissiveFactor[1], src.emissiveFactor[2]} * strength;
        if (pbr.baseColorTexture) {
            out.diffuseTex = texture(*pbr.baseColorTexture, true);
        }
        if (pbr.metallicRoughnessTexture) {
            out.roughnessMetalnessTex = texture(*pbr.metallicRoughnessTexture, false);
        }
        if (src.normalTexture) {
            out.normalTex = texture(*src.normalTexture, false);
            out.normalScale = static_cast<float>(src.normalTexture->scale);
        }
        if (src.emissiveTexture) {
            out.emissiveTex = texture(*src.emissiveTexture, true);
        }
        const fastgltf::TextureInfo* const infos[] = {
            pbr.baseColorTexture ? &*pbr.baseColorTexture : nullptr,
            src.normalTexture ? &*src.normalTexture : nullptr,
            pbr.metallicRoughnessTexture ? &*pbr.metallicRoughnessTexture : nullptr,
            src.emissiveTexture ? &*src.emissiveTexture : nullptr,
            src.transmission && src.transmission->transmissionTexture ? &*src.transmission->transmissionTexture
                                                                      : nullptr,
            src.volume && src.volume->thicknessTexture ? &*src.volume->thicknessTexture : nullptr,
            src.clearcoat && src.clearcoat->clearcoatTexture ? &*src.clearcoat->clearcoatTexture : nullptr,
            src.clearcoat && src.clearcoat->clearcoatRoughnessTexture
                ? &*src.clearcoat->clearcoatRoughnessTexture
                : nullptr,
            src.clearcoat && src.clearcoat->clearcoatNormalTexture ? &*src.clearcoat->clearcoatNormalTexture
                                                                   : nullptr,
            src.specular && src.specular->specularTexture ? &*src.specular->specularTexture : nullptr,
            src.specular && src.specular->specularColorTexture ? &*src.specular->specularColorTexture : nullptr,
        };
        for (const fastgltf::TextureInfo* info : infos) {
            if (info != nullptr) {
                if (const auto kind = samplerKindOf(*info)) {
                    out.samplerKind = *kind;
                    break;
                }
            }
        }
        if (src.unlit && !unlitLogged_) {
            unlitLogged_ = true;
            std::println(stderr, "gltf: KHR_materials_unlit is not supported; unlit materials are shaded normally");
        }
        MaterialAlphaMode alpha = MaterialAlphaMode::Opaque;
        if (src.alphaMode == fastgltf::AlphaMode::Mask) {
            out.flags |= kMaterialFlagAlphaDiscard;
            alpha = MaterialAlphaMode::Mask;
        } else if (src.alphaMode == fastgltf::AlphaMode::Blend) {
            out.flags |= kMaterialFlagBlend;
            alpha = MaterialAlphaMode::Blend;
        }
        out.ior = static_cast<float>(src.ior);
        if (src.transmission) {
            out.transmission = static_cast<float>(src.transmission->transmissionFactor);
            if (src.transmission->transmissionTexture) {
                out.transmissionTex = texture(*src.transmission->transmissionTexture, false);
            }
        }
        if (src.specular) {
            out.specularFactor = static_cast<float>(src.specular->specularFactor);
            out.specularColor = glm::vec3{src.specular->specularColorFactor[0],
                                          src.specular->specularColorFactor[1],
                                          src.specular->specularColorFactor[2]};
            if (src.specular->specularTexture) {
                out.specularTex = texture(*src.specular->specularTexture, false);
            }
            if (src.specular->specularColorTexture) {
                out.specularColorTex = texture(*src.specular->specularColorTexture, true);
            }
        }
        if (src.clearcoat) {
            out.clearcoat = static_cast<float>(src.clearcoat->clearcoatFactor);
            out.clearcoatRoughness = static_cast<float>(src.clearcoat->clearcoatRoughnessFactor);
            if (src.clearcoat->clearcoatTexture) {
                out.clearcoatTex = texture(*src.clearcoat->clearcoatTexture, false);
            }
            if (src.clearcoat->clearcoatRoughnessTexture) {
                out.clearcoatRoughnessTex = texture(*src.clearcoat->clearcoatRoughnessTexture, false);
            }
            if (src.clearcoat->clearcoatNormalTexture) {
                out.clearcoatNormalTex = texture(*src.clearcoat->clearcoatNormalTexture, false);
                out.clearcoatNormalScale = static_cast<float>(src.clearcoat->clearcoatNormalTexture->scale);
            }
        }
        if (src.volume) {
            out.volumeThickness = static_cast<float>(src.volume->thicknessFactor);
            const float attenuation = static_cast<float>(src.volume->attenuationDistance);
            out.attenuationDistance = std::isfinite(attenuation) && attenuation > 0.0F ? attenuation : 0.0F;
            out.attenuationColor = glm::vec3{src.volume->attenuationColor[0], src.volume->attenuationColor[1],
                                             src.volume->attenuationColor[2]};
            if (src.volume->thicknessTexture) {
                out.thicknessTex = texture(*src.volume->thicknessTexture, false);
            }
        }
        const MaterialClassification cls = classifyMaterial(alpha, out.transmission, out.volumeThickness);
        out.blendMode = cls.blendMode;
        out.materialClass = cls.materialClass;
        if (src.doubleSided) {
            out.flags |= kMaterialFlagDoubleSided;
        }
        if (src.alphaMode != fastgltf::AlphaMode::Opaque) {
            out.opacityTex = out.diffuseTex;  // alpha channel of the base color texture
        }
        slot = static_cast<uint32_t>(scene_.materials.size());
        scene_.materials.push_back(std::move(out));
        return slot;
    }

    auto samplerKindOf(const fastgltf::TextureInfo& info) const -> std::optional<SamplerKind> {
        if (info.textureIndex >= asset_.textures.size()) {
            return std::nullopt;
        }
        const auto& tex = asset_.textures[info.textureIndex];
        if (!tex.samplerIndex || *tex.samplerIndex >= asset_.samplers.size()) {
            return std::nullopt;
        }
        const auto& sampler = asset_.samplers[*tex.samplerIndex];
        using fastgltf::Wrap;
        if (sampler.wrapS == Wrap::ClampToEdge && sampler.wrapT == Wrap::ClampToEdge) {
            return SamplerKind::Clamp;
        }
        if (sampler.wrapS == Wrap::MirroredRepeat || sampler.wrapT == Wrap::MirroredRepeat) {
            return SamplerKind::Mirror;
        }
        return SamplerKind::Repeat;
    }

    // Returns the CpuScene texture index (0 when the texture cannot be used).
    auto texture(const fastgltf::TextureInfo& info, bool srgb) -> uint32_t {
        if (info.transform || info.texCoordIndex != 0) {
            textureTransformIgnored_ = true;
        }
        if (info.textureIndex >= asset_.textures.size()) {
            return 0;
        }
        const auto& tex = asset_.textures[info.textureIndex];
        if (!tex.imageIndex || *tex.imageIndex >= asset_.images.size()) {
            return 0;
        }
        const size_t image = *tex.imageIndex;
        const auto key = std::make_pair(image, srgb);
        auto it = textureMap_.find(key);
        if (it == textureMap_.end()) {
            CpuTexture t = locateImage(asset_.images[image]);
            t.srgb = srgb;
            if (!t.valid) {
                std::println(stderr, "gltf: image {} ('{}') has no usable data; using the white fallback", image,
                             asset_.images[image].name);
            }
            it = textureMap_.emplace(key, static_cast<uint32_t>(scene_.textures.size())).first;
            scene_.textures.push_back(std::move(t));
        }
        return scene_.textures[it->second].valid ? it->second : 0;
    }

    auto locateImage(const fastgltf::Image& image) -> CpuTexture {
        CpuTexture t;
        std::visit(fastgltf::visitor{
                       [&](const fastgltf::sources::URI& uri) {
                           if (!uri.uri->isLocalPath()) {
                               return;
                           }
                           std::filesystem::path p = uri.uri->fspath();
                           if (p.is_relative()) {
                               p = baseDir_ / p;
                           }
                           std::error_code ec;
                           if (std::filesystem::is_regular_file(p, ec)) {
                               t.path = std::move(p);
                               t.valid = true;
                           }
                       },
                       [&](const fastgltf::sources::Array& a) {
                           t.embedded.assign(a.bytes.begin(), a.bytes.end());
                           t.valid = !t.embedded.empty();
                       },
                       [&](const fastgltf::sources::BufferView& view) {
                           if (view.bufferViewIndex >= asset_.bufferViews.size()) {
                               return;
                           }
                           const auto& bv = asset_.bufferViews[view.bufferViewIndex];
                           if (bv.bufferIndex >= asset_.buffers.size()) {
                               return;
                           }
                           const auto* array =
                               std::get_if<fastgltf::sources::Array>(&asset_.buffers[bv.bufferIndex].data);
                           if (array == nullptr || bv.byteOffset + bv.byteLength > array->bytes.size()) {
                               return;
                           }
                           const auto* begin = array->bytes.data() + bv.byteOffset;
                           t.embedded.assign(begin, begin + bv.byteLength);
                           t.valid = !t.embedded.empty();
                       },
                       [](const auto&) {},
                   },
                   image.data);
        return t;
    }

    const fastgltf::Asset& asset_;
    std::filesystem::path baseDir_;
    CpuScene scene_;
    std::vector<uint32_t> materialMap_;
    std::map<std::tuple<size_t, size_t, int32_t>, uint32_t> meshGroupMap_;
    std::map<std::pair<size_t, bool>, uint32_t> textureMap_;
    size_t skippedPrimitives_ = 0;
    bool textureTransformIgnored_ = false;
    bool unlitLogged_ = false;
    size_t visited_ = 0;
    size_t visitLimit_ = 0;
    bool visitLimitHit_ = false;
};

constexpr fastgltf::Extensions kExtensions =
    fastgltf::Extensions::KHR_lights_punctual | fastgltf::Extensions::KHR_materials_emissive_strength |
    fastgltf::Extensions::KHR_texture_transform | fastgltf::Extensions::KHR_mesh_quantization |
    fastgltf::Extensions::KHR_materials_unlit | fastgltf::Extensions::KHR_materials_transmission |
    fastgltf::Extensions::KHR_materials_volume | fastgltf::Extensions::KHR_materials_ior |
    fastgltf::Extensions::KHR_materials_specular | fastgltf::Extensions::KHR_materials_clearcoat;

auto convert(fastgltf::Parser& parser, fastgltf::GltfDataGetter& data, const std::filesystem::path& baseDir)
    -> std::expected<CpuScene, std::string> {
    constexpr auto options = fastgltf::Options::LoadExternalBuffers | fastgltf::Options::DecomposeNodeMatrices;
    auto asset = parser.loadGltf(data, baseDir, options,
                                 fastgltf::Category::OnlyRenderable | fastgltf::Category::Animations |
                                     fastgltf::Category::Skins);
    if (asset.error() != fastgltf::Error::None) {
        return std::unexpected(describe(asset.error()));
    }
    if (const auto err = fastgltf::validate(asset.get()); err != fastgltf::Error::None) {
        return std::unexpected("invalid glTF: " + describe(err));
    }
    return Converter{asset.get(), baseDir}.run();
}

}  // namespace

auto loadGltf(const std::filesystem::path& requested) -> std::expected<CpuScene, std::string> {
    std::error_code ec;
    const std::filesystem::path path = std::filesystem::canonical(requested, ec);
    if (ec || !std::filesystem::is_regular_file(path, ec)) {
        return std::unexpected(std::format("cannot open '{}'", requested.string()));
    }
    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None) {
        return std::unexpected(std::format("cannot read '{}': {}", path.string(), describe(data.error())));
    }
    fastgltf::Parser parser{kExtensions};
    return convert(parser, data.get(), path.parent_path());
}

auto loadGltfFromMemory(std::span<const std::byte> data, const std::filesystem::path& baseDir)
    -> std::expected<CpuScene, std::string> {
    if (data.empty()) {
        return std::unexpected("empty input");
    }
    auto buffer = fastgltf::GltfDataBuffer::FromBytes(data.data(), data.size());
    if (buffer.error() != fastgltf::Error::None) {
        return std::unexpected(describe(buffer.error()));
    }
    fastgltf::Parser parser{kExtensions};
    return convert(parser, buffer.get(), baseDir);
}

auto toGpuLights(const std::span<const CpuLight> src, const uint32_t extraFlags) -> std::vector<GpuLight> {
    std::vector<GpuLight> out;
    out.reserve(src.size());
    for (const CpuLight& l : src) {
        if (l.type == CpuLight::Type::Directional) {
            std::println(stderr, "lights: skipping a directional light (the sun is the dedicated directional)");
            continue;
        }
        if (l.intensity <= 0.0F || (l.color.r <= 0.0F && l.color.g <= 0.0F && l.color.b <= 0.0F)) {
            continue;
        }
        GpuLight g{};
        g.position = l.position;
        g.color = l.color;
        g.intensity = l.intensity;
        g.radius = l.range;
        g.direction = l.direction;
        g.inner_cos = std::cos(l.innerConeAngle);
        g.outer_cos = std::cos(l.outerConeAngle);
        g.flags = extraFlags | (l.type == CpuLight::Type::Spot ? LIGHT_TYPE_SPOT : 0U) |
                  (l.range > 0.0F ? LIGHT_FLAG_WINDOWED : 0U);
        out.push_back(g);
    }
    return out;
}
