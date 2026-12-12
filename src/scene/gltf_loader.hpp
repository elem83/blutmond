#pragma once
#include <cstddef>
#include <cstdint>

#include "scene/meshlets.hpp"
#include "shared/lights.inl"
#include "shared/scene.inl"

#include <expected>
#include <filesystem>
#include <glm/glm.hpp>
#include <span>
#include <string>
#include <vector>

// Same bits as MATERIAL_FLAG_* in shared/scene.inl.
constexpr uint32_t kMaterialFlagAlphaDiscard = MATERIAL_FLAG_ALPHA_DISCARD;
constexpr uint32_t kMaterialFlagDoubleSided = MATERIAL_FLAG_DOUBLE_SIDED;
constexpr uint32_t kMaterialFlagBlend = MATERIAL_FLAG_BLEND;

struct CpuTexture {
    std::filesystem::path path;       // external file (empty when embedded or for the placeholder)
    std::vector<std::byte> embedded;  // encoded file bytes (data: URI / GLB buffer view)
    bool srgb = false;                // base color: decoded into an *_SRGB format
    bool valid = false;
};

enum class SamplerKind : uint8_t { Repeat = 0, Clamp = 1, Mirror = 2 };

struct CpuMaterial {
    uint32_t diffuseTex = 0;  // indices into CpuScene::textures, 0 = white
    uint32_t opacityTex = 0;
    uint32_t normalTex = 0;
    uint32_t roughnessMetalnessTex = 0;
    uint32_t emissiveTex = 0;  // sRGB
    SamplerKind samplerKind = SamplerKind::Repeat;
    float alphaCutoff = 0.5F;
    float normalScale = 1.0F;  // glTF normalTexture.scale
    glm::vec4 baseColor{1.0F};
    glm::vec3 emissive{0.0F};
    float roughness = 1.0F;
    float metalness = 0.0F;
    uint32_t flags = 0;  // kMaterialFlag*
    float transmission = 0.0F;
    float ior = 1.5F;
    float specularFactor = 1.0F;
    glm::vec3 specularColor{1.0F};
    float clearcoat = 0.0F;
    float clearcoatRoughness = 0.0F;
    float volumeThickness = 0.0F;
    float attenuationDistance = 0.0F;
    glm::vec3 attenuationColor{1.0F};
    uint32_t blendMode = BLEND_MODE_OPAQUE;       // raw, before TransparencyMode
    uint32_t materialClass = MATERIAL_CLASS_OPAQUE;  // raw, before TransparencyMode
    uint32_t transmissionTex = 0;
    uint32_t thicknessTex = 0;
    uint32_t clearcoatTex = 0;
    uint32_t clearcoatRoughnessTex = 0;
    uint32_t clearcoatNormalTex = 0;
    float clearcoatNormalScale = 1.0F;
    uint32_t specularTex = 0;
    uint32_t specularColorTex = 0;
    std::string name;
};

inline constexpr uint32_t kNoNode = 0xFFFFFFFFU;
inline constexpr int32_t kNoSkin = -1;

struct CpuNode {
    glm::vec3 translation{0.0F};
    glm::vec4 rotation{0.0F, 0.0F, 0.0F, 1.0F};
    glm::vec3 scale{1.0F};
    int32_t parent = -1;
    std::vector<uint32_t> children;
    std::vector<float> weights;
};

struct CpuSkin {
    std::vector<uint32_t> joints;
    std::vector<glm::mat4> inverseBindMatrices;
};

enum class AnimPath : uint8_t { Translation, Rotation, Scale, Weights };

enum class AnimInterp : uint8_t { Step, Linear, CubicSpline };

struct CpuSampler {
    std::vector<float> times;
    std::vector<glm::vec4> values;
    AnimInterp interpolation = AnimInterp::Linear;
};

struct CpuChannel {
    uint32_t node = kNoNode;
    AnimPath path = AnimPath::Translation;
    CpuSampler sampler;
};

struct CpuAnimation {
    std::string name;
    float duration = 0.0F;
    std::vector<CpuChannel> channels;
};

// One glTF primitive (a triangle list with one material). Becomes one LOD chain.
struct CpuMeshGroup {
    MeshInput mesh;
    uint32_t materialIndex = 0;
    int32_t skinIndex = kNoSkin;
    std::vector<float> morphWeights;
    std::string name;
};

struct CpuEntity {
    glm::mat4 world{1.0F};
    uint32_t meshGroupIndex = 0;
    uint32_t nodeIndex = kNoNode;
    int32_t skinIndex = kNoSkin;
};

struct CpuLight {
    enum class Type : uint8_t { Directional, Point, Spot };
    Type type = Type::Point;
    glm::vec3 color{1.0F};
    float intensity = 1.0F;  // glTF units: candela (point/spot), lux (directional)
    float range = 0.0F;      // 0 = infinite
    glm::vec3 position{0.0F};
    glm::vec3 direction{0.0F, 0.0F, -1.0F};
    float innerConeAngle = 0.0F;
    float outerConeAngle = 0.0F;
    uint32_t nodeIndex = kNoNode;
};

struct CpuScene {
    std::vector<CpuMeshGroup> meshGroups;
    std::vector<CpuMaterial> materials;
    std::vector<CpuTexture> textures;
    std::vector<CpuEntity> entities;
    std::vector<CpuLight> lights;
    std::vector<CpuNode> nodes;
    std::vector<CpuSkin> skins;
    std::vector<CpuAnimation> animations;
};

auto loadGltf(const std::filesystem::path& path) -> std::expected<CpuScene, std::string>;
// `baseDir` resolves relative buffer / image uris.
auto loadGltfFromMemory(std::span<const std::byte> data, const std::filesystem::path& baseDir)
    -> std::expected<CpuScene, std::string>;

auto toGpuLights(std::span<const CpuLight> src, uint32_t extraFlags = 0) -> std::vector<GpuLight>;
