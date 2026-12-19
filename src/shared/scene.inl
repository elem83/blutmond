#pragma once
// Shared scene manifests (C++ and Slang). Layout rules: see the top of types.inl (scalar layout).
#include "geometry.inl"

#ifdef __SLANG__
static const uint MAX_MESHES = 160000;
static const uint MAX_MATERIALS = 65536;
static const uint MAX_ENTITIES = 1u << 20;
static const uint MATERIAL_FLAG_ALPHA_DISCARD = 1u;
static const uint MATERIAL_FLAG_DOUBLE_SIDED = 2u;
static const uint MATERIAL_FLAG_BLEND = 4u;
static const uint BLEND_MODE_OPAQUE = 0u;
static const uint BLEND_MODE_MASKED = 1u;
static const uint BLEND_MODE_ALPHA = 2u;
static const uint BLEND_MODE_ADDITIVE = 3u;
static const uint BLEND_MODE_PREMULTIPLIED = 4u;
static const uint BLEND_MODE_MULTIPLY = 5u;
// GPUMaterial::material_class. Load-time routing rule.
static const uint MATERIAL_CLASS_OPAQUE = 0u;
static const uint MATERIAL_CLASS_MASKED = 1u;
static const uint MATERIAL_CLASS_TRANSMISSIVE = 2u;
static const uint MATERIAL_CLASS_BLENDED = 3u;
static const uint RT_MASK_OPAQUE = 1u;
static const uint RT_MASK_TRANSMISSIVE = 2u;
static const uint RT_MASK_SHADOW = 4u;
static const uint INVALID_SKIN = 0xFFFFFFFFu;
#else
constexpr uint MAX_MESHES = 160000;  // GPUMesh slots: mesh_index = mesh_group * MAX_LODS + lod
constexpr uint MAX_MATERIALS = 65536;
constexpr uint MAX_ENTITIES = 1u << 20;
constexpr uint MATERIAL_FLAG_ALPHA_DISCARD = 1u;
constexpr uint MATERIAL_FLAG_DOUBLE_SIDED = 2u;
constexpr uint MATERIAL_FLAG_BLEND = 4u;
constexpr uint BLEND_MODE_OPAQUE = 0u;
constexpr uint BLEND_MODE_MASKED = 1u;
constexpr uint BLEND_MODE_ALPHA = 2u;
constexpr uint BLEND_MODE_ADDITIVE = 3u;
constexpr uint BLEND_MODE_PREMULTIPLIED = 4u;
constexpr uint BLEND_MODE_MULTIPLY = 5u;
constexpr uint MATERIAL_CLASS_OPAQUE = 0u;
constexpr uint MATERIAL_CLASS_MASKED = 1u;
constexpr uint MATERIAL_CLASS_TRANSMISSIVE = 2u;
constexpr uint MATERIAL_CLASS_BLENDED = 3u;
constexpr uint RT_MASK_OPAQUE = 1u;
constexpr uint RT_MASK_TRANSMISSIVE = 2u;
constexpr uint RT_MASK_SHADOW = 4u;
constexpr uint INVALID_SKIN = 0xFFFFFFFFU;
#endif

struct GPUMaterial {
    uint diffuse_tex;
    uint opacity_tex;
    uint normal_tex;
    uint roughness_metalness_tex;
    float4 base_color;
    float3 emissive;  // emissiveFactor * KHR_materials_emissive_strength
    float roughness;
    float metalness;
    uint flags;  // MATERIAL_FLAG_*: bit0 alpha_discard, bit1 double_sided, bit2 blend
    float alpha_cutoff;
    uint emissive_tex;
    uint sampler_index;
    float normal_scale;

    float transmission;            // 0       KHR_materials_transmission.transmissionFactor
    float ior;                     // 1.5     KHR_materials_ior.ior
    float specular_factor;         // 1.0     KHR_materials_specular.specularFactor
    float3 specular_color;         // (1,1,1) KHR_materials_specular.specularColorFactor
    float clearcoat;               // 0       KHR_materials_clearcoat.clearcoatFactor
    float clearcoat_roughness;     // 0       KHR_materials_clearcoat.clearcoatRoughnessFactor
    float volume_thickness;        // 0       KHR_materials_volume.thicknessFactor (0 = thin-walled)
    float attenuation_distance;    // 0       KHR_materials_volume.attenuationDistance (inf -> 0)
    float3 attenuation_color;      // (1,1,1) KHR_materials_volume.attenuationColor
    uint blend_mode;               // BLEND_MODE_*
    uint material_class;           // MATERIAL_CLASS_*
    uint flags2;                   // reserved (texture-presence hints)
    uint transmission_tex;         // 0       R = transmission factor
    uint thickness_tex;            // 0       G = thickness factor
    uint clearcoat_tex;            // 0       R = clearcoat factor
    uint clearcoat_roughness_tex;  // 0       G = clearcoat roughness
    uint clearcoat_normal_tex;     // 0       RGB tangent-space clearcoat normal
    float clearcoat_normal_scale;  // 1       KHR_materials_clearcoat.clearcoatNormalTexture.scale
    uint specular_tex;             // 0       A = specular weight
    uint specular_color_tex;       // 0       RGB = specular colour
    uint pad_;
};

#ifndef __SLANG__
// The neutral material used for empty scenes and by the loader before the new fields are filled in.
inline auto defaultGPUMaterial() -> GPUMaterial {
    GPUMaterial m{};
    m.base_color = float4{1.0F};
    m.emissive = float3{0.0F};
    m.roughness = 1.0F;
    m.metalness = 0.0F;
    m.alpha_cutoff = 0.5F;
    m.normal_scale = 1.0F;
    m.ior = 1.5F;
    m.specular_factor = 1.0F;
    m.specular_color = float3{1.0F};
    m.attenuation_color = float3{1.0F};
    m.clearcoat_normal_scale = 1.0F;
    m.blend_mode = BLEND_MODE_OPAQUE;
    m.material_class = MATERIAL_CLASS_OPAQUE;
    return m;
}
#endif

struct RtInstance {
    uint mesh_index;    // GPUMesh index = mesh group * MAX_LODS
    uint entity_index;
    uint material_index;
    uint reserved;
};

struct GPUScenePointers {
    BM_REF(GPUMesh) meshes;
    BM_REF(GPUMaterial) materials;
    BM_REF(Transform3x4) entity_transforms;
    BM_REF(uint) entity_mesh_groups;
    BM_REF(uint) mesh_group_lod_counts;
    BM_REF(Transform3x4) entity_prev_transforms;
    BM_REF(uint) instance_flags;
    BM_REF(Transform3x4) joint_matrices;
    BM_REF(uint) entity_skins;
    uint material_count;
    uint joint_stride;
    BM_REF(float4) entity_bounds;
    BM_REF(float) morph_weights;
    uint morph_stride;
    BM_REF(uint) entity_skin_offsets;
    BM_REF(uint) material_shader;
};

#ifdef __SLANG__
uint bmMaterialRow(GPUScenePointers scene, uint row) {
    return row < max(1u, scene.material_count) ? row : 0u;
}
#endif

#ifndef __SLANG__
#include <cstddef>

static_assert(offsetof(GPUMaterial, diffuse_tex) == 0);
static_assert(offsetof(GPUMaterial, opacity_tex) == 4);
static_assert(offsetof(GPUMaterial, normal_tex) == 8);
static_assert(offsetof(GPUMaterial, roughness_metalness_tex) == 12);
static_assert(offsetof(GPUMaterial, base_color) == 16);
static_assert(offsetof(GPUMaterial, emissive) == 32);
static_assert(offsetof(GPUMaterial, roughness) == 44);
static_assert(offsetof(GPUMaterial, metalness) == 48);
static_assert(offsetof(GPUMaterial, flags) == 52);
static_assert(offsetof(GPUMaterial, alpha_cutoff) == 56);
static_assert(offsetof(GPUMaterial, emissive_tex) == 60);
static_assert(offsetof(GPUMaterial, sampler_index) == 64);
static_assert(offsetof(GPUMaterial, normal_scale) == 68);
static_assert(offsetof(GPUMaterial, transmission) == 72);
static_assert(offsetof(GPUMaterial, ior) == 76);
static_assert(offsetof(GPUMaterial, specular_factor) == 80);
static_assert(offsetof(GPUMaterial, specular_color) == 84);
static_assert(offsetof(GPUMaterial, clearcoat) == 96);
static_assert(offsetof(GPUMaterial, clearcoat_roughness) == 100);
static_assert(offsetof(GPUMaterial, volume_thickness) == 104);
static_assert(offsetof(GPUMaterial, attenuation_distance) == 108);
static_assert(offsetof(GPUMaterial, attenuation_color) == 112);
static_assert(offsetof(GPUMaterial, blend_mode) == 124);
static_assert(offsetof(GPUMaterial, material_class) == 128);
static_assert(offsetof(GPUMaterial, flags2) == 132);
static_assert(offsetof(GPUMaterial, transmission_tex) == 136);
static_assert(offsetof(GPUMaterial, thickness_tex) == 140);
static_assert(offsetof(GPUMaterial, clearcoat_tex) == 144);
static_assert(offsetof(GPUMaterial, clearcoat_roughness_tex) == 148);
static_assert(offsetof(GPUMaterial, clearcoat_normal_tex) == 152);
static_assert(offsetof(GPUMaterial, clearcoat_normal_scale) == 156);
static_assert(offsetof(GPUMaterial, specular_tex) == 160);
static_assert(offsetof(GPUMaterial, specular_color_tex) == 164);
static_assert(offsetof(GPUMaterial, pad_) == 168);
static_assert(sizeof(GPUMaterial) == 172 && alignof(GPUMaterial) == 4);

static_assert(offsetof(GPUScenePointers, meshes) == 0);
static_assert(offsetof(GPUScenePointers, materials) == 8);
static_assert(offsetof(GPUScenePointers, entity_transforms) == 16);
static_assert(offsetof(GPUScenePointers, entity_mesh_groups) == 24);
static_assert(offsetof(GPUScenePointers, mesh_group_lod_counts) == 32);
static_assert(offsetof(GPUScenePointers, entity_prev_transforms) == 40);
static_assert(offsetof(GPUScenePointers, instance_flags) == 48);
static_assert(offsetof(GPUScenePointers, joint_matrices) == 56);
static_assert(offsetof(GPUScenePointers, entity_skins) == 64);
static_assert(offsetof(GPUScenePointers, material_count) == 72);
static_assert(offsetof(GPUScenePointers, joint_stride) == 76);
static_assert(offsetof(GPUScenePointers, entity_bounds) == 80);
static_assert(offsetof(GPUScenePointers, morph_weights) == 88);
static_assert(offsetof(GPUScenePointers, morph_stride) == 96);
static_assert(offsetof(GPUScenePointers, entity_skin_offsets) == 100);
static_assert(offsetof(GPUScenePointers, material_shader) == 108);
static_assert(offsetof(RtInstance, mesh_index) == 0);
static_assert(offsetof(RtInstance, entity_index) == 4);
static_assert(offsetof(RtInstance, material_index) == 8);
static_assert(offsetof(RtInstance, reserved) == 12);
static_assert(sizeof(RtInstance) == 16 && alignof(RtInstance) == 4);
static_assert(sizeof(GPUScenePointers) == 116 && alignof(GPUScenePointers) == 4);
#endif
