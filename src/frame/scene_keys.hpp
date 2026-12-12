#pragma once
#include <string_view>

namespace frame::scene_keys {

struct Tlas {
    static constexpr std::string_view name = "tlas";
};
struct TlasScratch {
    static constexpr std::string_view name = "tlas.scratch";
};

// Punctual lights pool: one buffer per frame slot (ring).
struct Lights {
    static constexpr std::string_view name = "lights";
};

struct EntityTransforms {
    static constexpr std::string_view name = "scene.entity_transforms";
};
struct EntityMeshGroups {
    static constexpr std::string_view name = "scene.entity_mesh_groups";
};
struct EntityPrevTransforms {
    static constexpr std::string_view name = "scene.entity_prev_transforms";
};
struct InstanceMaterials {
    static constexpr std::string_view name = "scene.instance_materials";
};
struct InstanceFlags {
    static constexpr std::string_view name = "scene.instance_flags";
};
struct JointMatrices {
    static constexpr std::string_view name = "scene.joint_matrices";
};
struct EntitySkins {
    static constexpr std::string_view name = "scene.entity_skins";
};
struct EntityBounds {
    static constexpr std::string_view name = "scene.entity_bounds";
};
struct MorphWeights {
    static constexpr std::string_view name = "scene.morph_weights";
};
struct Instances {
    static constexpr std::string_view name = "scene.instances";
};

struct PgiIrradiance {
    static constexpr std::string_view name = "pgi.irradiance";
};
struct PgiVisibility {
    static constexpr std::string_view name = "pgi.visibility";
};
struct PgiGiHalf {
    static constexpr std::string_view name = "pgi.gi_half";
};
struct PgiProbes {
    static constexpr std::string_view name = "pgi.probes";
};
struct PgiTrace {
    static constexpr std::string_view name = "pgi.trace";
};

struct ShadowRaw {
    static constexpr std::string_view name = "shadow.raw";
};
struct ShadowFlags {
    static constexpr std::string_view name = "shadow.flags";
};
// Sun-shadow temporal history: two textures, swapped, with validity.
struct ShadowHistory {
    static constexpr std::string_view name = "shadow.history";
};
struct ShadowFilteredA {
    static constexpr std::string_view name = "shadow.filtered_a";
};
struct ShadowFilteredB {
    static constexpr std::string_view name = "shadow.filtered_b";
};
struct CsmDepth0 {
    static constexpr std::string_view name = "csm.depth0";
};
struct CsmDepth1 {
    static constexpr std::string_view name = "csm.depth1";
};
struct CsmDepth2 {
    static constexpr std::string_view name = "csm.depth2";
};
struct CsmDepth3 {
    static constexpr std::string_view name = "csm.depth3";
};
struct CsmWork {
    static constexpr std::string_view name = "csm.work";
};
struct CsmMeshlets {
    static constexpr std::string_view name = "csm.meshlets";
};
struct CsmCommands {
    static constexpr std::string_view name = "csm.commands";
};
struct CsmDataKey {
    static constexpr std::string_view name = "csm.data";
};

inline constexpr Tlas kTlas{};
inline constexpr TlasScratch kTlasScratch{};
inline constexpr Lights kLights{};
inline constexpr EntityTransforms kEntityTransforms{};
inline constexpr EntityMeshGroups kEntityMeshGroups{};
inline constexpr EntityPrevTransforms kEntityPrevTransforms{};
inline constexpr InstanceMaterials kInstanceMaterials{};
inline constexpr InstanceFlags kInstanceFlags{};
inline constexpr JointMatrices kJointMatrices{};
inline constexpr EntitySkins kEntitySkins{};
inline constexpr EntityBounds kEntityBounds{};
inline constexpr MorphWeights kMorphWeights{};
inline constexpr Instances kInstances{};
inline constexpr PgiIrradiance kPgiIrradiance{};
inline constexpr PgiVisibility kPgiVisibility{};
inline constexpr PgiGiHalf kPgiGiHalf{};
inline constexpr PgiProbes kPgiProbes{};
inline constexpr PgiTrace kPgiTrace{};
inline constexpr ShadowRaw kShadowRaw{};
inline constexpr ShadowFlags kShadowFlags{};
inline constexpr ShadowHistory kShadowHistory{};
inline constexpr ShadowFilteredA kShadowFilteredA{};
inline constexpr ShadowFilteredB kShadowFilteredB{};
inline constexpr CsmDepth0 kCsmDepth0{};
inline constexpr CsmDepth1 kCsmDepth1{};
inline constexpr CsmDepth2 kCsmDepth2{};
inline constexpr CsmDepth3 kCsmDepth3{};
inline constexpr CsmWork kCsmWork{};
inline constexpr CsmMeshlets kCsmMeshlets{};
inline constexpr CsmCommands kCsmCommands{};
inline constexpr CsmDataKey kCsmData{};

}  // namespace frame::scene_keys
