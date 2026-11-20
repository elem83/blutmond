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

inline constexpr Tlas kTlas{};
inline constexpr TlasScratch kTlasScratch{};
inline constexpr Lights kLights{};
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

}  // namespace frame::scene_keys
