#pragma once
#include <string_view>

namespace frame::view_keys {

struct TaaHistory {
    static constexpr std::string_view name = "taa.history";
};

// Depth ping-pong (current/previous depth), swapped every frame, no validity.
struct DepthParity {
    static constexpr std::string_view name = "depth.parity";
};

// Reflection history (two RGBA16F slots at the reflection working resolution).
struct ReflectionHistory {
    static constexpr std::string_view name = "reflection.history";
};

struct AoHistory {
    static constexpr std::string_view name = "ao.history";
};

struct VolumetricScatter {
    static constexpr std::string_view name = "volumetric.scatter";
};

struct VolumetricIntegrated {
    static constexpr std::string_view name = "volumetric.integrated";
};

struct Hiz {
    static constexpr std::string_view name = "hiz";
};

// HiZ write counter: ring of kFramesInFlight buffers.
struct HizCounter {
    static constexpr std::string_view name = "hiz.counter";
};

struct CullWork {
    static constexpr std::string_view name = "cull.work";
};
struct CullMeshlets {
    static constexpr std::string_view name = "cull.meshlets";
};
struct CullBits {
    static constexpr std::string_view name = "cull.bits";
};
struct CullCommands {
    static constexpr std::string_view name = "cull.commands";
};
struct CullStats {
    static constexpr std::string_view name = "cull.stats";
};

struct ExposureHistogram {
    static constexpr std::string_view name = "exposure.histogram";
};
// Exposure previous/current state buffers, swapped by frame parity.
struct ExposureState {
    static constexpr std::string_view name = "exposure.state";
};

inline constexpr TaaHistory kTaaHistory{};
inline constexpr DepthParity kDepthParity{};
inline constexpr ReflectionHistory kReflectionHistory{};
inline constexpr AoHistory kAoHistory{};
inline constexpr VolumetricScatter kVolumetricScatter{};
inline constexpr VolumetricIntegrated kVolumetricIntegrated{};

struct TransparentDraws {
    static constexpr std::string_view name = "transparent.draws";
};

inline constexpr TransparentDraws kTransparentDraws{};
inline constexpr Hiz kHiz{};
inline constexpr HizCounter kHizCounter{};
inline constexpr CullWork kCullWork{};
inline constexpr CullMeshlets kCullMeshlets{};
inline constexpr CullBits kCullBits{};
inline constexpr CullCommands kCullCommands{};
inline constexpr CullStats kCullStats{};
inline constexpr ExposureHistogram kExposureHistogram{};
inline constexpr ExposureState kExposureState{};

}  // namespace frame::view_keys
