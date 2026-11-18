#pragma once
#include <array>
#include <optional>
#include <string>
#include <string_view>

inline constexpr float kDefaultExposureCompEv = -0.3F;

struct Shot {
    std::string_view name;
    std::array<float, 3> position;
    float yawDeg;    // forward.xz = (cos yaw, sin yaw): 0 looks down +X, 90 down +Z
    float pitchDeg;  // positive looks up
    float sunElevationDeg;
    float sunAzimuthDeg;  // direction of the sun in the XZ plane from +X towards +Z (180: the sun is at -X, behind a
                          // camera looking down -X)
};

inline constexpr std::array<Shot, 4> kShots{{
    {"hero1", {-12.0F, 1.7F, 0.3F}, -6.0F, 4.0F, 45.0F, 15.0F},  // down the nave through the first arch, sun-lit floor
                                                                 // patch and pillar edges
    {"hero2", {-4.0F, 1.7F, -0.5F}, 0.0F, 55.0F, 45.0F, 15.0F},  // up at the sky between the gallery arches
    {"hero3", {8.0F, 1.7F, 0.0F}, 180.0F, 6.0F, 45.0F, 15.0F},   // down the nave to the far end, sun from behind-right
    {"hero4", {-12.5F, 1.7F, 1.5F}, -40.0F, -18.0F, 45.0F, 15.0F},  // down at the sun-lit floor and the shadow edges of
                                                                    // the pillars
}};

inline auto findShot(std::string_view name) -> std::optional<Shot> {
    for (const Shot& s : kShots) {
        if (s.name == name) {
            return s;
        }
    }
    return std::nullopt;
}

// "hero1, hero2, ..." for the error message.
inline auto shotNames() -> std::string {
    std::string out;
    for (const Shot& s : kShots) {
        out += (out.empty() ? "" : ", ");
        out += s.name;
    }
    return out;
}

// Fills every NOT yet set value from the shot (explicit command line values win).
inline void applyShot(const Shot& shot, std::optional<std::array<float, 3>>& position, std::optional<float>& yawDeg,
                      std::optional<float>& pitchDeg, std::optional<float>& sunElevationDeg,
                      std::optional<float>& sunAzimuthDeg) {
    if (!position) {
        position = shot.position;
    }
    if (!yawDeg) {
        yawDeg = shot.yawDeg;
    }
    if (!pitchDeg) {
        pitchDeg = shot.pitchDeg;
    }
    if (!sunElevationDeg) {
        sunElevationDeg = shot.sunElevationDeg;
    }
    if (!sunAzimuthDeg) {
        sunAzimuthDeg = shot.sunAzimuthDeg;
    }
}
