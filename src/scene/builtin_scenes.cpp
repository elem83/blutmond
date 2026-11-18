#include "builtin_scenes.hpp"

#include <cmath>

#include <array>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

auto gridMesh(uint32_t n, float width, float height) -> MeshInput {
    MeshInput m;
    for (uint32_t j = 0; j <= n; ++j) {
        for (uint32_t i = 0; i <= n; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(n);
            const float v = static_cast<float>(j) / static_cast<float>(n);
            m.positions.push_back({(u - 0.5F) * width, (v - 0.5F) * height, 0.0F});
            m.normals.push_back({0.0F, 0.0F, 1.0F});
            m.uvs.push_back({u, 1.0F - v});
        }
    }
    for (uint32_t j = 0; j < n; ++j) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t v00 = (j * (n + 1)) + i;
            const uint32_t v10 = v00 + 1;
            const uint32_t v01 = v00 + n + 1;
            const uint32_t v11 = v01 + 1;
            m.indices.insert(m.indices.end(), {v00, v10, v11, v00, v11, v01});
        }
    }
    return m;
}

auto boxMesh() -> MeshInput {
    MeshInput m;
    const std::array<glm::vec3, 6> normals{{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
    for (const glm::vec3& n : normals) {
        const glm::vec3 helper = std::abs(n.y) > 0.5F ? glm::vec3{1, 0, 0} : glm::vec3{0, 1, 0};
        const glm::vec3 u = glm::normalize(glm::cross(helper, n));
        const glm::vec3 v = glm::cross(n, u);  // u x v = n: counter-clockwise from outside
        const auto base = static_cast<uint32_t>(m.positions.size());
        for (const glm::vec2 c : {glm::vec2{-1, -1}, glm::vec2{1, -1}, glm::vec2{1, 1}, glm::vec2{-1, 1}}) {
            m.positions.push_back((n * 0.5F) + (u * c.x * 0.5F) + (v * c.y * 0.5F));
            m.normals.push_back(n);
            m.uvs.push_back({(c.x * 0.5F) + 0.5F, (c.y * 0.5F) + 0.5F});
        }
        m.indices.insert(m.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    return m;
}

auto cornellScene() -> CpuScene {
    CpuScene scene;
    scene.textures.resize(1);  // [0] = white placeholder
    scene.materials.resize(5);
    const auto setup = [&](uint32_t i, glm::vec3 color, glm::vec3 emissive) {
        scene.materials[i].baseColor = {color, 1.0F};
        scene.materials[i].emissive = emissive;
        scene.materials[i].roughness = 0.9F;
        scene.materials[i].metalness = 0.0F;
        scene.materials[i].name = "cornell";
    };
    setup(1, {0.78F, 0.78F, 0.78F}, {0, 0, 0});             // white
    setup(2, {0.75F, 0.08F, 0.08F}, {0, 0, 0});             // red
    setup(3, {0.08F, 0.55F, 0.10F}, {0, 0, 0});             // green
    setup(4, {0.78F, 0.78F, 0.78F}, {14.0F, 12.5F, 9.5F});  // emissive panel
    const glm::vec3 x{1, 0, 0};
    const glm::vec3 y{0, 1, 0};
    const auto quad = [&](float w, float h, uint32_t material, const glm::mat4& world, const char* name) {
        scene.meshGroups.push_back({.mesh = gridMesh(1, w, h), .materialIndex = material, .name = name});
        scene.entities.push_back(
            {.world = world, .meshGroupIndex = static_cast<uint32_t>(scene.meshGroups.size() - 1)});
    };
    const float hp = glm::half_pi<float>();
    quad(4.0F, 5.0F, 1, glm::translate(glm::mat4(1.0F), {0.0F, 0.0F, -2.5F}) * glm::rotate(glm::mat4(1.0F), -hp, x),
         "floor");
    quad(4.0F, 5.0F, 1, glm::translate(glm::mat4(1.0F), {0.0F, 3.0F, -2.5F}) * glm::rotate(glm::mat4(1.0F), hp, x),
         "ceiling");
    quad(4.0F, 3.0F, 1, glm::translate(glm::mat4(1.0F), {0.0F, 1.5F, -5.0F}), "back wall");
    quad(4.0F, 3.0F, 1,
         glm::translate(glm::mat4(1.0F), {0.0F, 1.5F, 0.0F}) * glm::rotate(glm::mat4(1.0F), glm::pi<float>(), y),
         "front wall");
    quad(5.0F, 3.0F, 2, glm::translate(glm::mat4(1.0F), {-2.0F, 1.5F, -2.5F}) * glm::rotate(glm::mat4(1.0F), hp, y),
         "red wall");
    quad(5.0F, 3.0F, 3, glm::translate(glm::mat4(1.0F), {2.0F, 1.5F, -2.5F}) * glm::rotate(glm::mat4(1.0F), -hp, y),
         "green wall");
    quad(1.2F, 1.2F, 4, glm::translate(glm::mat4(1.0F), {0.0F, 2.99F, -2.5F}) * glm::rotate(glm::mat4(1.0F), hp, x),
         "light panel");
    return scene;
}

auto hallScene() -> CpuScene {
    CpuScene scene;
    scene.textures.resize(1);  // [0] = white placeholder
    scene.materials.resize(3);
    const auto setup = [&](uint32_t i, glm::vec3 color, glm::vec3 emissive) {
        scene.materials[i].baseColor = {color, 1.0F};
        scene.materials[i].emissive = emissive;
        scene.materials[i].roughness = 0.9F;
        scene.materials[i].metalness = 0.0F;
        scene.materials[i].name = "hall";
    };
    setup(1, {0.78F, 0.78F, 0.78F}, {0, 0, 0});
    setup(
        2, {0.78F, 0.78F, 0.78F},
        {56.0F, 50.0F, 38.0F});  // the emissive panel: small and bright, a LOCAL light the coarse probe cascades smear
    const glm::vec3 x{1, 0, 0};
    const glm::vec3 y{0, 1, 0};
    const float hp = glm::half_pi<float>();
    const auto quad = [&](float w, float h, uint32_t material, const glm::mat4& world, const char* name) {
        scene.meshGroups.push_back({.mesh = gridMesh(1, w, h), .materialIndex = material, .name = name});
        scene.entities.push_back(
            {.world = world, .meshGroupIndex = static_cast<uint32_t>(scene.meshGroups.size() - 1)});
    };
    const auto at = [](float px, float py, float pz) { return glm::translate(glm::mat4(1.0F), {px, py, pz}); };
    const glm::mat4 ry90 = glm::rotate(glm::mat4(1.0F), hp, y);
    const glm::mat4 ryn90 = glm::rotate(glm::mat4(1.0F), -hp, y);
    const glm::mat4 rx90 = glm::rotate(glm::mat4(1.0F), hp, x);
    const glm::mat4 rxn90 = glm::rotate(glm::mat4(1.0F), -hp, x);
    quad(60.0F, 6.0F, 1, at(30.0F, 0.0F, 0.0F) * rxn90, "floor");
    quad(60.0F, 6.0F, 1, at(30.0F, 4.0F, 0.0F) * rx90, "ceiling");
    quad(60.0F, 4.0F, 1, at(30.0F, 2.0F, -3.0F), "wall -z");
    quad(60.0F, 4.0F, 1, at(30.0F, 2.0F, 3.0F) * glm::rotate(glm::mat4(1.0F), glm::pi<float>(), y), "wall +z");
    quad(6.0F, 4.0F, 1, at(0.0F, 2.0F, 0.0F) * ry90, "end wall x = 0");
    // the end wall at x = 60 around the niche opening (z in [-1.5, 1.5], y in [0, 3]), facing -x
    quad(1.5F, 4.0F, 1, at(60.0F, 2.0F, -2.25F) * ryn90, "end wall x = 60, -z piece");
    quad(1.5F, 4.0F, 1, at(60.0F, 2.0F, 2.25F) * ryn90, "end wall x = 60, +z piece");
    quad(3.0F, 1.0F, 1, at(60.0F, 3.5F, 0.0F) * ryn90, "end wall x = 60, top piece");
    // the niche: floor, ceiling, two side walls, back wall (x = 66), 6 m deep
    quad(6.0F, 3.0F, 1, at(63.0F, 0.0F, 0.0F) * rxn90, "niche floor");
    quad(6.0F, 3.0F, 1, at(63.0F, 3.0F, 0.0F) * rx90, "niche ceiling");
    quad(6.0F, 3.0F, 1, at(63.0F, 1.5F, -1.5F), "niche side -z");
    quad(6.0F, 3.0F, 1, at(63.0F, 1.5F, 1.5F) * glm::rotate(glm::mat4(1.0F), glm::pi<float>(), y), "niche side +z");
    quad(3.0F, 3.0F, 1, at(66.0F, 1.5F, 0.0F) * ryn90, "niche back wall");
    quad(1.0F, 1.0F, 2, at(44.0F, 3.99F, 0.0F) * rx90, "light panel");
    return scene;
}

auto tintedShadowScene() -> CpuScene {
    CpuScene scene;
    scene.textures.resize(1);  // [0] = white placeholder
    scene.materials.resize(5);
    const auto setup = [&](uint32_t i, glm::vec3 color, float roughness, const char* name) {
        scene.materials[i].baseColor = {color, 1.0F};
        scene.materials[i].roughness = roughness;
        scene.materials[i].metalness = 0.0F;
        scene.materials[i].name = name;
    };
    setup(1, {0.62F, 0.62F, 0.60F}, 0.9F, "floor");
    setup(2, {0.72F, 0.72F, 0.72F}, 0.6F, "pillar");
    const auto glass = [&](uint32_t i, glm::vec3 tint, const char* name) {
        CpuMaterial& m = scene.materials[i];
        m.baseColor = {1.0F, 1.0F, 1.0F, 1.0F};
        m.roughness = 0.04F;  // clear glass: the shadow tint must not be smeared by roughness
        m.metalness = 0.0F;
        m.ior = 1.5F;
        m.transmission = 1.0F;
        m.volumeThickness = 0.05F;      // 5 cm of glass: matches the canopy slab
        m.attenuationDistance = 0.03F;  // metres at which the attenuation colour applies once
        m.attenuationColor = tint;
        m.materialClass = MATERIAL_CLASS_TRANSMISSIVE;
        m.name = name;
    };
    glass(3, {1.0F, 0.04F, 0.03F}, "red glass");   // -> ~(1, 0.002, 0.001) across 5 cm: a saturated red shadow
    glass(4, {0.03F, 0.75F, 0.85F}, "teal glass");

    const glm::vec3 x{1, 0, 0};
    const glm::vec3 y{0, 1, 0};
    const float hp = glm::half_pi<float>();
    const auto at = [](float px, float py, float pz) { return glm::translate(glm::mat4(1.0F), {px, py, pz}); };
    const auto quad = [&](float w, float h, uint32_t material, const glm::mat4& world, const char* name) {
        scene.meshGroups.push_back({.mesh = gridMesh(1, w, h), .materialIndex = material, .name = name});
        scene.entities.push_back(
            {.world = world, .meshGroupIndex = static_cast<uint32_t>(scene.meshGroups.size() - 1)});
    };
    const auto box = [&](glm::vec3 size, glm::vec3 centre, uint32_t material, const char* name) {
        scene.meshGroups.push_back({.mesh = boxMesh(), .materialIndex = material, .name = name});
        scene.entities.push_back({.world = at(centre.x, centre.y, centre.z) * glm::scale(glm::mat4(1.0F), size),
                                  .meshGroupIndex = static_cast<uint32_t>(scene.meshGroups.size() - 1)});
    };
    // gridMesh faces +Z; rotating -90 degrees about X turns +Z into +Y (floor).
    quad(24.0F, 24.0F, 1, at(0.0F, 0.0F, 0.0F) * glm::rotate(glm::mat4(1.0F), -hp, x), "floor");
    box({0.8F, 3.0F, 0.8F}, {-11.0F, 1.5F, -2.0F}, 2, "pillar -z");
    box({0.8F, 3.0F, 0.8F}, {-11.0F, 1.5F, 2.0F}, 2, "pillar +z");
    box({10.0F, 0.05F, 10.0F}, {-5.0F, 3.0F, 0.0F}, 3, "red canopy");
    box({10.0F, 0.05F, 10.0F}, {6.5F, 3.0F, 0.0F}, 4, "teal canopy");
    return scene;
}

auto tintStackScene() -> CpuScene {
    CpuScene scene;
    scene.textures.resize(1);  // [0] = white placeholder
    scene.materials.resize(7);  // [0] default, [1] floor, [2] pillar, [3..6] the four panes
    scene.materials[1].baseColor = {0.62F, 0.62F, 0.60F, 1.0F};
    scene.materials[1].roughness = 0.9F;
    scene.materials[1].metalness = 0.0F;
    scene.materials[1].name = "floor";
    scene.materials[2].baseColor = {0.72F, 0.72F, 0.72F, 1.0F};
    scene.materials[2].roughness = 0.6F;
    scene.materials[2].metalness = 0.0F;
    scene.materials[2].name = "pillar";
    const auto glass = [&](uint32_t i, glm::vec3 tint, const char* name) {
        CpuMaterial& m = scene.materials[i];
        m.baseColor = {1.0F, 1.0F, 1.0F, 1.0F};
        m.roughness = 0.04F;
        m.metalness = 0.0F;
        m.ior = 1.5F;
        m.transmission = 1.0F;
        m.volumeThickness = 0.05F;
        m.attenuationDistance = 0.2F;
        m.attenuationColor = tint;
        m.materialClass = MATERIAL_CLASS_TRANSMISSIVE;
        m.name = name;
    };
    glass(3, {1.0F, 0.03F, 0.02F}, "red pane");
    glass(4, {0.04F, 1.0F, 0.06F}, "green pane");
    glass(5, {0.05F, 0.20F, 1.0F}, "blue pane");
    glass(6, {1.0F, 0.70F, 0.03F}, "amber pane");

    const glm::vec3 x{1, 0, 0};
    const float hp = glm::half_pi<float>();
    const auto at = [](float px, float py, float pz) { return glm::translate(glm::mat4(1.0F), {px, py, pz}); };
    const auto box = [&](glm::vec3 size, glm::vec3 centre, uint32_t material, const char* name) {
        scene.meshGroups.push_back({.mesh = boxMesh(), .materialIndex = material, .name = name});
        scene.entities.push_back({.world = at(centre.x, centre.y, centre.z) * glm::scale(glm::mat4(1.0F), size),
                                  .meshGroupIndex = static_cast<uint32_t>(scene.meshGroups.size() - 1)});
    };
    scene.meshGroups.push_back(
        {.mesh = gridMesh(1, 24.0F, 24.0F), .materialIndex = 1, .name = "floor"});
    scene.entities.push_back({.world = glm::rotate(glm::mat4(1.0F), -hp, x),
                              .meshGroupIndex = static_cast<uint32_t>(scene.meshGroups.size() - 1)});
    // A pillar under the stack, so it is visible that the panes really sit above the floor.
    box({0.6F, 1.0F, 0.6F}, {3.5F, 0.5F, 1.5F}, 2, "pillar");
    static constexpr std::array<float, 4> kPaneY{2.0F, 3.5F, 5.0F, 6.5F};
    static constexpr std::array<const char*, 4> kPaneName{"red pane", "green pane", "blue pane", "amber pane"};
    for (size_t i = 0; i < kPaneY.size(); ++i) {
        box({3.0F, 0.05F, 3.0F}, {0.0F, kPaneY[i], 0.0F}, 3U + static_cast<uint32_t>(i), kPaneName[i]);
    }
    return scene;
}
