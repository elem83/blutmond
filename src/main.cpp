#include <chrono>

#include "app.hpp"
#include "frame/frame.hpp"
#include "frame/introspection.hpp"
#include "frame/registry.hpp"
#include "frame/settings_kinds.hpp"
#include "scene/bc_cook.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/scene_merge.hpp"
#include "settings.hpp"
#include "view.hpp"

#include <fstream>
#include <iostream>
#include <print>
#include <span>
#include <string>

namespace {

auto runDryRun(const RenderSettings& settings) -> int {
    const auto resolved = frame::resolveFrameId(settings.frameId, settings.scene);
    if (!resolved) {
        std::println(stderr, "error: {}", resolved.error());
        return 2;
    }
    const frame::FrameBuilder builder = frame::findFrame(*resolved);
    if (builder == nullptr) {
        std::println(stderr, "error: unknown frame builder '{}'", *resolved);
        return 2;
    }
    const VkExtent2D extent{.width = settings.size ? (*settings.size)[0] : 960U,
                            .height = settings.size ? (*settings.size)[1] : 540U};
    const frame::SceneFrameCaps caps{.hasTlas = false, .hasScene = !settings.scene.empty(), .hasLights = false};
    SceneRuntime scene(frame::CreateMode::Declare, caps);
    scene.configureFrame(settings, extent, nullptr);
    View view(frame::CreateMode::Declare, settings, extent);

    rg::RenderGraph graph;
    frame::FrameRuntime runtime;
    runtime.frameIndex = 0;
    runtime.tooling.targetFormat = VK_FORMAT_B8G8R8A8_SRGB;
    runtime.tooling.targetExtent = extent;
    runtime.tooling.targetPresent = true;
    runtime.tooling.targetFinalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    frame::FrameBlackboard blackboard;
    blackboard.setFallbacks(&view.fallbacks());
    frame::GraphBuilder graphBuilder(graph, blackboard, runtime, extent);
    builder(graphBuilder, view, scene, settings);

    const auto compiled = graph.compile();
    if (!compiled) {
        std::println(stderr, "error: frame compile failed: {}", compiled.error());
        return 1;
    }
    if (settings.frameDump) {
        const frame::FrameKey key{*resolved, frame::structuralHash(*resolved, caps, settings), extent.width,
                                  extent.height};
        if (settings.frameDumpPath.empty()) {
            frame::writeFrameDescription(*compiled, key, *resolved, std::cout, &view.resources(), &scene.resources());
        } else {
            std::ofstream out(settings.frameDumpPath);
            if (!out) {
                std::println(stderr, "error: cannot write frame dump '{}'", settings.frameDumpPath);
                return 1;
            }
            frame::writeFrameDescription(*compiled, key, *resolved, out, &view.resources(), &scene.resources());
            out.close();
            if (!out) {
                std::println(stderr, "error: cannot write frame dump '{}'", settings.frameDumpPath);
                return 1;
            }
        }
    }
    return 0;
}

}  // namespace

auto runBcCook(const RenderSettings& settings) -> int {
    const auto exists = [](const std::string& path) { return std::filesystem::exists(path); };
    const std::vector<std::string> paths =
        gatherScenePaths(settings.scene, settings.sceneAdds, settings.sponzaAddons, exists);
    if (paths.empty()) {
        std::println(stderr, "bc-cook: no scene to cook (pass --scene <path>)");
        return 2;
    }
    const scene::CookStats stats =
        scene::cookTextures(paths, settings.maxTextureSize, settings.textureCacheDir, /*pruneDays=*/30);
    std::println("bc-cook: {} encoded, {} skipped, {} failed, {} pruned, {:.1f}s, cache '{}'", stats.encoded,
                 stats.skipped, stats.failed, stats.pruned, stats.seconds, settings.textureCacheDir.string());
    return stats.failed == 0 ? 0 : 1;
}

auto main(int argc, char** argv) -> int {
    const auto args = std::span<const char* const>{argv + 1, static_cast<size_t>(argc > 0 ? argc - 1 : 0)};
    auto opts = parseRenderSettings(args);
    if (!opts) {
        std::println(stderr, "error: {}", opts.error());
        return 2;
    }
    if (opts->dryRun) {
        return runDryRun(*opts);
    }
    if (opts->bcCook) {
        return runBcCook(*opts);
    }
    App app{std::move(*opts)};
    return app.run();
}
