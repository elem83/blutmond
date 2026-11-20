#include "frame/introspection.hpp"

#include "frame/resources.hpp"

#include <ostream>
#include <string>
#include <string_view>

namespace frame {

namespace {

auto kindName(const rg::ResourceKind kind) -> std::string_view {
    switch (kind) {
        case rg::ResourceKind::Texture:
            return "texture";
        case rg::ResourceKind::Buffer:
            return "buffer";
        case rg::ResourceKind::AccelerationStructure:
            return "acceleration-structure";
    }
    return "unknown";
}

auto modeName(const rg::UsageMode mode) -> std::string_view {
    switch (mode) {
        case rg::UsageMode::Read:
            return "read";
        case rg::UsageMode::Write:
            return "write";
        case rg::UsageMode::ReadWrite:
            return "readwrite";
    }
    return "unknown";
}

auto resourceName(const rg::CompiledGraph& graph, const uint32_t id) -> std::string {
    for (const rg::CompiledResource& resource : graph.resources()) {
        if (resource.id == id) {
            return resource.name.empty() ? "#" + std::to_string(id) : resource.name;
        }
    }
    return "<missing>";
}

}  // namespace

void writeFrameDescription(const rg::CompiledGraph& graph, const FrameKey& key, const std::string_view builderId,
                           std::ostream& out) {
    writeFrameDescription(graph, key, builderId, out, nullptr, nullptr);
}

void writeFrameDescription(const rg::CompiledGraph& graph, const FrameKey& key, const std::string_view builderId,
                           std::ostream& out, const FrameResources* view, const FrameResources* scene) {
    const rg::GraphStats& stats = graph.stats();
    out << "frame " << builderId << "\n";
    out << "key " << frameKeyString(key) << "\n";
    out << "extent " << graph.referenceExtent().width << "x" << graph.referenceExtent().height << "\n";
    out << "passes " << stats.passesExecuted << "/" << stats.passesDeclared << " culled " << stats.passesCulled
        << "\n";
    out << "transient summed=" << stats.transientBytesSummed << " peak=" << stats.transientBytesPeak
        << " saved=" << stats.transientBytesSaved << "\n";
    out << "resources " << graph.resources().size() << " imported=" << stats.importedResources
        << " transient=" << stats.transientResources << "\n";

    out << "resource-states\n";
    for (const rg::CompiledResource& resource : graph.resources()) {
        if (!resource.used) {
            continue;
        }
        out << "  " << kindName(resource.kind) << " \"" << (resource.name.empty() ? "<unnamed>" : resource.name)
            << "\" " << (resource.imported ? "imported" : "transient")
            << " final-layout=" << static_cast<uint32_t>(resource.finalState.layout)
            << " final-written=" << (resource.finalState.written ? 1 : 0) << "\n";
    }

    out << "culled-passes\n";
    for (const std::string& name : graph.culledPasses()) {
        out << "  \"" << name << "\"\n";
    }

    out << "ordered-passes\n";
    for (size_t i = 0; i < graph.passes().size(); ++i) {
        const rg::CompiledPass& pass = graph.passes()[i];
        out << "  pass " << i << " \"" << pass.name << "\" deps=";
        for (size_t d = 0; d < pass.dependencies.size(); ++d) {
            if (d != 0) {
                out << ",";
            }
            out << pass.dependencies[d];
        }
        out << "\n";
        for (const rg::TextureUse& use : pass.textures) {
            out << "    texture \"" << resourceName(graph, use.handle.id) << "\" " << modeName(use.mode) << "\n";
        }
        for (const rg::BufferUse& use : pass.buffers) {
            out << "    buffer \"" << resourceName(graph, use.handle.id) << "\" " << modeName(use.mode) << "\n";
        }
        for (const rg::AccelerationStructureUse& use : pass.accelerationStructures) {
            out << "    acceleration-structure \"" << resourceName(graph, use.handle.id) << "\" "
                << modeName(use.mode) << "\n";
        }
    }

    if (view == nullptr) {
        out << "ownership view unregistered\n";
    } else {
        view->writeOwnership(out);
    }
    if (scene == nullptr) {
        out << "ownership scene unregistered\n";
    } else {
        scene->writeOwnership(out);
    }
}

}  // namespace frame
