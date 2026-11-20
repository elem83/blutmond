#pragma once
#include "frame/cache.hpp"
#include "gfx/graph.hpp"

#include <iosfwd>
#include <string_view>

namespace frame {

class FrameResources;

void writeFrameDescription(const rg::CompiledGraph& graph, const FrameKey& key, std::string_view builderId,
                           std::ostream& out);

void writeFrameDescription(const rg::CompiledGraph& graph, const FrameKey& key, std::string_view builderId,
                           std::ostream& out, const FrameResources* view, const FrameResources* scene);

}  // namespace frame
