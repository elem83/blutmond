#include "frame/frame.hpp"
#include "render/debug_view.hpp"

#include "settings.hpp"
#include "view.hpp"

namespace frame {

void menuFrame(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings) {
    RenderSettings minimal = settings;
    minimal.taa = false;
    minimal.noAo = true;
    minimal.noShadows = true;
    minimal.noGi = true;
    minimal.noBloom = true;
    minimal.debugView = 0;

    const DebugViewSettings saved = view.debugView();
    view.debugView().view = DEBUG_VIEW_FINAL;
    defaultFrame(builder, view, scene, minimal);
    view.debugView() = saved;
}

}  // namespace frame
