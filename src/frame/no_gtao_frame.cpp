#include "frame/frame.hpp"

#include "settings.hpp"
#include "view.hpp"

namespace frame {

void noGtaoFrame(GraphBuilder& builder, View& view, Scene& scene, const RenderSettings& settings) {
    RenderSettings withoutAo = settings;
    withoutAo.noAo = true;
    defaultFrame(builder, view, scene, withoutAo);
}

}  // namespace frame
