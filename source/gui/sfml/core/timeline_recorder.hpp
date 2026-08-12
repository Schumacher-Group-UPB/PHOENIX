#pragma once

#ifdef SFML_RENDER

#include <cstdint>
#include <string>
#include "system/change_timeline.hpp"

namespace PHOENIX {
class Solver;
}

namespace PHOENIX::Gui {

class TimelineRecorder {
   public:
    // Reference to the backend-owned ChangeTimeline (SystemParameters::timeline)
    // so --timeline replay, GUI display, and recording all share one instance.
    explicit TimelineRecorder( ChangeTimeline& tl ) : timeline( tl ) {}

    bool recording = false;

    ChangeTimeline& timeline;

    void toggleRecording() { recording = !recording; }

    void record( EventCategory cat, const std::string& key, const std::string& value,
                 uint64_t iter, Type::real t, uint64_t seed = 0 ) {
        if ( !recording ) return;
        timeline.record( cat, key, value, iter, t, seed );
    }
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
