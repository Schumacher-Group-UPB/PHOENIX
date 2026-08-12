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

    // Non-copyable/non-movable: holds a reference to the backend timeline.
    TimelineRecorder( const TimelineRecorder& ) = delete;
    TimelineRecorder& operator=( const TimelineRecorder& ) = delete;
    TimelineRecorder( TimelineRecorder&& ) = delete;
    TimelineRecorder& operator=( TimelineRecorder&& ) = delete;
    ~TimelineRecorder() = default;

    void toggleRecording() { recording = !recording; }

    void record( EventCategory cat, const std::string& key, const std::string& value,
                 uint64_t iter, Type::real t, uint64_t seed = 0 ) {
        if ( !recording ) return;
        // Live-recorded events were ALREADY applied to the running system when
        // they were recorded (params edited, envelope applied, snapshot taken).
        // Mark applied immediately so the "Done" column shows ✓ and replay skips
        // them; resetReplay() clears the flag so they re-apply on "Reset".
        timeline.record( cat, key, value, iter, t, seed, /*applied=*/true );
    }
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
