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
    // Points at the backend-owned ChangeTimeline (SystemParameters::timeline) so
    // --timeline replay, GUI display, and recording all share one instance.
    //
    // A pointer rather than a reference: the recorder is constructed before the
    // session's timeline is known to it and is rebound with attach(). Today
    // GuiApp attaches once, at construction time, and never detaches.
    TimelineRecorder() = default;
    explicit TimelineRecorder( ChangeTimeline& tl ) : timeline( &tl ) {}

    bool recording = false;

    ChangeTimeline* timeline = nullptr;

    void attach( ChangeTimeline& tl ) { timeline = &tl; }
    bool attached() const { return timeline != nullptr; }

    // Non-copyable: aliasing one recorder's state would silently split the
    // recording flag from the timeline it writes to.
    TimelineRecorder( const TimelineRecorder& ) = delete;
    TimelineRecorder& operator=( const TimelineRecorder& ) = delete;
    TimelineRecorder( TimelineRecorder&& ) = delete;
    TimelineRecorder& operator=( TimelineRecorder&& ) = delete;
    ~TimelineRecorder() = default;

    void toggleRecording() { recording = !recording; }

    void record( EventCategory cat, const std::string& key, const std::string& value,
                 uint64_t iter, Type::real t, uint64_t seed = 0 ) {
        if ( !recording || !timeline ) return;
        // Live-recorded events were ALREADY applied to the running system when
        // they were recorded (params edited, envelope applied, snapshot taken).
        // Mark applied immediately so the "Done" column shows ✓ and replay skips
        // them; resetReplay() clears the flag so they re-apply on "Reset".
        timeline->record( cat, key, value, iter, t, seed, /*applied=*/true );
    }
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
