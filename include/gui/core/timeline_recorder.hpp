#pragma once

#ifdef SFML_RENDER

/**
 * @file timeline_recorder.hpp
 * @brief Writes GUI-driven change events into the run's ChangeTimeline.
 */

#include <cstdint>
#include <string>
#include "system/change_timeline.hpp"

namespace PHOENIX {
class Solver;
}

namespace PHOENIX::Gui {

/** @brief Writes recorded change events into the backend-owned ChangeTimeline. */
class TimelineRecorder {
   public:
    /**
     * @brief Construct an unattached recorder; call attach() before use.
     *
     * Points at the backend-owned ChangeTimeline (SystemParameters::timeline) so
     * --timeline replay, GUI display, and recording all share one instance. A
     * pointer rather than a reference because the recorder is constructed before
     * the session's timeline is known to it; GuiApp attaches once at
     * construction time and never detaches.
     */
    TimelineRecorder() = default;

    /** @brief Construct a recorder already bound to @p tl. */
    explicit TimelineRecorder( ChangeTimeline& tl ) : timeline( &tl ) {}

    bool recording = false; ///< whether record() actually writes.

    ChangeTimeline* timeline = nullptr; ///< the timeline written to; null until attached.

    /** @brief Bind the timeline to write to. */
    void attach( ChangeTimeline& tl ) { timeline = &tl; }

    /** @brief Whether a timeline has been attached. */
    bool attached() const { return timeline != nullptr; }

    /**
     * @brief Non-copyable: aliasing one recorder's state would silently split the
     * recording flag from the timeline it writes to.
     */
    TimelineRecorder( const TimelineRecorder& ) = delete;
    TimelineRecorder& operator=( const TimelineRecorder& ) = delete;
    TimelineRecorder( TimelineRecorder&& ) = delete;
    TimelineRecorder& operator=( TimelineRecorder&& ) = delete;
    /** @brief Defaulted destructor. */
    ~TimelineRecorder() = default;

    /** @brief Flip recording on/off. */
    void toggleRecording() { recording = !recording; }

    /**
     * @brief Record one change event into the timeline.
     * @param cat   event category.
     * @param key   the changed parameter/key.
     * @param value the new value as text.
     * @param iter  simulation iteration at which the change was made.
     * @param t     simulation time at which the change was made.
     * @param seed  RNG seed for stochastic events (0 when unused).
     */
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
