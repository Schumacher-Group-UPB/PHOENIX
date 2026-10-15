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

    /** @brief In-progress continuous-edit gesture (see beginOrContinueGesture). */
    bool          gesture_active_ = false; ///< True while coalescing a drag/typed edit.
    std::string   gesture_key_;            ///< Key of the gesture's event.
    EventCategory gesture_cat_ = EventCategory::Parameter; ///< Category of the gesture.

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
     *
     * Always appends a new event (discrete edits: envelope apply, snapshot,
     * Apply Now). For a continuous edit (a slider drag or typed field) use
     * beginOrContinueGesture()/endGesture() so one gesture yields one event.
     */
    void record( EventCategory cat, const std::string& key, const std::string& value,
                 uint64_t iter, Type::real t, uint64_t seed = 0 ) {
        gesture_active_ = false;
        if ( !recording || !timeline ) return;
        // Live-recorded events were ALREADY applied to the running system when
        // they were recorded (params edited, envelope applied, snapshot taken).
        // Mark applied immediately so the "Done" column shows ✓ and replay skips
        // them; resetReplay() clears the flag so they re-apply on "Reset".
        timeline->record( cat, key, value, iter, t, seed, /*applied=*/true );
    }

    /**
     * @brief Record a continuous edit (drag / typed field), coalescing the whole
     *        gesture into ONE event.
     *
     * The first call of a gesture appends an event; later calls of the same
     * (category, key) while the gesture is still held overwrite that event in
     * place, so a slider dragged across hundreds of frames leaves exactly one
     * entry. Call endGesture() when the widget is released / the field committed.
     */
    void beginOrContinueGesture( EventCategory cat, const std::string& key, const std::string& value,
                                 uint64_t iter, Type::real t ) {
        if ( !recording || !timeline ) return;
        if ( gesture_active_ && gesture_key_ == key && gesture_cat_ == cat && !timeline->events.empty() ) {
            TimelineEvent& back = timeline->events.back();
            back.iteration = iter;
            back.sim_time  = t;
            back.value     = value;
            back.applied   = true;
        } else {
            timeline->record( cat, key, value, iter, t, /*seed=*/0, /*applied=*/true );
        }
        gesture_active_ = true;
        gesture_key_    = key;
        gesture_cat_    = cat;
    }

    /** @brief End an in-progress gesture for @p key (no-op when it does not match). */
    void endGesture( const std::string& key ) {
        if ( gesture_active_ && gesture_key_ == key ) gesture_active_ = false;
    }
    /** @brief End whichever gesture is in progress. */
    void endAnyGesture() { gesture_active_ = false; }
    /** @brief True while a continuous edit gesture is being coalesced. */
    bool gestureActive() const { return gesture_active_; }
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
