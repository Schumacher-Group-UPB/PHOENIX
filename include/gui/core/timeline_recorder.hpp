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

/**
 * @brief Writes recorded change events into the backend-owned ChangeTimeline.
 */
class TimelineRecorder {
   public:
    /**
     * @brief Constructs an unattached recorder; call attach() before use.
     *
     * Points at the backend-owned ChangeTimeline (SystemParameters::timeline), so
     * --timeline replay, GUI display and recording share one instance. A pointer
     * rather than a reference because the recorder is constructed before the
     * session's timeline exists.
     */
    TimelineRecorder() = default;

    /**
     * @brief Construct a recorder already bound to @p tl.
     * @param[in,out] tl [ChangeTimeline&] TODO
     */
    explicit TimelineRecorder( ChangeTimeline& tl ) : timeline( &tl ) {}

    bool recording = false; ///< whether record() actually writes.

    ChangeTimeline* timeline = nullptr; ///< the timeline written to; null until attached.

    /**
     * @brief Bind the timeline to write to.
     * @param[in,out] tl [ChangeTimeline&] TODO
     */
    void attach( ChangeTimeline& tl ) { timeline = &tl; }

    /**
     * @brief Whether a timeline has been attached.
     * @return [bool] TODO
     */
    bool attached() const { return timeline != nullptr; }

    bool          gesture_active_ = false; ///< True while coalescing a drag/typed edit.
    std::string   gesture_key_;            ///< Key of the gesture's event.
    EventCategory gesture_cat_ = EventCategory::Parameter; ///< Category of the gesture.

    /**
     * @brief Non-copyable: aliasing one recorder's state would silently split the
     * recording flag from the timeline it writes to.
     */
    TimelineRecorder( const TimelineRecorder& ) = delete;
    /**
     * @brief Non-copyable: aliasing one recorder's state would silently split the
     * recording flag from the timeline it writes to.
     * @return [TimelineRecorder&] TODO
     */
    TimelineRecorder& operator=( const TimelineRecorder& ) = delete;
    /**
     * @brief Non-copyable: aliasing one recorder's state would silently split the
     * recording flag from the timeline it writes to.
     */
    TimelineRecorder( TimelineRecorder&& ) = delete;
    /**
     * @brief Non-copyable: aliasing one recorder's state would silently split the
     * recording flag from the timeline it writes to.
     * @return [TimelineRecorder&] TODO
     */
    TimelineRecorder& operator=( TimelineRecorder&& ) = delete;
    /**
     * @brief Defaulted destructor.
     */
    ~TimelineRecorder() = default;

    /**
     * @brief Flip recording on/off.
     */
    void toggleRecording() { recording = !recording; }

    /**
     * @brief Records one change event into the timeline.
     *
     * Always appends a new event, for discrete edits such as envelope apply,
     * snapshot or Apply Now. For a continuous edit (a slider drag or typed field)
     * use beginOrContinueGesture()/endGesture() so one gesture yields one event.
     * Live-recorded events were already applied to the running system, so they are
     * marked applied immediately: replay skips them and the Done column shows a
     * tick. resetReplay() clears the flag so a Reset re-applies them.
     * @param[in] cat [EventCategory] TODO
     * @param[in] key [const std::string&] TODO
     * @param[in] value [const std::string&] TODO
     * @param[in] iter [uint64_t] Simulation iteration at which the change was made.
     * @param[in] t [Type::real] Simulation time at which the change was made.
     * @param[in] seed [uint64_t] RNG seed for stochastic events, 0 when unused.
     */
    void record( EventCategory cat, const std::string& key, const std::string& value,
                 uint64_t iter, Type::real t, uint64_t seed = 0 ) {
        gesture_active_ = false;
        if ( !recording || !timeline ) return;
        timeline->record( cat, key, value, iter, t, seed, true );
    }

    /**
     * @brief Records a continuous edit (drag or typed field), coalescing the whole
     *        gesture into one event.
     *
     * The first call appends an event; later calls of the same (category, key)
     * while the gesture is held overwrite that event in place, so a slider dragged
     * across hundreds of frames leaves exactly one entry. Call endGesture() when
     * the widget is released or the field committed.
     * @param[in] cat [EventCategory] TODO
     * @param[in] key [const std::string&] TODO
     * @param[in] value [const std::string&] TODO
     * @param[in] iter [uint64_t] TODO
     * @param[in] t [Type::real] TODO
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
            timeline->record( cat, key, value, iter, t, 0, true );
        }
        gesture_active_ = true;
        gesture_key_    = key;
        gesture_cat_    = cat;
    }

    /**
     * @brief End an in-progress gesture for @p key (no-op when it does not match).
     * @param[in] key [const std::string&] TODO
     */
    void endGesture( const std::string& key ) {
        if ( gesture_active_ && gesture_key_ == key ) gesture_active_ = false;
    }
    /**
     * @brief End whichever gesture is in progress.
     */
    void endAnyGesture() { gesture_active_ = false; }
    /**
     * @brief True while a continuous edit gesture is being coalesced.
     * @return [bool] TODO
     */
    bool gestureActive() const { return gesture_active_; }
};

}

#endif
