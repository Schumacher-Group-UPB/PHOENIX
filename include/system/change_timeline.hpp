#pragma once

/**
 * @file change_timeline.hpp
 * @brief The change-recording timeline used for `--timeline` playback/recording.
 */

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include "core/types.hpp"

namespace PHOENIX {

class SystemParameters;

/** @brief What kind of change a timeline event records. */
enum class EventCategory {
    Parameter,  ///< A scalar parameter change.
    Envelope,   ///< An envelope change.
    Snapshot,   ///< A state snapshot.
    ManualEdit, ///< A manual edit.
};

/** @brief One recorded change event and its position in the run. */
struct TimelineEvent {
    uint64_t          iteration = 0; ///< Iteration the event fires at.
    Type::real        sim_time  = 0; ///< Simulation time the event fires at.
    EventCategory     category  = EventCategory::Parameter; ///< Kind of change.
    std::string       key;           ///< Parameter/envelope key.
    std::string       value;         ///< New value.
    std::uint64_t     rng_seed = 0;  ///< RNG seed at the event.
    bool              applied  = false; ///< Set by the backend when the event fires.
};

/**
 * @brief An ordered list of change events with a replay cursor.
 *
 * The event list and metadata are plain data; the cursor and the applied flags
 * track playback progress. `peek()` returns a copy so a caller never holds a
 * reference into the owning vector.
 */
class ChangeTimeline {
   public:
    /** @brief Run metadata captured alongside the events. */
    struct Metadata {
        std::string phoenix_version; ///< PHOENIX version that recorded the timeline.
        std::string precision;       ///< Device precision ceiling.
        std::string iterator_name;   ///< Iterator in use.
        int         N_c = 0;         ///< Grid columns.
        int         N_r = 0;         ///< Grid rows.
        Type::real  L_x = 0;         ///< System size in x.
        Type::real  L_y = 0;         ///< System size in y.
        Type::real  dt  = 0;         ///< Timestep.
        Type::real  t_max = 0;       ///< Simulation time limit.
    };

    std::vector<TimelineEvent> events; ///< The recorded events, in chronological order.
    Metadata                   meta;   ///< Run metadata.
    Type::real                 time_offset = 0;  ///< Subtracted from event t during replay.

    /** @brief Append an event to the list. */
    void record( EventCategory cat, const std::string& key, const std::string& value,
                 std::uint64_t iter, Type::real t, std::uint64_t seed = 0, bool applied = false ) {
        events.push_back( { iter, t, cat, key, value, seed, applied } );
    }

    /** @brief Write the timeline to `path`. Returns false on failure. */
    bool saveToFile( const std::string& path ) const;
    /** @brief Read a timeline from `path`. Returns false on failure. */
    bool loadFromFile( const std::string& path );

    /**
     * @brief Serialize the whole timeline (metadata + events) to one JSON string, the
     * same schema as saveToFile(). Embedded as timeline.json in a .phoenix
     * project — the single source of truth for the format.
     */
    std::string toJson() const;

    /**
     * @brief Load a timeline from a JSON string (e.g. the embedded timeline.json member
     * of a .phoenix project). Same schema as saveToFile()/loadFromFile().
     */
    bool loadFromString( const std::string& json );

    /**
     * @brief Re-sort events by sim_time so replay order stays chronological after the
     * user edits an event's time.
     */
    void resort() {
        std::sort( events.begin(), events.end(),
                   []( const TimelineEvent& a, const TimelineEvent& b ) {
                       return a.sim_time < b.sim_time;
                   } );
    }

    /** @brief Re-queue all events for replay and clear their applied flags. */
    void resetReplay() {
        cursor_ = 0;
        for ( auto& e : events ) e.applied = false;
    }

    /** @brief Index of the currently-cursored event. */
    size_t nextEventIndex() const { return cursor_; }
    /** @brief Total number of events. */
    size_t eventCount()    const { return events.size(); }
    /** @brief Advance the cursor by one, clamped at the end of the list. */
    void   advanceEvent()  { if ( cursor_ < events.size() ) cursor_++; }

    /**
     * @brief Copy of the next not-yet-applied event, or nullopt when exhausted. The
     * copy is returned so the caller never holds a reference/pointer into the
     * owning vector; markCurrentApplied() flags the stored event.
     */
    std::optional<TimelineEvent> peek() const {
        if ( cursor_ < events.size() ) return events[cursor_];
        return std::nullopt;
    }

    /**
     * @brief Flag the currently-cursored event as applied (called after applying the
     * result of peek()). No-op when the cursor is exhausted.
     */
    void markCurrentApplied() {
        if ( cursor_ < events.size() ) events[cursor_].applied = true;
    }

   private:
    size_t cursor_ = 0; ///< Index of the next event to apply.
};

/** @brief Apply one event's recorded change to the system. */
void applyTimelineEvent( SystemParameters& sys, const TimelineEvent& e );

/**
 * @brief Apply a single scalar parameter change by CLI key.
 *
 * Uses ParameterRegistry to find the descriptor and set the member pointer.
 * @return true on success, false if the key is not a registered scalar.
 */
bool applyParameterChange( SystemParameters& sys, const std::string& key, const std::string& value );

} // namespace PHOENIX
