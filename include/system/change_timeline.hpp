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

/**
 * @brief What kind of change a timeline event records.
 */
enum class EventCategory {
    Parameter,  ///< A scalar parameter change.
    Envelope,   ///< An envelope change.
    Snapshot,   ///< A state snapshot.
    ManualEdit, ///< A manual edit.
};

/**
 * @brief One recorded change event and its position in the run.
 */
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
 * @note `peek()` returns a copy so a caller never holds a reference into the owning vector.
 */
class ChangeTimeline {
   public:
    /**
     * @brief Run metadata captured alongside the events.
     */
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
    Type::real                 time_offset = 0;  ///< Added to event t during replay.

    /**
     * @brief Append an event to the list.
     * @param[in] cat [EventCategory] Category of the change.
     * @param[in] key [const std::string&] Parameter CLI key or envelope target name.
     * @param[in] value [const std::string&] New value as text.
     * @param[in] iter [std::uint64_t] Iteration at which the change fires.
     * @param[in] t [Type::real] Simulation time at which the change fires.
     * @param[in] seed [std::uint64_t] RNG seed active at the event; 0 when none.
     * @param[in] applied [bool] Initial value of the applied flag.
     */
    void record( EventCategory cat, const std::string& key, const std::string& value,
                 std::uint64_t iter, Type::real t, std::uint64_t seed = 0, bool applied = false ) {
        events.push_back( { iter, t, cat, key, value, seed, applied } );
    }

    /**
     * @brief Write the timeline to `path`. Returns false on failure.
     * @param[in] path [const std::string&] Destination file path.
     * @return [bool] true when the file was written.
     */
    bool saveToFile( const std::string& path ) const;
    /**
     * @brief Read a timeline from `path`. Returns false on failure.
     * @param[in] path [const std::string&] Source file path.
     * @return [bool] true when the file was read and parsed.
     */
    bool loadFromFile( const std::string& path );

    /**
     * @brief Serialise the whole timeline (metadata + events) to one JSON string.
     * @return [std::string] JSON document with metadata and events.
     * @note The same schema saveToFile() writes; it is also the timeline.json member of a
     * .phoenix project.
     */
    std::string toJson() const;

    /**
     * @brief Parses an in-memory JSON timeline and replaces the event list.
     * @param[in] json [const std::string&] JSON text of a timeline document.
     * @return [bool] false when @p json is not a valid timeline document.
     */
    bool loadFromString( const std::string& json );

    /**
     * @brief Re-sort events by sim_time so replay stays chronological after a time edit.
     */
    void resort() {
        std::sort( events.begin(), events.end(),
                   []( const TimelineEvent& a, const TimelineEvent& b ) {
                       return a.sim_time < b.sim_time;
                   } );
    }

    /**
     * @brief Re-queue all events for replay and clear their applied flags.
     */
    void resetReplay() {
        cursor_ = 0;
        for ( auto& e : events ) e.applied = false;
    }

    /**
     * @brief Index of the currently-cursored event.
     * @return [size_t] Cursor position; equals eventCount() when exhausted.
     */
    size_t nextEventIndex() const { return cursor_; }
    /**
     * @brief Total number of events.
     * @return [size_t] Number of recorded events.
     */
    size_t eventCount()    const { return events.size(); }
    /**
     * @brief Advance the cursor by one, clamped at the end of the list.
     */
    void   advanceEvent()  { if ( cursor_ < events.size() ) cursor_++; }

    /**
     * @brief Copy of the next event, or nullopt when exhausted.
     * @return [std::optional<TimelineEvent>] Copy of the event at the cursor, or std::nullopt when the cursor is past the end.
     */
    std::optional<TimelineEvent> peek() const {
        if ( cursor_ < events.size() ) return events[cursor_];
        return std::nullopt;
    }

    /**
     * @brief Flag the currently-cursored event as applied; no-op when the cursor is exhausted.
     */
    void markCurrentApplied() {
        if ( cursor_ < events.size() ) events[cursor_].applied = true;
    }

   private:
    size_t cursor_ = 0; ///< Index of the next event to apply.
};

/**
 * @brief Dispatches one event to its parameter, envelope or no-op path.
 * Snapshot and manual-edit events have no scalar replay action: the snapshot
 * manager applies them, so reaching here is never an error.
 * @param[in,out] sys [SystemParameters&] System whose parameter or envelope the event modifies.
 * @param[in] e [const TimelineEvent&] Event to dispatch.
 */
void applyTimelineEvent( SystemParameters& sys, const TimelineEvent& e );

/**
 * @brief Apply a single scalar parameter change by CLI key.
 * @param[in,out] sys [SystemParameters&] System whose parameter is modified.
 * @param[in] key [const std::string&] CLI key of a runtime-updatable parameter.
 * @param[in] value [const std::string&] New value as text, parsed by the parameter's setter.
 * @return [bool] true on success, false if the key is not a registered scalar.
 */
bool applyParameterChange( SystemParameters& sys, const std::string& key, const std::string& value );

}

