#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include "core/types.hpp"

namespace PHOENIX {

class SystemParameters;

enum class EventCategory { Parameter, Envelope, Snapshot, ManualEdit };

struct TimelineEvent {
    uint64_t          iteration = 0;
    Type::real        sim_time  = 0;
    EventCategory     category  = EventCategory::Parameter;
    std::string       key;
    std::string       value;
    std::uint64_t     rng_seed = 0;
    bool              applied  = false; // set by the backend when the event fires
};

class ChangeTimeline {
   public:
    struct Metadata {
        std::string phoenix_version;
        std::string precision;
        std::string iterator_name;
        int         N_c = 0;
        int         N_r = 0;
        Type::real  L_x = 0;
        Type::real  L_y = 0;
        Type::real  dt  = 0;
        Type::real  t_max = 0;
    };

    std::vector<TimelineEvent> events;
    Metadata                   meta;
    Type::real                 time_offset = 0;  // Subtracted from event t during replay

    void record( EventCategory cat, const std::string& key, const std::string& value,
                 std::uint64_t iter, Type::real t, std::uint64_t seed = 0, bool applied = false ) {
        events.push_back( { iter, t, cat, key, value, seed, applied } );
    }

    bool saveToFile( const std::string& path ) const;
    bool loadFromFile( const std::string& path );

    // Serialize the whole timeline (metadata + events) to one JSON string, the
    // same schema as saveToFile(). Used to embed timeline.json in a .phoenix
    // project (A2) — the single source of truth for the format.
    std::string toJson() const;

    // Load a timeline from a JSON string (e.g. the embedded timeline.json member
    // of a .phoenix project, A2). Same schema as saveToFile()/loadFromFile().
    bool loadFromString( const std::string& json );

    // Re-sort events by sim_time so replay order stays chronological after the
    // user edits an event's time.
    void resort() {
        std::sort( events.begin(), events.end(),
                   []( const TimelineEvent& a, const TimelineEvent& b ) {
                       return a.sim_time < b.sim_time;
                   } );
    }

    // Re-queue all events for replay and clear their applied flags.
    void resetReplay() {
        cursor_ = 0;
        for ( auto& e : events ) e.applied = false;
    }

    size_t nextEventIndex() const { return cursor_; }
    size_t eventCount()    const { return events.size(); }
    void   advanceEvent()  { if ( cursor_ < events.size() ) cursor_++; }

    // Copy of the next not-yet-applied event, or nullopt when exhausted.
    // The copy is returned so the caller never holds a reference/pointer into
    // the owning vector; markCurrentApplied() flags the stored event.
    std::optional<TimelineEvent> peek() const {
        if ( cursor_ < events.size() ) return events[cursor_];
        return std::nullopt;
    }

    // Flag the currently-cursored event as applied (called after applying the
    // result of peek()). No-op when the cursor is exhausted.
    void markCurrentApplied() {
        if ( cursor_ < events.size() ) events[cursor_].applied = true;
    }

   private:
    size_t cursor_ = 0;
};

void applyTimelineEvent( SystemParameters& sys, const TimelineEvent& e );

/**
 * Apply a single scalar parameter change by CLI key.
 * Uses ParameterRegistry to find the descriptor and set the member pointer.
 * Returns true on success, false if the key is not a registered scalar.
 */
bool applyParameterChange( SystemParameters& sys, const std::string& key, const std::string& value );

} // namespace PHOENIX
