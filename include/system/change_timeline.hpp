#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "cuda/typedef.cuh"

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

    void record( EventCategory cat, const std::string& key, const std::string& value,
                 std::uint64_t iter, Type::real t, std::uint64_t seed ) {
        events.push_back( { iter, t, cat, key, value, seed } );
    }

    bool saveToFile( const std::string& path ) const;
    bool loadFromFile( const std::string& path );

    size_t nextEventIndex() const { return cursor_; }
    size_t eventCount()    const { return events.size(); }
    void   advanceEvent()  { if ( cursor_ < events.size() ) cursor_++; }

    const TimelineEvent* peek() const {
        return ( cursor_ < events.size() ) ? &events[cursor_] : nullptr;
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
