#include "system/change_timeline.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <nlohmann/json.hpp>
#include "system/system_parameters.hpp"
#include "system/parameter_registry.hpp"
#include "system/envelope.hpp"

namespace PHOENIX {

namespace {
// Shared population for loadFromFile() and loadFromString(). Returns false on a
// JSON parse error (the caller prints the source path/context).
bool applyTimelineJson( ChangeTimeline& tl, nlohmann::json& j ) {
    tl.meta.phoenix_version = j.value( "phoenix_version", "" );
    tl.meta.precision       = j.value( "precision", "" );
    tl.meta.iterator_name   = j.value( "iterator", "" );
    tl.meta.dt              = j.value( "dt", 0.0 );
    tl.meta.t_max           = j.value( "t_max", 0.0 );
    tl.time_offset          = j.value( "time_offset", Type::real( 0 ) );

    if ( j.contains( "grid" ) ) {
        const auto& g = j["grid"];
        if ( g.contains( "N" ) && g["N"].is_array() && g["N"].size() >= 2 ) {
            tl.meta.N_c = g["N"][0].get<int>();
            tl.meta.N_r = g["N"][1].get<int>();
        }
        if ( g.contains( "L" ) && g["L"].is_array() && g["L"].size() >= 2 ) {
            tl.meta.L_x = g["L"][0].get<Type::real>();
            tl.meta.L_y = g["L"][1].get<Type::real>();
        }
    }

    tl.events.clear();
    tl.resetReplay();
    if ( j.contains( "events" ) && j["events"].is_array() ) {
        for ( const auto& je : j["events"] ) {
            TimelineEvent e;
            e.iteration = je.value( "iter", uint64_t( 0 ) );
            e.sim_time  = je.value( "t", Type::real( 0 ) );
            e.key       = je.value( "key", "" );
            e.value     = je.value( "value", "" );
            e.rng_seed  = je.value( "seed", uint64_t( 0 ) );

            std::string cat = je.value( "category", "parameter" );
            if ( cat == "envelope" )        e.category = EventCategory::Envelope;
            else if ( cat == "snapshot" )   e.category = EventCategory::Snapshot;
            else if ( cat == "manual_edit" ) e.category = EventCategory::ManualEdit;
            else                            e.category = EventCategory::Parameter;

            tl.events.push_back( std::move( e ) );
        }

        // Sort by sim_time so events are applied in chronological order.
        std::sort( tl.events.begin(), tl.events.end(),
                   []( const TimelineEvent& a, const TimelineEvent& b ) {
                       return a.sim_time < b.sim_time;
                   } );
    }
    return true;
}
} // namespace

bool ChangeTimeline::saveToFile( const std::string& path ) const {
    std::ofstream f( path );
    if ( !f.is_open() ) return false;
    f << toJson();
    return true;
}

std::string ChangeTimeline::toJson() const {
    using json = nlohmann::json;

    json j;
    j["phoenix_version"] = meta.phoenix_version;
    j["precision"]       = meta.precision;
    j["iterator"]        = meta.iterator_name;
    j["dt"]              = meta.dt;
    j["t_max"]           = meta.t_max;
    j["time_offset"]     = time_offset;
    j["grid"]            = { { "N", { meta.N_c, meta.N_r } },
                             { "L", { meta.L_x, meta.L_y } } };

    json events_array = json::array();
    for ( const auto& e : events ) {
        json je;
        je["iter"]     = e.iteration;
        je["t"]        = e.sim_time;
        je["key"]      = e.key;
        je["value"]    = e.value;
        je["seed"]     = e.rng_seed;
        switch ( e.category ) {
            case EventCategory::Envelope:   je["category"] = "envelope";    break;
            case EventCategory::Snapshot:   je["category"] = "snapshot";    break;
            case EventCategory::ManualEdit: je["category"] = "manual_edit"; break;
            default:                        je["category"] = "parameter";   break;
        }
        events_array.push_back( je );
    }
    j["events"] = events_array;

    return j.dump( 2 );
}

bool ChangeTimeline::loadFromFile( const std::string& path ) {
    std::ifstream f( path );
    if ( !f.is_open() ) return false;

    try {
        nlohmann::json j = nlohmann::json::parse( f );
        applyTimelineJson( *this, j );
        return true;
    } catch ( const nlohmann::json::exception& ex ) {
        std::cerr << "ChangeTimeline: JSON parse error in " << path << ": " << ex.what() << std::endl;
        return false;
    }
}

bool ChangeTimeline::loadFromString( const std::string& json ) {
    if ( json.empty() ) return false;
    try {
        nlohmann::json j = nlohmann::json::parse( json );
        applyTimelineJson( *this, j );
        return true;
    } catch ( const nlohmann::json::exception& ex ) {
        std::cerr << "ChangeTimeline: JSON parse error: " << ex.what() << std::endl;
        return false;
    }
}

bool applyParameterChange( SystemParameters& sys, const std::string& key, const std::string& value ) {
    bool matched = false;
    bool applied = false;
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( key != d.cli_key ) continue;
        matched = true;
        if ( !d.runtime_updatable ) {
            std::cerr << "ChangeTimeline: key '" << key << "' is not runtime-updatable" << std::endl;
            continue;
        }
        if ( d.requires_restart || d.multi_value || !d.set ) {
            std::cerr << "ChangeTimeline: key '" << key << "' is not live-applicable (requires restart / multi-value / no setter)" << std::endl;
            continue;
        }
        try {
            d.set( sys, parseParamValue( d.type, value ) );
            applied = true;
            std::cout << "ChangeTimeline: " << key << " = " << value << std::endl;
        } catch ( const std::exception& ex ) {
            std::cerr << "ChangeTimeline: failed to apply '" << value
                      << "' for '" << key << "': " << ex.what() << std::endl;
        }
    }
    if ( !matched )
        std::cerr << "ChangeTimeline: unknown key '" << key << "'" << std::endl;
    else if ( !applied )
        std::cerr << "ChangeTimeline: key '" << key << "' matched but not applicable" << std::endl;
    return applied;
}

void applyTimelineEvent( SystemParameters& sys, const TimelineEvent& e ) {
    if ( e.category == EventCategory::Parameter ) {
        applyParameterChange( sys, e.key, e.value );
        return;
    }

    if ( e.category == EventCategory::Envelope ) {
        // Normalize timeline keys to the canonical runstring keys used by
        // SystemParameters::rebuildEnvelope / toRunstring().
        std::string key = e.key;
        if ( key == "fft_mask"          ) key = "fftMask";
        if ( key == "initial_state"     ) key = "initialState";
        if ( key == "initial_reservoir" ) key = "initialReservoir";

        if ( key != "pulse" && key != "pump" && key != "potential" && key != "mask" &&
             key != "fftMask" && key != "initialState" && key != "initialReservoir" ) {
            std::cerr << "ChangeTimeline: unknown envelope target '" << e.key << "'" << std::endl;
            return;
        }

        sys.rebuildEnvelope( key, e.value );
        Envelope* target = &sys.pulse;
        if      ( key == "pump"             ) target = &sys.pump;
        else if ( key == "potential"        ) target = &sys.potential;
        else if ( key == "mask"             ) target = &sys.mask;
        else if ( key == "fftMask"          ) target = &sys.fft_mask;
        else if ( key == "initialState"     ) target = &sys.initial_state;
        else if ( key == "initialReservoir" ) target = &sys.initial_reservoir;

        if ( target->size() > 0 )
            std::cout << "ChangeTimeline: applied envelope " << key
                      << " (" << target->size() << " spatial, "
                      << target->groupSize() << " temporal groups)" << std::endl;
        else
            std::cout << "ChangeTimeline: cleared envelope " << key << std::endl;
        return;
    }

    std::cerr << "ChangeTimeline: unhandled category for key '" << e.key << "'" << std::endl;
}

} // namespace PHOENIX
