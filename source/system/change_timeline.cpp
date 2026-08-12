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

bool ChangeTimeline::saveToFile( const std::string& path ) const {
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

    std::ofstream f( path );
    if ( !f.is_open() ) return false;
    f << j.dump( 2 );
    return true;
}

bool ChangeTimeline::loadFromFile( const std::string& path ) {
    std::ifstream f( path );
    if ( !f.is_open() ) return false;

    try {
        nlohmann::json j = nlohmann::json::parse( f );

        meta.phoenix_version = j.value( "phoenix_version", "" );
        meta.precision       = j.value( "precision", "" );
        meta.iterator_name   = j.value( "iterator", "" );
        meta.dt              = j.value( "dt", 0.0 );
        meta.t_max           = j.value( "t_max", 0.0 );
        time_offset          = j.value( "time_offset", Type::real( 0 ) );

        if ( j.contains( "grid" ) ) {
            const auto& g = j["grid"];
            if ( g.contains( "N" ) && g["N"].is_array() && g["N"].size() >= 2 ) {
                meta.N_c = g["N"][0].get<int>();
                meta.N_r = g["N"][1].get<int>();
            }
            if ( g.contains( "L" ) && g["L"].is_array() && g["L"].size() >= 2 ) {
                meta.L_x = g["L"][0].get<Type::real>();
                meta.L_y = g["L"][1].get<Type::real>();
            }
        }

        events.clear();
        cursor_ = 0;
        if ( j.contains( "events" ) && j["events"].is_array() ) {
            for ( const auto& je : j["events"] ) {
                TimelineEvent e;
                e.iteration = je.value( "iter", uint64_t( 0 ) );
                e.sim_time  = je.value( "t", Type::real( 0 ) );
                e.key       = je.value( "key", "" );
                e.value     = je.value( "value", "" );
                e.rng_seed  = je.value( "seed", uint64_t( 0 ) );

                std::string cat = je.value( "category", "parameter" );
                if ( cat == "envelope" )       e.category = EventCategory::Envelope;
                else if ( cat == "snapshot" )  e.category = EventCategory::Snapshot;
                else if ( cat == "manual_edit" ) e.category = EventCategory::ManualEdit;
                else                            e.category = EventCategory::Parameter;

                events.push_back( std::move( e ) );
            }

            // Sort by sim_time so events are applied in chronological order
            std::sort( events.begin(), events.end(),
                       []( const TimelineEvent& a, const TimelineEvent& b ) {
                           return a.sim_time < b.sim_time;
                       } );
        }
        return true;
    } catch ( const nlohmann::json::exception& ex ) {
        std::cerr << "ChangeTimeline: JSON parse error in " << path << ": " << ex.what() << std::endl;
        return false;
    }
}

bool applyParameterChange( SystemParameters& sys, const std::string& key, const std::string& value ) {
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( key != d.cli_key ) continue;
        if ( !d.runtime_updatable ) {
            std::cerr << "ChangeTimeline: key '" << key << "' is not runtime-updatable" << std::endl;
            return false;
        }
        if ( !d.kernel_member && !d.system_member ) {
            std::cerr << "ChangeTimeline: key '" << key << "' has no scalar target (envelope key?)" << std::endl;
            return false;
        }
        try {
            const Type::real v = static_cast<Type::real>( std::strtod( value.c_str(), nullptr ) );
            Type::real& target = d.kernel_member
                ? sys.kernel_parameters.*( d.kernel_member )
                : sys.*( d.system_member );
            target = v;
            std::cout << "ChangeTimeline: " << key << " = " << v << std::endl;
            return true;
        } catch ( const std::exception& ex ) {
            std::cerr << "ChangeTimeline: failed to parse '" << value
                      << "' for '" << key << "': " << ex.what() << std::endl;
            return false;
        }
    }
    std::cerr << "ChangeTimeline: unknown key '" << key << "'" << std::endl;
    return false;
}

void applyTimelineEvent( SystemParameters& sys, const TimelineEvent& e ) {
    if ( e.category == EventCategory::Parameter ) {
        applyParameterChange( sys, e.key, e.value );
        return;
    }

    if ( e.category == EventCategory::Envelope ) {
        Envelope* target = nullptr;
        if      ( e.key == "pulse"     ) target = &sys.pulse;
        else if ( e.key == "pump"      ) target = &sys.pump;
        else if ( e.key == "potential" ) target = &sys.potential;
        else if ( e.key == "mask"      ) target = &sys.mask;
        else if ( e.key == "fft_mask"  ) target = &sys.fft_mask;
        else if ( e.key == "initial_state"      ) target = &sys.initial_state;
        else if ( e.key == "initial_reservoir"  ) target = &sys.initial_reservoir;

        if ( !target ) {
            std::cerr << "ChangeTimeline: unknown envelope target '" << e.key << "'" << std::endl;
            return;
        }

        if ( e.value.empty() ) {
            *target = Envelope{};
            std::cout << "ChangeTimeline: cleared envelope " << e.key << std::endl;
            return;
        }

        // Parse the value string as a runstring, then rebuild the envelope.
        // split by newlines → simulate argv tokens
        std::vector<std::string> tokens;
        {
            std::istringstream stream( e.value );
            std::string token;
            while ( stream >> token )
                tokens.push_back( token );
        }

        if ( tokens.empty() ) {
            *target = Envelope{};
            return;
        }

        std::vector<const char*> argv;
        argv.push_back( "phoenix" ); // dummy argv[0]
        for ( auto& t : tokens ) argv.push_back( t.c_str() );

        Envelope rebuilt = Envelope::fromCommandlineArguments(
            (int)argv.size(), const_cast<char**>( argv.data() ), e.key, true );

        if ( rebuilt.size() > 0 ) {
            *target = std::move( rebuilt );
            std::cout << "ChangeTimeline: applied envelope " << e.key
                      << " (" << target->size() << " spatial, "
                      << target->groupSize() << " temporal groups)" << std::endl;
        } else {
            *target = Envelope{};
            std::cout << "ChangeTimeline: parsed empty envelope for " << e.key << " (cleared)" << std::endl;
        }
        return;
    }

    std::cerr << "ChangeTimeline: unhandled category for key '" << e.key << "'" << std::endl;
}

} // namespace PHOENIX
