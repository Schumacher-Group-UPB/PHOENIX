/**
 * @file parse_time.cpp
 * @brief The `--time` clause parser and the envelope-derived dt schedule.
 */

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include "system/parameter_registry.hpp"
#include "system/system_parameters.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/cli_clause_helpers.hpp"

using PHOENIX::cli::isBlockSeparator;

void PHOENIX::SystemParameters::parseTimeClauses( int argc, char** argv ) {
    int  search = 0;
    while ( ( search = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "time" }, argc, argv, search, "--" ) ) != -1 ) {
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, search + 1 );
        int i = search + 1;
        bool any = false;
        bool canonical_end = false;
        while ( i < block_end ) {
            if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
            const std::string tok = argv[i];
            if ( tok == "end" || tok == "stop" ) {
                if ( canonical_end ) throw std::runtime_error( "--time: give END only once per block (positional or end/stop)." );
                if ( i + 1 >= block_end ) throw std::runtime_error( "--time " + tok + " needs a time value." );
                t_max = parseQuantityArg( argv[i + 1], Units::Dim::Time, "--time end" );
                canonical_end = true;
                any = true;
                i += 2;
            } else if ( tok == "step" ) {
                if ( i + 1 >= block_end ) throw std::runtime_error( "--time step needs a time value." );
                p.dt = parseQuantityArg( argv[i + 1], Units::Dim::Time, "--time step" );
                do_overwrite_dt = false;
                any = true;
                i += 2;
            } else if ( tok == "at" ) {
                if ( i + 3 >= block_end ) throw std::runtime_error( "--time at needs `<T> step <DT>`." );
                const Type::real trig = parseQuantityArg( argv[i + 1], Units::Dim::Time, "--time at trigger" );
                if ( std::string( argv[i + 2] ) != "step" )
                    throw std::runtime_error( "--time at <T> must be followed by `step <DT>`." );
                const Type::real dtv = parseQuantityArg( argv[i + 3], Units::Dim::Time, "--time at step" );
                dt_schedule.emplace_back( trig, dtv );
                any = true;
                i += 4;
            } else if ( tok == "start" ) {
                throw std::runtime_error( "--time has no `start` clause: PHOENIX always begins at t = 0. "
                                          "Use --timeline ... offset to align a recording instead." );
            } else if ( !tok.empty() && tok[0] == '-' ) {
                char* num_end = nullptr;
                std::strtod( tok.c_str(), &num_end );
                if ( num_end != tok.c_str() && *num_end == '\0' )
                    throw std::runtime_error( "--time END must be positive (got " + tok + ")." );
                break;
            } else {
                if ( canonical_end ) throw std::runtime_error( "--time: give END only once per block (positional or end/stop)." );
                t_max = parseQuantityArg( tok, Units::Dim::Time, "--time END" );
                canonical_end = true;
                any = true;
                ++i;
            }
        }
        if ( !any ) throw std::runtime_error( "--time needs an END, step or at clause." );
        search = block_end;
    }

    sortDtSchedule( dt_schedule );
}

void PHOENIX::SystemParameters::buildDtScheduleFromEnvelopes() {
    auto process = [&]( const PHOENIX::Envelope& env ) {
        using AdsMode = PHOENIX::Envelope::AdsMode;
        using Temporal = PHOENIX::Envelope::Temporal;
        for ( int i = 0; i < env.size(); i++ ) {
            if ( env.ads_mode[i] == AdsMode::None ) continue;
            bool any = false;
            for ( int j = 0; j < (int)env.temporal.size(); j++ ) {
                if ( ( j < (int)env.temporal_term.size() ? env.temporal_term[j] : 0 ) != i ) continue;
                any = true;
                PHOENIX::Type::real ads_dt;
                if ( env.ads_mode[i] == AdsMode::Auto ) {
                    if ( ( env.temporal[j] & Temporal::Constant ) || env.sigma[j] <= 0 ) {
                        PHOENIX::print::warn( "ads=auto: skipping component with Constant or zero-sigma temporal" );
                        continue;
                    }
                    ads_dt = env.sigma[j] / 10.0;
                } else {
                    ads_dt = env.ads_value[i];
                }
                if ( env.temporal[j] & Temporal::Constant ) {
                    dt_schedule.emplace_back( 0.0, ads_dt );
                } else {
                    PHOENIX::Type::real t_start = std::max<PHOENIX::Type::real>( 0.0, env.t0[j] - 5.0 * env.sigma[j] );
                    PHOENIX::Type::real t_end   = env.t0[j] + 5.0 * env.sigma[j];
                    dt_schedule.emplace_back( t_start, ads_dt );
                    dt_schedule.emplace_back( t_end, base_dt );
                }
            }
            if ( !any ) {
                PHOENIX::Type::real ads_dt = env.ads_mode[i] == AdsMode::Auto ? 0.0 : env.ads_value[i];
                dt_schedule.emplace_back( 0.0, ads_dt );
            }
        }
    };
    for ( const System::EnvelopeSlot& slot : envelope_registry.slots() )
        if ( slot.envelope ) process( *slot.envelope );
    if ( !dt_schedule.empty() ) {
        sortDtSchedule( dt_schedule );

        const auto nearly_equal = []( PHOENIX::Type::real a, PHOENIX::Type::real b ) {
            const PHOENIX::Type::real scale = std::max<PHOENIX::Type::real>( { PHOENIX::Type::real( 1 ), std::fabs( a ), std::fabs( b ) } );
            return std::fabs( a - b ) <= PHOENIX::Type::real( 1e-12 ) * scale;
        };
        dt_schedule.erase( std::unique( dt_schedule.begin(), dt_schedule.end(),
                                        [&]( const auto& a, const auto& b ) { return nearly_equal( a.first, b.first ) && nearly_equal( a.second, b.second ); } ),
                           dt_schedule.end() );

        PHOENIX::print::info( "Final dt schedule has " + std::to_string( dt_schedule.size() ) + " entries" );
    }
}
