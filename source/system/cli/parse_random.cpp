/**
 * @file parse_random.cpp
 * @brief The `--initRandom` and `--noise` clause parsers.
 */

#include <cstdlib>
#include <random>
#include <string>
#include "system/system_parameters.hpp"
#include "backend/backend.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/cli_clause_helpers.hpp"

using PHOENIX::cli::isBlockSeparator;

void PHOENIX::SystemParameters::parseInitRandomClause( int argc, char** argv ) {
    int index = 0;
    if ( ( index = PHOENIX::CLIO::findInArgvLast( { "initRandom", "iR" }, argc, argv, "--" ) ) != -1 ) {
        randomly_initialize_system = true;
        ++index;
        while ( index < argc && isBlockSeparator( argv[index] ) ) ++index;
        if ( index < argc && std::string( argv[index] )[0] != '-' ) {
            random_system_amplitude = PHOENIX::CLIO::getNextInput( argv, argc, "random_system_amplitude", index );
        } else {
            PHOENIX::print::warn( "--initRandom needs an amplitude; using " + PHOENIX::CLIO::to_str( kDefaultInitRandomAmplitude ) + "." );
            random_system_amplitude = kDefaultInitRandomAmplitude;
        }
        random_seed = std::random_device{}();

        const auto parse_uint = []( const std::string& s, unsigned long& out ) {
            if ( s.empty() ) return false;
            char*       end = nullptr;
            const unsigned long v = std::strtoul( s.c_str(), &end, 10 );
            if ( !end || *end != '\0' ) return false;
            out = v;
            return true;
        };
        while ( index < argc ) {
            if ( isBlockSeparator( argv[index] ) ) { ++index; continue; }
            const std::string tok = argv[index];
            if ( tok[0] == '-' ) break;
            if ( tok == "random" ) {
                ++index;
                continue;
            }
            unsigned long seed_value = 0;
            if ( parse_uint( tok, seed_value ) ) {
                random_seed = (Type::uint32)seed_value;
                PHOENIX::print::info( "Overwritten random seed to " + std::to_string( random_seed ) );
                ++index;
                continue;
            }
            if ( tok == "uniform" || tok == "flat" || tok == "gauss" || tok == "gaussian" ||
                 tok == "perlin" || tok == "correlated" ) {
                init_noise_type = ( tok == "gaussian" ) ? "gauss"
                                : ( tok == "correlated" || tok == "perlin" ) ? "perlin"
                                : ( tok == "flat" ) ? "uniform" : tok;
                ++index;
                continue;
            }
            if ( tok == "corr" ) {
                if ( index + 1 < argc && argv[index + 1] && argv[index + 1][0] != '-' ) {
                    init_noise_correlation_length =
                        parseQuantityArg( argv[index + 1], Units::Dim::Length, "initRandom correlation length" );
                    index += 2;
                } else {
                    PHOENIX::print::warn( "--initRandom corr needs a length; ignored." );
                    ++index;
                }
                continue;
            }
            PHOENIX::print::warn( "--initRandom: unknown token '" + tok + "'; ignored." );
            ++index;
        }
        if ( init_noise_type == "perlin" )
            PHOENIX::print::info( "Initial state: correlated noise (correlation length "
                                  + PHOENIX::CLIO::to_str( init_noise_correlation_length ) + ")" );
    }
}

void PHOENIX::SystemParameters::parseNoiseClause( int argc, char** argv ) {
    int index = 0;
    if ( ( index = PHOENIX::CLIO::findInArgvLast( "--noise", argc, argv ) ) != -1 ) {
        ++index;
        while ( index < argc && isBlockSeparator( argv[index] ) ) ++index;
        if ( index < argc && argv[index] && argv[index][0] != '-' ) {
            const std::string t = argv[index++];
            if ( t == "gauss" || t == "random" || t == "perlin" )
                noise_type = t;
            else
                PHOENIX::print::warn( "Unknown noise type '" + t + "' (expected gauss, random or perlin); keeping '" + noise_type + "'." );
        } else {
            PHOENIX::print::warn( "--noise needs a type (gauss|random|perlin); ignored." );
        }
        while ( index < argc && argv[index] && ( isBlockSeparator( argv[index] ) || argv[index][0] != '-' ) ) {
            if ( isBlockSeparator( argv[index] ) ) { ++index; continue; }
            const std::string kw = argv[index];
            if ( kw == "corr" ) {
                if ( index + 1 < argc && argv[index + 1] && argv[index + 1][0] != '-' ) {
                    noise_correlation_length = parseQuantityArg( argv[index + 1], Units::Dim::Length, "noise correlation length" );
                    index += 2;
                } else {
                    PHOENIX::print::warn( "--noise corr needs a length; ignored." );
                    ++index;
                }
            } else if ( kw == "engine" ) {
                if ( index + 1 < argc && argv[index + 1] && argv[index + 1][0] != '-' ) {
                    const std::string e = argv[index + 1];
                    const auto& available = BackendRegistry::rngEnginesFor( backend );
                    bool known = false;
                    for ( const char* engine : available )
                        if ( e == engine ) {
                            rng_engine = e;
                            known = true;
                            break;
                        }
                    if ( !known )
                        PHOENIX::print::warn( "Noise engine '" + e + "' is not available on backend '" + backend +
                                              "'; keeping '" + rng_engine + "'." );
                    index += 2;
                } else {
                    PHOENIX::print::warn( "--noise engine needs a name; ignored." );
                    ++index;
                }
            } else {
                PHOENIX::print::warn( "Unknown --noise keyword '" + kw + "'; ignored." );
                ++index;
            }
        }
    }
}
