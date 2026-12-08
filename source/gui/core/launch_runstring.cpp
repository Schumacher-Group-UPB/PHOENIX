/**
 * @file launch_runstring.cpp
 * @brief Staging, composing and validating the runstring the next launch will execute.
 */

#ifdef SFML_RENDER

#include "gui/core/launch_runstring.hpp"

#include <exception>
#include <sstream>

#include "backend/backend.hpp"
#include "compute/device.hpp"
#include "misc/commandline_io.hpp"
#include "solver/solver_factory.hpp"
#include "system/launch_validation.hpp"
#include "system/parameter_registry.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

bool isStructuralFlagKey( const std::string& key ) {
    (void)key;
    return false;
}

std::string stagedStructuralSeed( const ParameterDescriptor& d, SystemParameters& sys ) {
    if ( d.default_fn ) return d.default_fn( sys );
    return {};
}

std::map<std::string, std::string> seedStagedStructural( SystemParameters& sys ) {
    std::map<std::string, std::string> out;
    for ( const auto& d : ParameterRegistry::all() )
        if ( d.structural && d.cli_key ) out[d.cli_key] = stagedStructuralSeed( d, sys );
    return out;
}

void SetupModel::seedFrom( SystemParameters& sys ) {
    staged = seedStagedStructural( sys );
    selected_system = sys.system_name;
    system_error.clear();
    seeded = true;
}

std::string composeLaunchRunstring( const SystemParameters& sys,
                                    const std::map<std::string, std::string>& staged ) {
    return composeLaunchRunstringFromBase( sys.toRunstring(), staged );
}

std::string composeSystemSwitchRunstring( const SystemParameters& sys,
                                          const std::string& system_override,
                                          const std::map<std::string, std::string>& staged ) {
    static const char* kSystemSpecific[] = { "--system", "--envelope", "--output", "--process",
                                             "--trackPoint", "--trackCut", "--matrixStats",
                                             "--trackTopology", "--trackMode", "--zone" };

    std::map<std::string, std::string> kept = staged;
    kept.erase( "--zone" );
    std::string base = "--system " + system_override + "\n";
    std::istringstream iss( sys.toRunstring() );
    std::string        line;
    while ( std::getline( iss, line ) ) {
        const auto        end = line.find_first_of( " \t\r" );
        const std::string tok = line.substr( 0, end == std::string::npos ? line.size() : end );
        bool              drop = false;
        for ( const char* k : kSystemSpecific ) {
            if ( tok == k ) {
                drop = true;
                if ( tok == std::string( "--output" ) || tok == std::string( "--process" ) ) {
                    std::istringstream words( line );
                    std::string        word, second;
                    words >> word >> second;
                    if ( tok == "--process" ) {
                        if ( second != "output" ) break;
                        second.clear();
                        words >> second;
                    }
                    if ( second == "type" || second == "precision" || second == "global" ) drop = false;
                }
                break;
            }
        }
        if ( !drop ) base += line + "\n";
    }

    return composeLaunchRunstringFromBase( base, kept );
}

std::vector<std::string> tokenizeRunstring( const std::string& runstring ) {
    return PHOENIX::CLIO::tokenizeRunstring( runstring );
}

std::string composeImportedRunstring( const std::string& project_runstring,
                                      const std::vector<std::string>& boot_tokens ) {
    std::string out = PHOENIX::stripRunstringPaths( project_runstring );
    if ( !out.empty() && out.back() != '\n' ) out += '\n';
    for ( const auto& t : boot_tokens ) {
        out += t;
        out += ' ';
    }
    return out;
}

std::unique_ptr<SystemParameters> parseLaunchParameters( const std::string& runstring, std::string& error ) {
    const auto tokens = tokenizeRunstring( runstring );
    bool       any_real_token = false;
    for ( const auto& t : tokens )
        if ( t != " " ) any_real_token = true;
    if ( !any_real_token ) {
        error = "The launch runstring is empty.";
        return nullptr;
    }

    std::vector<std::string> args;
    args.reserve( tokens.size() + 1 );
    args.push_back( "phoenix" );
    for ( const auto& t : tokens ) args.push_back( t );

    std::vector<char*> argv;
    argv.reserve( args.size() );
    for ( auto& a : args ) argv.push_back( a.data() );

    try {
        return std::make_unique<SystemParameters>( (int)argv.size(), argv.data() );
    } catch ( const std::exception& e ) {
        error = std::string( "Configuration rejected: " ) + e.what();
    } catch ( ... ) {
        error = "Configuration rejected: unknown (non-std::exception).";
    }
    return nullptr;
}

LaunchCandidate prepareLaunch( const std::string& runstring ) {
    LaunchCandidate out;

    std::string                       error;
    std::unique_ptr<SystemParameters> sys = parseLaunchParameters( runstring, error );
    if ( !sys ) {
        out.errors.push_back( error );
        return out;
    }

    LaunchChecks checks = checkLaunch( *sys );
    out.errors          = std::move( checks.errors );
    out.warnings        = std::move( checks.warnings );

    if ( !out.errors.empty() )
        return out;

    out.system = std::move( sys );
    return out;
}

}

#endif
