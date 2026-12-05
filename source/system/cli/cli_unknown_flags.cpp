/**
 * @file cli_unknown_flags.cpp
 * @brief Rejection of dash-prefixed command-line tokens that no parser consumes.
 */

#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "misc/commandline_io.hpp"
#include "system/cli_clause_helpers.hpp"
#include "system/parameter_registry.hpp"

namespace PHOENIX::cli {

namespace {

/**
 * @brief Removes the leading dashes of a flag.
 * @param[in] flag [const std::string&] Flag token such as `--time` or `-start`.
 * @return [std::string] The name without leading dashes.
 */
std::string bareName( const std::string& flag ) {
    const std::size_t first = flag.find_first_not_of( '-' );
    return first == std::string::npos ? std::string() : flag.substr( first );
}

/**
 * @brief Flag names parsed outside the registry, accepted so that internal and legacy callers keep working.
 * @return [const std::vector<std::string>&] Bare names.
 */
const std::vector<std::string>& internalFlagNames() {
    static const std::vector<std::string> names = { "h", "hv", "mk", "debug", "device", "hm",
                                                    "test-backend-migration", "test-runstring-roundtrip", "test-parse-only" };
    return names;
}

/**
 * @brief Common misspellings mapped to the spelling the user wants.
 * @param[in] bare [const std::string&] Unknown flag name without dashes.
 * @return [std::string] The suggested spelling, or an empty string when the name is not a known mistake.
 */
std::string knownMistake( const std::string& bare ) {
    static const std::vector<std::pair<std::string, std::string>> table = {
        { "tend", "--time <END>" }, { "t_end", "--time <END>" }, { "endtime", "--time <END>" },
        { "tstop", "--time <END>" }, { "duration", "--time <END>" }, { "tfinal", "--time <END>" },
        { "dt", "--time <END> step <DT>" }, { "timestep", "--time <END> step <DT>" },
        { "gridpoints", "--N <NX> <NY>" }, { "size", "--L <LX> <LY>" },
    };
    for ( const auto& [from, to] : table )
        if ( from == bare ) return to;
    return {};
}

}

void rejectUnknownFlags( int argc, char** argv ) {
    std::set<std::string> known( internalFlagNames().begin(), internalFlagNames().end() );
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( d.system_scoped || !d.cli_key ) continue;
        known.insert( bareName( d.cli_key ) );
        if ( !d.aliases ) continue;
        std::istringstream iss( d.aliases );
        std::string a;
        while ( iss >> a ) known.insert( bareName( a ) );
    }

    for ( int i = 1; i < argc; ++i ) {
        if ( !argv[i] || argv[i][0] != '-' || PHOENIX::CLIO::keywordBlockEnd( argc, argv, i ) != i ) continue;
        if ( std::string( argv[i - 1] ? argv[i - 1] : "" ) == "expr" ) continue;
        const std::string bare = bareName( argv[i] );
        if ( known.count( bare ) ) continue;

        std::string hint = knownMistake( bare );
        if ( hint.empty() && !bare.empty() ) {
            const std::string near = closestMatch( bare, std::vector<std::string>( known.begin(), known.end() ) );
            if ( !near.empty() ) hint = ( near.size() == 1 ? "-" : "--" ) + near;
        }
        throw PHOENIX::UsageError( "Unknown option '" + std::string( argv[i] ) + "'."
                                   + ( hint.empty() ? std::string() : " Did you mean '" + hint + "'?" )
                                   + " Run with --help to list the options." );
    }
}

}
