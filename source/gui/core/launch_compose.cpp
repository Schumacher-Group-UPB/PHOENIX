/**
 * @file launch_compose.cpp
 * @brief Merging staged structural values into a base runstring (registry-only, no solver dependencies).
 */

#ifdef SFML_RENDER

#include "gui/core/launch_runstring.hpp"

#include <sstream>

#include "system/parameter_registry.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Whether a runstring line sets one of the structural parameters.
 * Staged structural values are emitted first and every matching line is then
 * dropped from the base, so the staged value replaces the configured one rather
 * than appearing twice.
 * @param[in] line [const std::string&] One runstring line, without its trailing newline.
 * @return [bool] true when the line's first token is the CLI key of a registry row flagged `structural`.
 */
bool lineIsStructural( const std::string& line ) {
    const auto        end = line.find_first_of( " \t\r" );
    const std::string tok = line.substr( 0, end == std::string::npos ? line.size() : end );
    const ParameterDescriptor* d = ParameterRegistry::findParameter( tok.c_str() );
    return d && d->structural;
}

}

std::string structuralLine( const std::string& key, const std::string& value ) {
    std::string out;
    std::istringstream lines( value );
    for ( std::string line; std::getline( lines, line ); )
        if ( !line.empty() ) out += key + " " + line + "\n";
    return out;
}

std::string composeLaunchRunstringFromBase( const std::string& base,
                                            const std::map<std::string, std::string>& staged ) {
    std::string out;

    for ( const auto& d : ParameterRegistry::all() ) {
        if ( !d.structural || !d.cli_key ) continue;
        const auto it = staged.find( d.cli_key );
        if ( it == staged.end() ) continue;
        out += structuralLine( d.cli_key, it->second );
    }

    std::istringstream iss( base );
    std::string        line;
    while ( std::getline( iss, line ) )
        if ( !lineIsStructural( line ) ) out += line + "\n";

    return out;
}

}

#endif
