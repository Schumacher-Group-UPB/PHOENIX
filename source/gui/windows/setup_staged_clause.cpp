/**
 * @file setup_staged_clause.cpp
 * @brief Parses a staged Setup clause with the CLI's own clause parser.
 */

#ifdef SFML_RENDER

#include "gui/windows/detail/setup_form.hpp"

#include <exception>
#include <sstream>
#include <vector>

namespace PHOENIX::Gui::setup_form {

SystemParameters& stagedClauseDraft( ClauseDraft& draft, const char* flag, const std::string& value,
                                     void ( SystemParameters::*parse )( int, char** ) ) {
    if ( draft.sys && draft.text == value ) return *draft.sys;

    draft.sys.emplace();
    draft.text = value;

    std::vector<std::string> args{ "phoenix", flag };
    std::istringstream       iss( value );
    for ( std::string word; iss >> word; ) args.push_back( word );
    std::vector<char*> argv;
    for ( auto& a : args ) argv.push_back( a.data() );
    try {
        ( *draft.sys.*parse )( (int)argv.size(), argv.data() );
    } catch ( const std::exception& ) {
        draft.sys.emplace();
    }
    return *draft.sys;
}

}

#endif
