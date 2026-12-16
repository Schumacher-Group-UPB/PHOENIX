/**
 * @file parse_timeline.cpp
 * @brief The `--timeline` clause parser.
 */

#include <stdexcept>
#include <string>
#include "system/system_parameters.hpp"
#include "misc/commandline_io.hpp"
#include "system/cli_clause_helpers.hpp"

using PHOENIX::cli::isBlockSeparator;

void PHOENIX::SystemParameters::parseTimelineClause( int argc, char** argv ) {
    int index = 0;
    if ( ( index = PHOENIX::CLIO::findInArgvLast( "--timeline", argc, argv ) ) != -1 ) {
        timeline_filepath = PHOENIX::CLIO::getNextStringInput( argv, argc, "timeline", ++index );
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, index );
        int i = index;
        while ( i < block_end ) {
            if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
            const std::string tok = argv[i];
            if ( tok == "offset" ) {
                if ( i + 1 >= block_end ) throw std::runtime_error( "--timeline offset needs a time value." );
                timeline.time_offset = parseQuantityArg( argv[i + 1], Units::Dim::Time, "--timeline offset" );
                timeline_offset_override = timeline.time_offset;
                timeline_offset_override_set = true;
                i += 2;
            } else if ( !tok.empty() && tok[0] == '-' ) {
                break;
            } else {
                throw std::runtime_error( "--timeline: unexpected token '" + tok
                                          + "'. Use `--timeline <FILE> [offset <OFFSET>]`." );
            }
        }
    }
}
