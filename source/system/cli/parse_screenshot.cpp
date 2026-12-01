/**
 * @file parse_screenshot.cpp
 * @brief The `--screenshot` clause parser.
 */

#include <cstdlib>
#include <stdexcept>
#include <string>
#include "system/screenshot_directive.hpp"
#include "misc/commandline_io.hpp"
#include "system/cli_clause_helpers.hpp"

namespace PHOENIX::cli {

namespace {

/**
 * @brief Parses a whole token as a non-negative number.
 * @param[in] token [const char*] Token to read.
 * @param[out] out [double&] The value on success.
 * @return [bool] True when the entire token was a finite number >= 0.
 */
bool parseNonNegative( const char* token, double& out ) {
    char* end = nullptr;
    const double v = std::strtod( token, &end );
    if ( end == token || *end != '\0' || !( v >= 0.0 ) ) return false;
    out = v;
    return true;
}

/**
 * @brief True for the keywords that end a `windows` list.
 * @param[in] tok [const std::string&] Token under test.
 * @return [bool] Whether @p tok is a `--screenshot` keyword.
 */
bool isScreenshotKeyword( const std::string& tok ) {
    return tok == "dir" || tok == "windows" || tok == "open" || tok == "after" || tok == "full" || tok == "hidden" || tok == "exit";
}

/**
 * @brief Appends the window names of a `windows` or `open` list.
 * Names are separated by commas only, so a label with spaces ("Time Evolution") stays whole; the tokens up to the next
 * keyword are joined with single spaces first, which makes an unquoted `windows Time Evolution,Setup` work too.
 * Each name is trimmed and empty names are dropped.
 * @param[in] argv [char**] Argument vector.
 * @param[in] end [int] One past the last token of the keyword block.
 * @param[in,out] i [int&] Index of the first token after `windows`; advanced past the list.
 * @param[in,out] dst [std::vector<std::string>&] Receives the names.
 */
void parseWindowList( char** argv, int end, int& i, std::vector<std::string>& dst ) {
    std::string joined;
    while ( i < end && !isScreenshotKeyword( argv[i] ) ) {
        if ( !isBlockSeparator( argv[i] ) ) joined += ( joined.empty() ? "" : " " ) + std::string( argv[i] );
        ++i;
    }
    std::size_t pos = 0;
    while ( pos <= joined.size() ) {
        const std::size_t comma = joined.find( ',', pos );
        std::string name = joined.substr( pos, comma == std::string::npos ? std::string::npos : comma - pos );
        const std::size_t b = name.find_first_not_of( " \t" );
        const std::size_t e = name.find_last_not_of( " \t" );
        if ( b != std::string::npos ) dst.push_back( name.substr( b, e - b + 1 ) );
        if ( comma == std::string::npos ) break;
        pos = comma + 1;
    }
}

/**
 * @brief Parses the `after` keyword's argument starting at @p i and advances past it.
 * Accepts `<T> [ps]`, `steps <N>` and `end`.
 * @param[in] argv [char**] Argument vector.
 * @param[in] end [int] One past the last token of the keyword block.
 * @param[in,out] i [int&] Index of the first token after `after`; advanced past what was consumed.
 * @param[in,out] d [ScreenshotDirective&] Receives the trigger.
 * @throws std::runtime_error when the argument is missing or is neither a time, `steps <N>` nor `end`.
 */
void parseAfter( char** argv, int end, int& i, ScreenshotDirective& d ) {
    if ( i >= end )
        throw std::runtime_error( "--screenshot after needs <T> ps, steps <N> or end." );
    const std::string tok = argv[i];
    double value = 0.0;
    if ( tok == "end" ) {
        d.trigger = ScreenshotDirective::Trigger::End;
        ++i;
    } else if ( tok == "steps" && i + 1 < end && parseNonNegative( argv[i + 1], value ) ) {
        d.trigger     = ScreenshotDirective::Trigger::Steps;
        d.after_steps = (std::uint64_t)value;
        i += 2;
    } else if ( parseNonNegative( argv[i], value ) ) {
        d.trigger = ScreenshotDirective::Trigger::Time;
        d.after_t = value;
        ++i;
        if ( i < end && std::string( argv[i] ) == "ps" ) ++i;
    } else {
        throw std::runtime_error( "--screenshot after: cannot read '" + tok + "' (expected <T> ps, steps <N> or end)." );
    }
}

}

ScreenshotDirective parseScreenshotClause( int argc, char** argv ) {
    ScreenshotDirective d;
    const int fi = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "screenshot" }, argc, argv, "--" );
    if ( fi == -1 ) return d;
    d.enabled = true;

    const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, fi + 1 );
    for ( int i = fi + 1; i < block_end; ) {
        if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
        const int before = i;
        if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "dir", d.dir, "screenshot" ) ) continue;
        if ( std::string( argv[i] ) == "windows" ) {
            ++i;
            parseWindowList( argv, block_end, i, d.windows );
            continue;
        }
        if ( std::string( argv[i] ) == "open" ) {
            ++i;
            parseWindowList( argv, block_end, i, d.open_windows );
            continue;
        }
        if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "full", d.full ) ) continue;
        if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "hidden", d.hidden ) ) continue;
        if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "exit", d.exit_after ) ) continue;
        if ( std::string( argv[i] ) == "after" ) {
            ++i;
            parseAfter( argv, block_end, i, d );
            continue;
        }
        if ( i == before )
            throw std::runtime_error( "Unknown --screenshot keyword '" + std::string( argv[i] ) + "'." );
    }
    return d;
}

}
