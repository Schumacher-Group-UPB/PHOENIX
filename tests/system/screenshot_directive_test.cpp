/**
 * @file screenshot_directive_test.cpp
 * @brief Unit tests for the `--screenshot` clause parser.
 */

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "system/screenshot_directive.hpp"

namespace {

int g_failures = 0; ///< Number of failed checks.

/**
 * @brief Records a failed check.
 * @param[in] ok [bool] Condition that must hold.
 * @param[in] what [const char*] Description printed on failure.
 */
void check( bool ok, const char* what ) {
    if ( ok ) return;
    std::printf( "FAIL: %s\n", what );
    ++g_failures;
}

/**
 * @brief Parses a token list as an argv.
 * @param[in] tokens [std::vector<std::string>] Tokens, program name excluded.
 * @return [PHOENIX::ScreenshotDirective] The parsed directive.
 */
PHOENIX::ScreenshotDirective parse( std::vector<std::string> tokens ) {
    tokens.insert( tokens.begin(), "phoenix" );
    std::vector<char*> argv;
    for ( auto& t : tokens ) argv.push_back( t.data() );
    return PHOENIX::cli::parseScreenshotClause( (int)argv.size(), argv.data() );
}

}

/**
 * @brief Runs every check and reports the result.
 * @return [int] 0 when all checks passed, 1 otherwise.
 */
int main() {
    using T = PHOENIX::ScreenshotDirective::Trigger;

    check( !parse( { "-start", "--N", "64", "64" } ).enabled, "absent flag leaves the directive disabled" );

    const auto bare = parse( { "--screenshot" } );
    check( bare.enabled && bare.trigger == T::Ready && !bare.full && !bare.hidden && !bare.exit_after &&
               bare.dir.empty() && bare.windows.empty(),
           "bare flag enables with defaults" );

    const auto timed = parse( { "-start", "--screenshot", "after", "5", "ps", "hidden", "exit", "--N", "64", "64" } );
    check( timed.enabled && timed.trigger == T::Time && timed.after_t == 5.0, "after <T> ps" );
    check( timed.hidden && timed.exit_after && !timed.full, "hidden and exit set, full not" );

    check( parse( { "--screenshot", "after", "2.5" } ).after_t == 2.5, "after <T> without unit" );

    const auto steps = parse( { "--screenshot", "after", "steps", "200" } );
    check( steps.trigger == T::Steps && steps.after_steps == 200, "after steps <N>" );

    check( parse( { "--screenshot", "after", "end", "full" } ).trigger == T::End, "after end" );
    check( parse( { "--screenshot", "after", "end", "full" } ).full, "keyword after `after end` still parsed" );

    const auto filtered = parse( { "--screenshot", "dir", "shots/run1", "windows", "Overview,Setup,Time_Evolution", "exit" } );
    check( filtered.dir == "shots/run1", "dir value" );
    check( filtered.windows.size() == 3 && filtered.windows[2] == "Time_Evolution", "windows list split on commas" );
    check( filtered.exit_after, "exit after windows" );

    const auto spaced = parse( { "--screenshot", "windows", "Time", "Evolution, Setup ,,Overview", "full" } );
    check( spaced.windows.size() == 3 && spaced.windows[0] == "Time Evolution" && spaced.windows[1] == "Setup" &&
               spaced.windows[2] == "Overview" && spaced.full,
           "windows names are comma-separated, spaces inside a name kept, names trimmed" );
    const auto quoted = parse( { "--screenshot", "windows", "Time Evolution", "exit" } );
    check( quoted.windows.size() == 1 && quoted.windows[0] == "Time Evolution" && quoted.exit_after, "a quoted label stays whole" );

    const auto opened = parse( { "--screenshot", "open", "Envelope", "Editor,Mode Reference", "windows", "Envelope Editor", "exit" } );
    check( opened.open_windows.size() == 2 && opened.open_windows[0] == "Envelope Editor" &&
               opened.open_windows[1] == "Mode Reference",
           "open names are comma-separated and keep inner spaces" );
    check( opened.windows.size() == 1 && opened.windows[0] == "Envelope Editor" && opened.exit_after,
           "open ends at the next keyword and leaves the windows filter alone" );
    check( parse( { "--screenshot", "windows", "Setup" } ).open_windows.empty(), "open defaults to empty" );
    const auto targeted = parse( { "--screenshot", "open", "Envelope", "Editor:pulse,Mode Reference", "exit" } );
    check( targeted.open_windows.size() == 2 && targeted.open_windows[0] == "Envelope Editor:pulse",
           "an Envelope Editor target label stays part of the open name" );

    const auto stops = parse( { "--screenshot", "exit", "--N", "64", "64", "hidden" } );
    check( stops.exit_after && !stops.hidden, "block ends at the next dash-prefixed flag" );

    const auto throws = []( std::vector<std::string> tokens ) {
        try { (void)parse( std::move( tokens ) ); } catch ( const std::runtime_error& ) { return true; }
        return false;
    };
    check( throws( { "--screenshot", "bogus" } ), "unknown keyword is an error" );
    check( throws( { "--screenshot", "after", "soon" } ), "unreadable after is an error" );
    check( throws( { "--screenshot", "after" } ), "after without argument is an error" );

    const auto last = parse( { "--screenshot", "full", "--screenshot", "hidden" } );
    check( last.hidden && !last.full, "the last clause wins" );

    std::printf( g_failures == 0 ? "screenshot directive: all checks passed\n"
                                 : "screenshot directive: %d check(s) failed\n", g_failures );
    return g_failures == 0 ? 0 : 1;
}
