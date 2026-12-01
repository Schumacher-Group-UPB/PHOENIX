/**
 * @file event_timeline_test.cpp
 * @brief Checks the EventTimeline (approximate and exact `at` events, percentages, cadence ticks,
 * dt changes, merging) and, with the built executable, that `at` dumps land where they should.
 * @note The executable checks are skipped with a notice when it is missing.
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "system/event_timeline.hpp"

#ifndef PHOENIX_TEST_EXE
    #define PHOENIX_TEST_EXE "PHOENIX_GUI"
#endif

namespace {

int g_failures = 0; ///< Number of failed checks.
int g_checks   = 0; ///< Number of checks run.

/**
 * @brief Records one check.
 * @param[in] ok [bool] Condition that must hold.
 * @param[in] what [const std::string&] Description printed on failure.
 */
void check( bool ok, const std::string& what ) {
    ++g_checks;
    if ( ok ) return;
    ++g_failures;
    std::printf( "FAIL: %s\n", what.c_str() );
}

constexpr double kInf = std::numeric_limits<double>::infinity(); ///< "No exact event".

using PHOENIX::AtTime;
using PHOENIX::CadenceUnit;
using PHOENIX::Cadence;
using PHOENIX::EventTimeline;
using PHOENIX::OutputChannel;
using PHOENIX::OutputSchedule;

/**
 * @brief Builds a timeline over @p schedule with no dump list and no dt schedule.
 * @param[in,out] tl [EventTimeline&] Timeline to fill.
 * @param[in] schedule [const OutputSchedule&] Channel cadences and `at` lists.
 * @param[in] t_max [double] End time in ps.
 * @param[in] dt [double] Timestep in ps.
 * @param[in] keep_stability [bool] Keep the default stability events; otherwise that channel is switched off so it does not mask the checks.
 */
void build( EventTimeline& tl, OutputSchedule schedule, double t_max = 100.0, double dt = 0.1, bool keep_stability = false ) {
    if ( !keep_stability ) schedule.disable( OutputChannel::Stability );
    tl.reset( 0.0 );
    tl.sync( schedule, {}, {}, t_max, dt, 0.0 );
}

/**
 * @brief An approximate `at` list fires once at the first step past each time and never reports an exact time.
 */
void testApproximateAt() {
    OutputSchedule s;
    s.setAt( OutputChannel::Stats, { { 5.0, false, false }, { 12.3, false, false } } );
    EventTimeline tl;
    build( tl, s );
    const std::uint32_t stats = PHOENIX::channelConsumer( OutputChannel::Stats );
    check( tl.nextExactTime() == kInf, "approximate events report no exact time" );
    check( tl.advance( 4.9 ) == 0, "nothing before the first time" );
    check( ( tl.advance( 5.014 ) & stats ) != 0, "fires at the first step past 5 ps" );
    check( tl.advance( 5.1 ) == 0, "fires only once" );
    check( ( tl.advance( 12.4 ) & stats ) != 0, "second time fires at the step past 12.3 ps" );
    check( tl.advance( 99.0 ) == 0, "no further events" );
}

/**
 * @brief Approximate events and ticks are reported to the batch planner by time, stability-only ones are not, and an event at `t_max` waits for the end of the run.
 */
void testApproximateBoundary() {
    OutputSchedule s;
    s.setAt( OutputChannel::Stats, { { 5.0, false, false }, { 12.3, false, false }, { 100.0, true, false } } );
    EventTimeline tl;
    build( tl, s );
    check( std::fabs( tl.nextApproximateTime() - 5.0 ) < 1e-12, "the next approximate event is reported" );
    tl.advance( 5.02 );
    check( std::fabs( tl.nextApproximateTime() - 12.3 ) < 1e-12, "it moves on after the event fired" );
    check( tl.nextExactTime() == kInf, "approximate events are not exact boundaries" );
    check( tl.advance( 99.99 ) == PHOENIX::channelConsumer( OutputChannel::Stats ), "the 12.3 ps event fired; the 100% event waits" );
    check( ( tl.advance( 100.0 ) & PHOENIX::channelConsumer( OutputChannel::Stats ) ) != 0, "the 100% event fires when the run has ended" );

    OutputSchedule ticks;
    ticks.set( OutputChannel::Gui, Cadence{ 5.0, CadenceUnit::Picoseconds, true, false } );
    EventTimeline tt;
    build( tt, ticks );
    check( std::fabs( tt.nextApproximateTime() - 5.0 ) < 1e-12, "an approximate tick is reported" );
    tt.advance( 5.04 );
    check( std::fabs( tt.nextApproximateTime() - 10.0 ) < 1e-12, "and moves to the next grid point" );

    OutputSchedule stability;
    EventTimeline st;
    build( st, stability, 100.0, 0.1, true );
    check( st.nextApproximateTime() == kInf, "the default stability events set no boundary" );
}

/**
 * @brief An exact `at` list reports its time and fires when a step lands within tolerance.
 */
void testExactAt() {
    OutputSchedule s;
    s.setAt( OutputChannel::Points, { { 12.3, false, true } } );
    EventTimeline tl;
    build( tl, s );
    check( std::fabs( tl.nextExactTime() - 12.3 ) < 1e-12, "exact event is reported" );
    check( tl.advance( 12.2 ) == 0, "not fired before landing" );
    check( ( tl.advance( 12.3 - 1e-13 ) & PHOENIX::channelConsumer( OutputChannel::Points ) ) != 0, "fires when landed within float tolerance" );
    check( tl.nextExactTime() == kInf, "exact event retires after firing" );
}

/**
 * @brief Percentages resolve against `t_max`, and an edit of `t_max` rebuilds them.
 */
void testPercent() {
    OutputSchedule s;
    s.setAt( OutputChannel::Cuts, { { 50.0, true, true } } );
    EventTimeline tl;
    build( tl, s, 200.0 );
    check( std::fabs( tl.nextExactTime() - 100.0 ) < 1e-9, "50% of 200 ps is 100 ps" );
    tl.sync( s, {}, {}, 300.0, 0.1, 0.0 );
    check( std::fabs( tl.nextExactTime() - 150.0 ) < 1e-9, "a new t_max re-resolves the percentage" );
}

/**
 * @brief The stability channel starts with its default list at 5, 10, 50 and 100 percent, approximate.
 */
void testStabilityDefault() {
    OutputSchedule s;
    EventTimeline tl;
    build( tl, s, 100.0, 0.1, true );
    const std::uint32_t stab = PHOENIX::channelConsumer( OutputChannel::Stability );
    check( tl.entries().size() == 4, "four default stability events" );
    check( tl.nextExactTime() == kInf, "the default stability events are approximate" );
    check( ( tl.advance( 5.0 ) & stab ) != 0, "5%" );
    check( ( tl.advance( 10.2 ) & stab ) != 0, "10%" );
    check( ( tl.advance( 50.0 ) & stab ) != 0, "50%" );
    check( ( tl.advance( 100.0 ) & stab ) != 0, "100%" );
    s.disable( OutputChannel::Stability );
    EventTimeline off;
    build( off, s, 100.0 );
    check( off.entries().empty(), "`never` clears the default list" );
}

/**
 * @brief The snapshot channel has no default events and does not inherit the global cadence; an `at` list fires once.
 */
void testSnapshotChannel() {
    OutputSchedule s;
    s.disable( OutputChannel::Stability );
    check( !s.effective( OutputChannel::Snapshot ).enabled, "snapshot does not inherit the global cadence" );
    EventTimeline none;
    build( none, s, 100.0 );
    check( none.entries().empty(), "no snapshot events by default" );
    s.setAt( OutputChannel::Snapshot, { { 10.0, false, false }, { 50.0, false, true } } );
    EventTimeline tl;
    build( tl, s, 100.0 );
    const std::uint32_t snap = PHOENIX::channelConsumer( OutputChannel::Snapshot );
    check( tl.advance( 5.0 ) == 0, "nothing before the first time" );
    check( ( tl.advance( 10.2 ) & snap ) != 0, "10 ps fires" );
    check( ( tl.advance( 10.4 ) & snap ) == 0, "an event fires once" );
    check( ( tl.advance( 50.0 ) & snap ) != 0, "50 ps fires" );
}

/**
 * @brief Cadence ticks sit on a grid from the start; approximate ticks never report an exact time, exact ones do.
 */
void testCadenceTicks() {
    OutputSchedule s;
    s.set( OutputChannel::Gui, Cadence{ 5.0, CadenceUnit::Picoseconds, true, false } );
    EventTimeline tl;
    build( tl, s );
    const std::uint32_t gui = PHOENIX::channelConsumer( OutputChannel::Gui );
    check( tl.nextExactTime() == kInf, "approximate cadence adds no exact time" );
    check( tl.advance( 4.0 ) == 0, "no tick yet" );
    check( ( tl.advance( 5.04 ) & gui ) != 0, "tick at the first step past 5 ps" );
    check( tl.advance( 9.9 ) == 0, "next tick is the grid point 10 ps, not 5.04 + 5" );
    check( ( tl.advance( 10.01 ) & gui ) != 0, "tick at 10 ps" );
    check( ( tl.advance( 22.0 ) & gui ) != 0, "a late step fires once and skips to the next grid point" );
    check( tl.advance( 24.9 ) == 0, "next tick is 25 ps" );

    s.set( OutputChannel::Gui, Cadence{ 5.0, CadenceUnit::Picoseconds, true, true } );
    EventTimeline ex;
    build( ex, s );
    check( std::fabs( ex.nextExactTime() - 5.0 ) < 1e-12, "exact cadence reports its tick" );
    ex.advance( 5.0 );
    check( std::fabs( ex.nextExactTime() - 10.0 ) < 1e-12, "exact tick advances by one period" );
}

/**
 * @brief A step that lands just short of a tick, inside the landing tolerance but outside a relative 1e-9 of the period, fires it once and moves on.
 * @details Mirrors a 2048^2 benchmark run: dt = 0.0011932579 ps with a cadence of 75 * dt_exact = 0.0894943426 ps lands 1e-10 ps short of the tick.
 */
void testTickLandingShortOfGrid() {
    constexpr double dt = 0.0011932579;
    constexpr double period = 0.0894943426;
    OutputSchedule s;
    s.set( OutputChannel::Gui, Cadence{ period, CadenceUnit::Picoseconds, true, false } );
    EventTimeline tl;
    build( tl, s, 300 * dt, dt );
    const std::uint32_t gui = PHOENIX::channelConsumer( OutputChannel::Gui );
    const double landed = 75 * dt;
    check( landed < period && period - landed < EventTimeline::landingTolerance( period ), "the step lands short of the tick, within tolerance" );
    check( ( tl.advance( landed ) & gui ) != 0, "the tick fires" );
    check( tl.advance( landed ) == 0, "it does not fire again at the same time" );
    check( tl.nextApproximateTime() > landed + EventTimeline::landingTolerance( landed ), "the next tick lies beyond the landing tolerance" );
    check( std::fabs( tl.nextApproximateTime() - 2 * period ) < 1e-12, "and is the following grid point" );
}

/**
 * @brief Walltime and iteration cadences stay out of the timeline.
 */
void testDynamicCadences() {
    OutputSchedule s;
    s.set( OutputChannel::Gui, Cadence{ 0.5, CadenceUnit::Seconds, true } );
    s.set( OutputChannel::Stats, Cadence{ 10.0, CadenceUnit::Iterations, true } );
    EventTimeline tl;
    build( tl, s, 100.0, 0.1, true );
    check( tl.nextExactTime() == kInf, "walltime and iteration cadences add no event" );
    check( tl.advance( 50.0 ) == PHOENIX::channelConsumer( OutputChannel::Stability ), "only the default stability events fire" );
}

/**
 * @brief dt-schedule changes are exact events, and the file-output dump has its own consumer bit.
 */
void testDtChangesAndDump() {
    OutputSchedule s;
    EventTimeline tl;
    tl.reset( 0.0 );
    s.disable( OutputChannel::Stability );
    tl.sync( s, { { 40.0, false, false } }, { { 0.0, 0.5 }, { 30.0, 0.01 } }, 100.0, 0.1, 0.0 );
    check( std::fabs( tl.nextExactTime() - 30.0 ) < 1e-12, "dt change is an exact event; a change at t = 0 is not" );
    check( ( tl.advance( 30.0 ) & PHOENIX::kDtChangeConsumer ) != 0, "dt change fires on landing" );
    check( tl.nextExactTime() == kInf, "dump events are approximate" );
    check( ( tl.advance( 40.2 ) & PHOENIX::kDumpConsumer ) != 0, "dump fires at the first step past its time" );
}

/**
 * @brief Exact events closer than a hundredth of dt merge into one; equal times merge silently.
 */
void testMerge() {
    OutputSchedule s;
    s.setAt( OutputChannel::Gui, { { 10.0, false, true }, { 10.0001, false, true } } );
    s.setAt( OutputChannel::Points, { { 10.0, false, true } } );
    EventTimeline tl;
    build( tl, s, 100.0, 0.1 );
    check( tl.mergedCount() == 1, "one close pair merged" );
    const std::uint32_t both = PHOENIX::channelConsumer( OutputChannel::Gui ) | PHOENIX::channelConsumer( OutputChannel::Points );
    check( tl.advance( 10.0 ) == both, "the merged event serves every consumer" );
}

/**
 * @brief Editing a cadence mid-run restarts its grid at the current time.
 */
void testLiveEdit() {
    OutputSchedule s;
    s.set( OutputChannel::Gui, Cadence{ 5.0, CadenceUnit::Picoseconds, true, false } );
    EventTimeline tl;
    build( tl, s );
    tl.advance( 7.0 );
    s.set( OutputChannel::Gui, Cadence{ 2.0, CadenceUnit::Picoseconds, true, false } );
    tl.sync( s, {}, {}, 100.0, 0.1, 7.0 );
    check( tl.advance( 8.9 ) == 0, "the new cadence counts from the edit" );
    check( ( tl.advance( 9.0 ) & PHOENIX::channelConsumer( OutputChannel::Gui ) ) != 0, "first tick of the new cadence at edit time + period" );
}

/**
 * @brief Path of the executable under test.
 * @return [std::filesystem::path] `PHOENIX_TEST_EXE` from the environment, else the build's executable.
 */
std::filesystem::path exePath() {
    if ( const char* env = std::getenv( "PHOENIX_TEST_EXE" ) ) return env;
    std::filesystem::path p = PHOENIX_TEST_EXE;
    if ( !std::filesystem::exists( p ) && std::filesystem::exists( p.string() + ".exe" ) ) p = p.string() + ".exe";
    return p;
}

/**
 * @brief Runs the executable headless on a small system with the given extra arguments.
 * @param[in] args [const std::string&] Extra command line, appended after the common arguments.
 * @param[in] scratch [const std::filesystem::path&] Workspace directory for the output and the log.
 * @return [int] Exit status.
 */
int runSmall( const std::string& args, const std::filesystem::path& scratch ) {
    std::filesystem::remove_all( scratch / "out" );
    const std::string cmd = "\"\"" + exePath().string() + "\" -headless --system nlse2d --N 64 --time 20 --path \"" +
                            ( scratch / "out" ).string() + "/\" " + args + " > \"" + ( scratch / "run.log" ).string() + "\" 2>&1\"";
    return std::system( cmd.c_str() );
}

/**
 * @brief Whether any file under @p dir has a name that starts with @p prefix.
 * @param[in] dir [const std::filesystem::path&] Directory to search recursively.
 * @param[in] prefix [const std::string&] File name prefix.
 * @return [bool] true when such a file exists.
 */
bool hasFile( const std::filesystem::path& dir, const std::string& prefix ) {
    if ( !std::filesystem::exists( dir ) ) return false;
    for ( const auto& e : std::filesystem::recursive_directory_iterator( dir ) )
        if ( e.is_regular_file() && e.path().filename().string().rfind( prefix, 0 ) == 0 ) return true;
    return false;
}

/**
 * @brief Regression for the stale boundary: with batching on, a second `at` time was overshot by one batch.
 * @param[in] scratch [const std::filesystem::path&] Workspace directory.
 */
void testAtLandsUnderBatching( const std::filesystem::path& scratch ) {
    check( runSmall( "--process output psi at 5ps 12.3ps exactly", scratch ) == 0, "exact `at` run succeeds" );
    check( hasFile( scratch / "out", "psi_at_5.000000" ), "exact: the 5 ps dump lands on 5 ps" );
    check( hasFile( scratch / "out", "psi_at_12.300000" ), "exact: the 12.3 ps dump lands on 12.3 ps with batch auto" );

    check( runSmall( "--solver RK4 --time 20 step 0.037 --process output psi at 5ps 12.3ps", scratch ) == 0, "approximate `at` run succeeds" );
    check( hasFile( scratch / "out", "psi_at_5.032" ) && hasFile( scratch / "out", "psi_at_12.321" ) && !hasFile( scratch / "out", "psi_at_12.300000" ),
           "approximate: each dump is written at the first step at or past its time (step 136 and 333 of dt 0.037), with batch auto" );
}

}

/**
 * @brief Runs the timeline unit checks and, when the executable exists, the end-to-end `at` checks.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testApproximateAt();
    testApproximateBoundary();
    testExactAt();
    testPercent();
    testStabilityDefault();
    testSnapshotChannel();
    testCadenceTicks();
    testTickLandingShortOfGrid();
    testDynamicCadences();
    testDtChangesAndDump();
    testMerge();
    testLiveEdit();

    const std::filesystem::path exe = exePath();
    if ( std::filesystem::exists( exe ) ) {
        const std::filesystem::path scratch = std::filesystem::temp_directory_path() / "phoenix_event_timeline_test";
        std::filesystem::create_directories( scratch );
        testAtLandsUnderBatching( scratch );
        std::filesystem::remove_all( scratch );
    } else {
        std::printf( "NOTICE: executable '%s' not found; end-to-end checks skipped\n", exe.string().c_str() );
    }
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
