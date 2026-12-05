/**
 * @file solver_throttle_test.cpp
 * @brief Checks SolverThreadState::throttle: an unthrottled call returns at once, a capped one paces the
 * iterations, a stop or pause request cuts the wait short, and a late iteration is not followed by a burst.
 * @note Header-only dependency; no solver or device is created.
 */

#include <chrono>
#include <cstdio>
#include <string>

#include "misc/solver_thread.hpp"

namespace {

int g_failures = 0; ///< Number of failed checks.

/**
 * @brief Records one check.
 * @param[in] ok [bool] Condition that must hold.
 * @param[in] what [const std::string&] Description printed on failure.
 */
void check( bool ok, const std::string& what ) {
    if ( ok ) return;
    ++g_failures;
    std::printf( "FAIL: %s\n", what.c_str() );
}

using Clock = std::chrono::steady_clock;

/**
 * @brief Wall seconds spent in @p calls consecutive throttle() calls.
 * @param[in,out] st [PHOENIX::SolverThreadState&] State whose cap is applied.
 * @param[in] calls [int] Number of simulated iterations.
 * @param[in] step_ps [double] Simulation time each iteration advances [ps].
 * @return [double] Elapsed wall time in seconds.
 */
double timeCalls( PHOENIX::SolverThreadState& st, int calls, double step_ps = 1.0 ) {
    auto       next = Clock::now();
    const auto t0   = Clock::now();
    for ( int i = 0; i < calls; ++i ) st.throttle( next, step_ps );
    return std::chrono::duration<double>( Clock::now() - t0 ).count();
}

}

/**
 * @brief Runs the throttle checks and returns non-zero on any failure.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    PHOENIX::SolverThreadState st;

    check( timeCalls( st, 1000 ) < 0.05, "uncapped: 1000 calls return immediately" );

    st.max_sim_ps_per_second.store( 100.0 );
    const double paced = timeCalls( st, 20 );
    check( paced >= 0.18 && paced < 0.5, "100 ps/s at 1 ps per step: 20 iterations take about 0.2 s (took " + std::to_string( paced ) + ")" );

    st.max_sim_ps_per_second.store( 1.0 );
    st.stop.store( true );
    check( timeCalls( st, 3, 1.0 ) < 0.2, "a stop request interrupts the wait" );
    st.stop.store( false );
    st.paused.store( true );
    check( timeCalls( st, 3, 1.0 ) < 0.2, "a pause request interrupts the wait" );
    st.paused.store( false );

    st.max_sim_ps_per_second.store( 200.0 );
    auto next = Clock::now() - std::chrono::seconds( 10 );
    st.throttle( next, 0.01 );
    check( next > Clock::now() - std::chrono::seconds( 1 ), "a late iteration restarts the schedule instead of bursting" );

    if ( g_failures == 0 ) std::printf( "solver_throttle_test: all checks passed\n" );
    return g_failures == 0 ? 0 : 1;
}
