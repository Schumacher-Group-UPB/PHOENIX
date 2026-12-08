#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <condition_variable>
#include <cstddef>
#include <thread>

/**
 * @file solver_thread.hpp
 * @brief Shared state between the solver thread and the GUI thread.
 */

namespace PHOENIX {

/**
 * @brief Handshake and display state shared across the solver/GUI thread boundary.
 * @note Fields are written by one thread and read by the other; the atomics are lock-free flags
 * and scalars, the mutexes guard the non-atomic host data and the pause handshake.
 */
struct SolverThreadState {
    std::atomic<bool>   paused  { false }; ///< Control flags (GUI writes, solver reads).
    std::atomic<bool>   stop    { false }; ///< Set by the GUI to request that the solver thread exit its loop.

    std::atomic<double> hold_at_t         { -1.0 }; ///< Simulation time in ps at which the solver parks itself (hold), or negative for none. One-shot: cleared when reached.
    std::atomic<size_t> hold_at_iteration { 0 };    ///< Iteration count at which the solver parks itself (hold), or 0 for none. One-shot: cleared when reached.
    std::atomic<bool>   hold              { false }; ///< Set by the solver thread when it reached hold_at_t / hold_at_iteration and parked, with the display mirrors refreshed for that exact point. The owner clears it and notifies pause_cv to let the run continue. @note Separate from `paused`, which the GUI clears every frame.

    std::atomic<double> max_sim_ps_per_second { 0.0 }; ///< Upper bound on the simulated time advanced per wall-clock second [ps/s], or 0 for unthrottled. Written by the GUI at any time; the solver thread reads it once per iteration, so a change takes effect on the next step and an unthrottled run pays only that atomic load.

    std::atomic<bool>   solver_actually_paused { false }; ///< Set by the solver thread while it is actually blocked in pause_cv.wait().

    std::mutex              pause_mutex; ///< Pause notification; the solver blocks here while paused.
    std::condition_variable pause_cv; ///< Signalled to wake the solver thread when `paused` is cleared or `stop` is set.

    std::mutex              display_mutex; ///< Protects host matrix data: the solver holds it during syncDisplayMatrices/cacheValues/cacheMatrices, the GUI during updatePanel/blitPanel.

    std::atomic<double> display_t         { 0.0 }; ///< Display scalars; solver writes, GUI reads.
    std::atomic<size_t> display_iteration { 0   }; ///< Solver iteration number last published for display.
    std::atomic<double> display_elapsed   { 0.0 }; ///< Wall-clock seconds elapsed in the run, last published for display.

    std::atomic<bool>   level_display_wanted { true }; ///< Whether a visible view draws the refined levels, so the solver thread copies their atlases with each display refresh (Solver::syncLevelDisplay()). The GUI writes it every frame; true until the first frame decides, so the first published mirror is complete. Irrelevant without refinement zones.

    std::atomic<size_t> display_mirror_serial { 0 }; ///< Bumped each time the host display mirrors were refreshed. @note Unlike display_iteration, this changes only when the pixels the panels read actually changed, so the GUI rebuilds a texture once per published frame rather than per rendered frame.

    /**
     * @brief Paces the solver thread to `max_sim_ps_per_second`; call once after every iteration.
     * With no cap set this is a single atomic load and `next` is left untouched. With a cap, the
     * call sleeps until `next`, one period of `simulated_ps / max_sim_ps_per_second` after the previous deadline, in
     * slices short enough to notice a pause or stop request, which are not signalled on `pause_cv` when they are
     * raised. A run that falls behind its deadline is not given a burst to catch up: the schedule restarts from the
     * current time.
     * @param[in,out] next [std::chrono::steady_clock::time_point&] Deadline of the next iteration; updated here.
     * @param[in] simulated_ps [double] Simulation time the iteration just advanced [ps].
     */
    void throttle( std::chrono::steady_clock::time_point& next, double simulated_ps ) {
        const double limit = max_sim_ps_per_second.load( std::memory_order_relaxed );
        if ( limit <= 0.0 ) return;
        using Clock = std::chrono::steady_clock;
        const auto period = std::chrono::duration_cast<Clock::duration>( std::chrono::duration<double>( simulated_ps / limit ) );
        const auto now    = Clock::now();
        next              = next + period < now ? now : next + period;
        constexpr auto kSlice = std::chrono::milliseconds( 2 );
        for ( auto t = Clock::now(); t < next && !stop.load() && !paused.load(); t = Clock::now() )
            std::this_thread::sleep_for( std::min<Clock::duration>( kSlice, next - t ) );
    }
};

}
