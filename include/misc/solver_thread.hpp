#pragma once
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <cstddef>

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

    std::atomic<bool>   solver_actually_paused { false }; ///< Set by the solver thread while it is actually blocked in pause_cv.wait().

    std::mutex              pause_mutex; ///< Pause notification; the solver blocks here while paused.
    std::condition_variable pause_cv; ///< Signalled to wake the solver thread when `paused` is cleared or `stop` is set.

    std::mutex              display_mutex; ///< Protects host matrix data: the solver holds it during syncDisplayMatrices/cacheValues/cacheMatrices, the GUI during updatePanel/blitPanel.

    std::atomic<double> display_t         { 0.0 }; ///< Display scalars; solver writes, GUI reads.
    std::atomic<size_t> display_iteration { 0   }; ///< Solver iteration number last published for display.
    std::atomic<double> display_elapsed   { 0.0 }; ///< Wall-clock seconds elapsed in the run, last published for display.

    std::atomic<size_t> display_mirror_serial { 0 }; ///< Bumped each time the host display mirrors were refreshed. @note Unlike display_iteration, this changes only when the pixels the panels read actually changed, so the GUI rebuilds a texture once per published frame rather than per rendered frame.
};

}
