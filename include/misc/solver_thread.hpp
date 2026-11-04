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
 * @brief Handshake and display state shared across the solver/GUI thread
 *        boundary.
 *
 * All fields are written by one thread and read by the other; the atomics are
 * lock-free flags/scalars and the mutexes guard the non-atomic host data and the
 * pause handshake.
 */
struct SolverThreadState {
    /** @brief Control flags (GUI writes, solver reads). */
    std::atomic<bool>   paused  { false };
    std::atomic<bool>   stop    { false };

    /**
     * @brief Set by the solver thread when it is actually blocked in pause_cv.wait().
     * The GUI can spin-wait on this before writing host matrices.
     */
    std::atomic<bool>   solver_actually_paused { false };

    /** @brief Pause notification — the solver blocks here while paused. */
    std::mutex              pause_mutex;
    std::condition_variable pause_cv;

    /**
     * @brief Protects host matrix data: the solver holds it during
     * syncDisplayMatrices/cacheValues/cacheMatrices, the GUI during
     * updatePanel/blitPanel.
     */
    std::mutex              display_mutex;

    /** @brief Display scalars — solver writes, GUI reads. */
    std::atomic<double> display_t         { 0.0 };
    std::atomic<size_t> display_iteration { 0   };
    std::atomic<double> display_elapsed   { 0.0 };

    /**
     * @brief Bumped once every time the host display mirrors were refreshed
     * (i.e. immediately after syncDisplayMatrices()). Unlike display_iteration,
     * which advances whenever ANY output channel is serviced, this changes only
     * when the pixels the panels read actually changed — so the GUI can rebuild
     * a panel texture once per published frame instead of once per rendered
     * frame.
     */
    std::atomic<size_t> display_mirror_serial { 0 };
};

} // namespace PHOENIX
