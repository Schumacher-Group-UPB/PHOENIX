#pragma once

#ifdef SFML_RENDER

/**
 * @file solver_control.hpp
 * @brief The single seam between the GUI thread and the solver thread.
 *
 * All pause and resume choreography lives here: the GUI requests a pause through
 * the shared SolverThreadState and then spins until the solver confirms it is idle,
 * so matrices and parameters can be mutated safely. Use ScopedSolverPause for any
 * such mutation.
 */

#include <chrono>
#include <mutex>
#include <thread>
#include "solver/solver.hpp"
#include "misc/solver_thread.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Result of SolverControl::scopedDisplay(): the display lock plus whether reading is allowed.
 * Converts to true when the frame may read the host mirrors; that is also true when no solver thread
 * is attached, in which case @p lock is empty.
 */
struct DisplayGuard {
    std::unique_lock<std::mutex> lock;       ///< The held display lock; released when the guard dies, or earlier through lock.unlock().
    bool                         ok = false; ///< Whether the mirrors may be read this frame.

    /**
     * @brief Whether the mirrors may be read this frame.
     * @return [bool] True when the lock was acquired or no solver thread exists.
     */
    explicit operator bool() const { return ok; }
};

/**
 * @brief Owns pause/resume coordination and the dirty-flag policy between the GUI and
 * the solver thread.
 */
class SolverControl {
   public:
    /**
     * @brief Construct with the session's parameter set and optional solver.
     * @param[in,out] system [SystemParameters&] the session's parameter set; always valid.
     * @param[in,out] solver [Solver*] the live solver, or nullptr when the session has none yet.
     */
    SolverControl( SystemParameters& system, Solver* solver ) : system_( &system ), solver_( solver ) {}

    /**
     * @brief Rebind when a session gains a solver.
     * @param[in,out] solver [Solver*] Solver to bind, or nullptr when the session has none; not owned.
     */
    void attachSolver( Solver* solver ) { solver_ = solver; }

    /**
     * @brief Rebind when a session loses its solver.
     */
    void detachSolver() { solver_ = nullptr; }

    /**
     * @brief Rebind the parameter set as well.
     *
     * A relaunch builds a fresh SystemParameters, so the old pointer dangles the
     * moment the previous session is destroyed.
     * @param[in,out] system [SystemParameters&] Parameter set to bind; must outlive this control.
     */
    void attachSystem( SystemParameters& system ) { system_ = &system; }

    /**
     * @brief Whether a solver is currently attached.
     * @return [bool] True when a solver is bound.
     */
    bool hasSolver() const { return solver_ != nullptr; }

    /**
     * @brief Attach the thread state, which arrives with the first update() call
     * rather than at construction.
     * @param[in,out] st [SolverThreadState*] Worker-thread state to bind, or nullptr; not owned.
     */
    void attachThreadState( SolverThreadState* st ) { st_ = st; }

    /**
     * @brief Tell the control whether the session's worker thread is live.
     *
     * A session has a solver before it has a worker, and during that window
     * pauseForUpdate() treats "no live thread" as "safe to mutate".
     * @param[in] running [bool] True while the worker thread is live.
     */
    void setThreadRunning( bool running ) {
        thread_running_ = running;
        if ( !running ) pause_confirmed_ = false;
    }
    /**
     * @brief Whether the session's worker thread is currently live.
     * @return [bool] True while the worker thread is live.
     */
    [[nodiscard]] bool threadRunning() const { return thread_running_; }

    /**
     * @brief The attached thread state, or nullptr.
     * @return [SolverThreadState*] The bound thread state, or nullptr.
     */
    SolverThreadState* threadState() { return st_; }

    /**
     * @brief Whether the user has requested a pause.
     * @return [bool] True when a pause was requested.
     */
    bool paused() const { return paused_; }

    /**
     * @brief User-facing pause/resume (Space key, Control window button).
     * @param[in] paused [bool] True to pause, false to resume.
     */
    void setPaused( bool paused ) {
        paused_ = paused;
        if ( !st_ ) return;
        st_->paused.store( paused_ );
        if ( !paused_ ) st_->pause_cv.notify_all();
    }

    /**
     * @brief Toggle the user-facing pause state.
     */
    void togglePaused() { setPaused( !paused_ ); }

    /**
     * @brief Requests a pause and spins until the solver thread confirms it is idle.
     * If paused_ is already set but the solver has not confirmed idleness, this
     * still waits, so a caller never mutates solver state mid-iteration. With no
     * solver there is no worker to park and nothing to race; during the build phase
     * the solver exists before its worker starts. Both cases skip the spin, which
     * would otherwise burn the whole budget and leave paused_ set. The 2 s budget is
     * generous on purpose: a whole output cadence on the wall-clock channels can
     * exceed 500 ms.
     * @return [bool] true when it auto-paused, so the caller can pass the result straight
     *         into resumeAfterUpdate(); false when no solver thread is attached or
     *         idleness could not be confirmed.
     */
    [[nodiscard]] bool pauseForUpdate() {
        if ( !st_ ) return false;
        if ( !solver_ ) return false;
        if ( !thread_running_ ) {
            pause_confirmed_ = true;
            return false;
        }
        const bool was_paused = paused_;
        if ( !was_paused ) {
            paused_ = true;
            st_->paused.store( true );
        }
        constexpr int kMaxWaitMs = 2000;
        for ( int i = 0; i < kMaxWaitMs && !st_->solver_actually_paused.load(); ++i )
            std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
        pause_confirmed_ = st_->solver_actually_paused.load();
        return !was_paused && pause_confirmed_;
    }

    /**
     * @brief Whether the solver thread confirmed it was idle during the last
     * pauseForUpdate() call.
     *
     * False when no solver thread is attached or when it did not park within the
     * wait budget. A caller about to mutate device matrices MUST check this and
     * abort otherwise (see ScopedSolverPause::confirmed()).
     * @return [bool] True when the worker acknowledged idling.
     */
    [[nodiscard]] bool pauseConfirmed() const { return pause_confirmed_; }

    /**
     * @brief Resume iff @p auto_paused is true (the value returned by pauseForUpdate()).
     * @param[in] auto_paused [bool] Value returned by pauseForUpdate(); when false nothing is resumed.
     */
    void resumeAfterUpdate( bool auto_paused ) {
        if ( !auto_paused ) return;
        paused_ = false;
        st_->paused.store( false );
        st_->pause_cv.notify_all();
    }

    /**
     * @brief Lock guarding the host display matrices, which the solver thread
     * writes in syncDisplayMatrices, cacheValues and cacheMatrices.
     *
     * Returns an unlocked guard when no solver thread is attached, so callers can
     * use one code path.
     * @return [std::unique_lock<std::mutex>] Lock on the display mutex, or an unlocked lock when no thread state is bound.
     * @warning Blocking. Only for callers that must see a consistent frame:
     * snapshot capture, project save, or a mutation already parked by
     * ScopedSolverPause. Per-frame reads on the render thread use lockDisplay().
     */
    std::unique_lock<std::mutex> displayLock() {
        if ( !st_ ) return {};
        return std::unique_lock<std::mutex>( st_->display_mutex );
    }

    /**
     * @brief Non-blocking display lock for per-frame reads on the render thread.
     *
     * The solver thread holds display_mutex across syncDisplayMatrices() plus the
     * analysis sampling, tens of milliseconds on a large grid and longer on the
     * first publish after a launch. The GUI must never wait there, so this tries for
     * std::mutex has no timed lock, so the wait is bounded by hand. The tiny
     * default absorbs a boundary that is about to release, not a whole publish
     * pass.
     * @param[in,out] lock [std::unique_lock<std::mutex>&] Lock object to acquire; left unlocked when the timeout expires.
     * @param[in] timeout [std::chrono::milliseconds] Maximum time to wait for the mutex.
     * @return [bool] true when @p lock is held, or when there is no thread state: nothing
     *         can be writing the mirrors, so reading is safe.
     * @p timeout and reports failure instead.
     * @code std::unique_lock<std::mutex> lock;
     *   if ( !ctx.solver_ctl.lockDisplay( lock ) ) return; // skip this frame
     * @endcode
     */
    bool lockDisplay( std::unique_lock<std::mutex>& lock,
                      std::chrono::milliseconds timeout = std::chrono::milliseconds( 1 ) ) {
        if ( !st_ ) return true;
        lock = std::unique_lock<std::mutex>( st_->display_mutex, std::defer_lock );
        if ( lock.try_lock() ) return true;
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while ( std::chrono::steady_clock::now() < deadline ) {
            std::this_thread::sleep_for( std::chrono::microseconds( 200 ) );
            if ( lock.try_lock() ) return true;
        }
        return false;
    }

    /**
     * @brief RAII form of lockDisplay(): `const auto guard = ctl.scopedDisplay(); if ( !guard ) return;`.
     * @param[in] timeout [std::chrono::milliseconds] Maximum time to wait for the mutex.
     * @return [DisplayGuard] The guard; it converts to false when the lock could not be taken in time.
     */
    DisplayGuard scopedDisplay( std::chrono::milliseconds timeout = std::chrono::milliseconds( 1 ) ) {
        DisplayGuard g;
        g.ok = lockDisplay( g.lock, timeout );
        return g;
    }

    /**
     * @brief Tells the solver that kernel parameters changed.
     * @note Call under ScopedSolverPause. No-op without a solver: there is no
     * execution plan to re-record, and the edited parameters are picked up when one
     * is next created.
     */
    void markParametersDirty() {
        if ( !solver_ ) return;
        solver_->parameters_are_dirty = true;
    }

    /**
     * @brief Debounced variant of markParametersDirty().
     *
     * A baked parameter being dragged would otherwise recompile per change. With
     * baking on the dirty flag is deferred until the edits settle (~250 ms); with
     * baking off a re-record is cheap, so it fires immediately. The settle check
     * runs from the GUI frame loop (pollDebouncedDirty). Call under
     * ScopedSolverPause like markParametersDirty.
     * `bake_parameters` is read off the session's SystemParameters rather than off
     * the solver, so the debounce policy is defined even with no solver attached.
     */
    void markParametersDirtyDebounced() {
        if ( !system_->bake_parameters ) {
            markParametersDirty();
            return;
        }
        last_edit_ = std::chrono::steady_clock::now();
        dirty_pending_ = true;
    }

    /**
     * @brief Fires the deferred dirty flag once the edits settled.
     * The pending flag clears either way: without a solver there is nothing to mark
     * dirty, and leaving it set would fire against a later solver.
     * @return [bool] true when it fired.
     * @note Call once per GUI frame, after the windows rendered.
     */
    bool pollDebouncedDirty() {
        if ( !dirty_pending_ ) return false;
        if ( std::chrono::steady_clock::now() - last_edit_ < kDebounceDelay ) return false;
        dirty_pending_ = false;
        if ( !solver_ ) return false;
        solver_->parameters_are_dirty.store( true );
        return true;
    }

   private:
    SystemParameters*  system_ = nullptr; ///< always valid
    Solver*            solver_ = nullptr; ///< null while a session has no solver
    SolverThreadState* st_     = nullptr; ///< attached thread state, or null
    bool               paused_ = false;   ///< user-requested pause state
    bool               thread_running_ = false; ///< session's worker thread is live

    static constexpr std::chrono::milliseconds kDebounceDelay{ 250 }; ///< settle time before the deferred dirty fires
    std::chrono::steady_clock::time_point last_edit_{};              ///< time of the most recent debounced edit
    bool dirty_pending_ = false;                                     ///< a deferred dirty flag is waiting
    bool pause_confirmed_ = false;                                   ///< whether the last pauseForUpdate() saw the solver park
};

/**
 * @brief RAII guard for "pause solver -> mutate parameters/matrices -> resume".
 */
class ScopedSolverPause {
   public:
    /**
     * @brief Pause (if needed) for the guard's lifetime.
     * @param[in,out] ctl [SolverControl&] Control to pause; must outlive the guard.
     */
    explicit ScopedSolverPause( SolverControl& ctl ) : ctl_( ctl ), auto_paused_( ctl.pauseForUpdate() ), confirmed_( ctl.pauseConfirmed() ) {}

    /**
     * @brief Whether the solver thread confirmed it was idle before the mutation.
     * @return [bool] True when the worker confirmed it was idle.
     */
    [[nodiscard]] bool confirmed() const { return confirmed_; }

    /**
     * @brief Resume iff this guard was the one that auto-paused.
     */
    ~ScopedSolverPause() { ctl_.resumeAfterUpdate( auto_paused_ ); }

    /**
     * @brief Non-copyable: the guard owns a pause that is released exactly once.
     */
    ScopedSolverPause( const ScopedSolverPause& ) = delete;
    /**
     * @brief Non-copyable: the guard owns a pause that is released exactly once.
     */
    ScopedSolverPause& operator=( const ScopedSolverPause& ) = delete;

   private:
    SolverControl& ctl_;         ///< the control this guard pauses.
    bool           auto_paused_; ///< whether this guard performed the pause.
    bool           confirmed_;   ///< whether the solver confirmed idleness
};

}

#endif
