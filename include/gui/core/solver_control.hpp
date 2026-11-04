#pragma once

#ifdef SFML_RENDER

/**
 * @file solver_control.hpp
 * @brief The single seam between the GUI thread and the solver thread.
 *
 * All pause/resume choreography lives here: the GUI requests a pause via the
 * shared SolverThreadState, then spins until the solver thread confirms it is
 * idle (solver_actually_paused) so matrices and parameters can be mutated
 * safely. Use ScopedSolverPause for any such mutation.
 */

#include <chrono>
#include <mutex>
#include <thread>
#include "solver/solver.hpp"
#include "misc/solver_thread.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Owns pause/resume coordination and the dirty-flag policy between the GUI and
 * the solver thread.
 */
class SolverControl {
   public:
    /**
     * @brief Construct with the session's parameter set and optional solver.
     *
     * @param system the session's parameter set; always valid.
     * @param solver the live solver, or nullptr when the session has none yet.
     */
    SolverControl( SystemParameters& system, Solver* solver ) : system_( &system ), solver_( solver ) {}

    /** @brief Rebind when a session gains a solver. */
    void attachSolver( Solver* solver ) { solver_ = solver; }

    /** @brief Rebind when a session loses its solver. */
    void detachSolver() { solver_ = nullptr; }

    /**
     * @brief Rebind the parameter set as well. A relaunch builds a FRESH
     * SystemParameters (init() is only a partial reset, so a session never
     * reuses one), which means the old pointer dangles the moment the previous
     * session is destroyed. Only markParametersDirtyDebounced() reads it, but
     * that is enough.
     */
    void attachSystem( SystemParameters& system ) { system_ = &system; }

    /** @brief Whether a solver is currently attached. */
    bool hasSolver() const { return solver_ != nullptr; }

    /**
     * @brief Attach the thread state, which arrives with the first update() call
     * rather than at construction.
     */
    void attachThreadState( SolverThreadState* st ) { st_ = st; }

    /**
     * @brief Tell the control whether the session's worker thread is live.
     *
     * A session has a solver BEFORE it has a worker: a launch builds and
     * initializes the solver, runs the per-session registry rebuild, and only
     * then starts the thread. During that window there is nothing to park and
     * `solver_actually_paused` will never be set — pauseForUpdate() therefore
     * treats "no live thread" as "safe to mutate, nothing to wait for".
     */
    void setThreadRunning( bool running ) {
        thread_running_ = running;
        if ( !running ) pause_confirmed_ = false;
    }
    /** @brief Whether the session's worker thread is currently live. */
    [[nodiscard]] bool threadRunning() const { return thread_running_; }

    /** @brief The attached thread state, or nullptr. */
    SolverThreadState* threadState() { return st_; }

    /** @brief Whether the user has requested a pause. */
    bool paused() const { return paused_; }

    /** @brief User-facing pause/resume (Space key, Control window button). */
    void setPaused( bool paused ) {
        paused_ = paused;
        if ( !st_ ) return;
        st_->paused.store( paused_ );
        if ( !paused_ ) st_->pause_cv.notify_all();
    }

    /** @brief Toggle the user-facing pause state. */
    void togglePaused() { setPaused( !paused_ ); }

    /**
     * @brief Request a pause and spin until the solver thread confirms it is idle.
     *
     * Returns true when it auto-paused, so the caller can pass the result
     * straight into resumeAfterUpdate(). When the GUI had already requested a
     * pause (paused_==true) but the solver has not yet confirmed idleness, this
     * still waits for the confirmation before returning so callers never mutate
     * solver state while it is mid-iteration. Returns false when no solver
     * thread is attached or idleness could not be confirmed.
     */
    [[nodiscard]] bool pauseForUpdate() {
        if ( !st_ ) return false;
        // No solver -> no worker thread to park, and nothing it could be racing
        // us for. Without this the spin below would wait out its full 500 ms
        // timeout on every edit after a stop, since solver_actually_paused is
        // left false by the thread that exited.
        if ( !solver_ ) return false;
        // Build phase: the solver exists but its worker thread has not been
        // started yet (applyLaunch: initializeSolver -> onSessionLaunched ->
        // startThread). Nothing is iterating, so a mutation is safe and there is
        // nothing to wait for; the spin below would otherwise burn its full
        // kMaxWaitMs budget on every launch (and leave paused_ stuck true).
        if ( !thread_running_ ) {
            pause_confirmed_ = true;
            return false;
        }
        const bool was_paused = paused_;
        if ( !was_paused ) {
            paused_ = true;
            st_->paused.store( true );
        }
        // Wait for the solver thread to confirm it is parked. A long in-flight
        // step (a whole output cadence on the wall-clock channels) can exceed
        // the old 500 ms budget; the bound is generous so a slow but healthy
        // step still settles. Callers read pauseConfirmed() and refuse to
        // mutate device state when it never settled.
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
     * False when no solver thread is attached, or when it did not park within
     * the wait budget. A caller that is about to mutate device matrices MUST
     * check this and abort otherwise (see ScopedSolverPause::confirmed()).
     */
    [[nodiscard]] bool pauseConfirmed() const { return pause_confirmed_; }

    /** @brief Resume iff @p auto_paused is true (the value returned by pauseForUpdate()). */
    void resumeAfterUpdate( bool auto_paused ) {
        if ( !auto_paused ) return;
        paused_ = false;
        st_->paused.store( false );
        st_->pause_cv.notify_all();
    }

    /**
     * @brief Lock guarding the host display matrices (written by the solver thread in
     * syncDisplayMatrices/cacheValues/cacheMatrices). Returns an unlocked guard
     * when no solver thread is attached, so callers can use one code path.
     *
     * BLOCKING — only for callers that must see a consistent frame (snapshot
     * capture, project save, or a mutation already parked by ScopedSolverPause).
     * Per-frame display reads on the render thread use lockDisplay() below.
     */
    std::unique_lock<std::mutex> displayLock() {
        if ( !st_ ) return {};
        return std::unique_lock<std::mutex>( st_->display_mutex );
    }

    /**
     * @brief Non-blocking display lock for per-frame reads on the RENDER thread.
     *
     * The solver thread holds display_mutex across syncDisplayMatrices() plus the
     * analysis sampling, which is tens of milliseconds on a large grid and can be
     * far longer on the first published pass after a launch. The GUI must never
     * wait there — a frozen frame is exactly the "Phoenix stopped responding"
     * symptom — so this tries for @p timeout and reports failure instead.
     *
     * Usage:
     * @code
     *   std::unique_lock<std::mutex> lock;
     *   if ( !ctx.solver_ctl.lockDisplay( lock ) ) return; // skip this frame
     * @endcode
     *
     * @return true when @p lock is held (or when there is no thread state, i.e.
     *         nothing can be writing the mirrors and reading is safe).
     */
    bool lockDisplay( std::unique_lock<std::mutex>& lock,
                      std::chrono::milliseconds timeout = std::chrono::milliseconds( 1 ) ) {
        if ( !st_ ) return true;
        lock = std::unique_lock<std::mutex>( st_->display_mutex, std::defer_lock );
        if ( lock.try_lock() ) return true;
        // A std::mutex has no timed lock, so bound the wait by hand. The budget is
        // tiny (1 ms by default): the point is to absorb a boundary that is about
        // to release, not to wait for a whole publish pass.
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while ( std::chrono::steady_clock::now() < deadline ) {
            std::this_thread::sleep_for( std::chrono::microseconds( 200 ) );
            if ( lock.try_lock() ) return true;
        }
        return false;
    }

    /**
     * @brief Tell the solver that kernel parameters changed (call under ScopedSolverPause).
     * No-op without a solver: there is no execution plan to re-record, and the
     * edited parameters are picked up when one is next created.
     */
    void markParametersDirty() {
        if ( !solver_ ) return;
        solver_->parameters_are_dirty = true;
    }

    /**
     * @brief Debounced variant of markParametersDirty().
     *
     * While a baked parameter is being edited (slider drag / rapid edits) a
     * recompile per change would be a recompile storm. With baking on, the
     * dirty flag is deferred until the edits settle (~250 ms); with baking off
     * a re-record is cheap, so it fires immediately. The settle check runs from
     * the GUI frame loop (pollDebouncedDirty). Call under ScopedSolverPause like
     * markParametersDirty. bake_parameters is read off the session's
     * SystemParameters rather than off the solver, so the debounce policy is
     * well-defined with no solver attached.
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
     * Call once per GUI frame, after the windows rendered.
     * @return true when it fired.
     */
    bool pollDebouncedDirty() {
        if ( !dirty_pending_ ) return false;
        if ( std::chrono::steady_clock::now() - last_edit_ < kDebounceDelay ) return false;
        dirty_pending_ = false;
        // Clear the pending flag either way: without a solver there is nothing
        // to mark dirty, and leaving it set would fire against a later solver.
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

/** @brief RAII guard for "pause solver -> mutate parameters/matrices -> resume". */
class ScopedSolverPause {
   public:
    /** @brief Pause (if needed) for the guard's lifetime. */
    explicit ScopedSolverPause( SolverControl& ctl ) : ctl_( ctl ), auto_paused_( ctl.pauseForUpdate() ), confirmed_( ctl.pauseConfirmed() ) {}

    /** @brief Whether the solver thread confirmed it was idle before the mutation. */
    [[nodiscard]] bool confirmed() const { return confirmed_; }

    /** @brief Resume iff this guard was the one that auto-paused. */
    ~ScopedSolverPause() { ctl_.resumeAfterUpdate( auto_paused_ ); }

    /** @brief Non-copyable: the guard owns a pause that is released exactly once. */
    ScopedSolverPause( const ScopedSolverPause& ) = delete;
    ScopedSolverPause& operator=( const ScopedSolverPause& ) = delete;

   private:
    SolverControl& ctl_;         ///< the control this guard pauses.
    bool           auto_paused_; ///< whether this guard performed the pause.
    bool           confirmed_;   ///< whether the solver confirmed idleness
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
