#pragma once

#ifdef SFML_RENDER

#include <chrono>
#include <mutex>
#include <thread>
#include "solver/solver.hpp"
#include "misc/solver_thread.hpp"

namespace PHOENIX::Gui {

// The single seam between the GUI thread and the solver thread.
//
// All pause/resume choreography lives here: the GUI requests a pause via the
// shared SolverThreadState, then spins until the solver thread confirms it is
// idle (solver_actually_paused) so matrices and parameters can be mutated
// safely. Use ScopedSolverPause for any such mutation.
class SolverControl {
   public:
    // `system` is the session's parameter set and is always valid; `solver` is
    // optional because a session may exist before its solver does (setup mode,
    // next stage). Everything that only needs parameters keeps working either way.
    SolverControl( SystemParameters& system, Solver* solver ) : system_( &system ), solver_( solver ) {}

    // Rebind when a session gains or loses its solver. Nothing calls these yet —
    // today the solver exists for the GUI's whole lifetime — but every
    // solver-touching method below is already written to tolerate a null one.
    void attachSolver( Solver* solver ) { solver_ = solver; }
    void detachSolver() { solver_ = nullptr; }

    // Rebind the parameter set as well. A relaunch builds a FRESH
    // SystemParameters (init() is only a partial reset, so a session never
    // reuses one), which means the old pointer dangles the moment the previous
    // session is destroyed. Only markParametersDirtyDebounced() reads it, but
    // that is enough.
    void attachSystem( SystemParameters& system ) { system_ = &system; }
    bool hasSolver() const { return solver_ != nullptr; }

    // The thread state arrives with the first update() call, not at construction.
    void attachThreadState( SolverThreadState* st ) { st_ = st; }
    SolverThreadState* threadState() { return st_; }

    bool paused() const { return paused_; }

    // User-facing pause/resume (Space key, Control window button).
    void setPaused( bool paused ) {
        paused_ = paused;
        if ( !st_ ) return;
        st_->paused.store( paused_ );
        if ( !paused_ ) st_->pause_cv.notify_all();
    }
    void togglePaused() { setPaused( !paused_ ); }

    // pauseForUpdate: if the solver thread is running, request a pause and spin until
    // it confirms it is idle (solver_actually_paused). Returns true when it auto-paused so
    // the caller can pass the result straight into resumeAfterUpdate().
    // When the GUI had already requested a pause (paused_==true) but the solver has not
    // yet confirmed idleness, this still waits for the confirmation before returning so
    // callers never mutate solver state while it is mid-iteration.
    // Returns false when no solver thread is attached or idleness could not be confirmed.
    [[nodiscard]] bool pauseForUpdate() {
        if ( !st_ ) return false;
        // No solver -> no worker thread to park, and nothing it could be racing
        // us for. Without this the spin below would wait out its full 500 ms
        // timeout on every edit after a stop, since solver_actually_paused is
        // left false by the thread that exited.
        if ( !solver_ ) return false;
        const bool was_paused = paused_;
        if ( !was_paused ) {
            paused_ = true;
            st_->paused.store( true );
        }
        constexpr int kMaxWaitMs = 500;
        for ( int i = 0; i < kMaxWaitMs && !st_->solver_actually_paused.load(); ++i )
            std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
        return !was_paused && st_->solver_actually_paused.load();
    }

    // resumeAfterUpdate: iff auto_paused is true, clears paused_ and wakes the solver.
    void resumeAfterUpdate( bool auto_paused ) {
        if ( !auto_paused ) return;
        paused_ = false;
        st_->paused.store( false );
        st_->pause_cv.notify_all();
    }

    // Lock guarding the host display matrices (written by the solver thread in
    // syncDisplayMatrices/cacheValues/cacheMatrices). Returns an unlocked guard
    // when no solver thread is attached, so callers can use one code path.
    std::unique_lock<std::mutex> displayLock() {
        if ( !st_ ) return {};
        return std::unique_lock<std::mutex>( st_->display_mutex );
    }

    // Tell the solver that kernel parameters changed (call under ScopedSolverPause).
    // No-op without a solver: there is no execution plan to re-record, and the
    // edited parameters are picked up when one is next created.
    void markParametersDirty() {
        if ( !solver_ ) return;
        solver_->parameters_are_dirty = true;
    }

    // Debounced variant: while a baked parameter is being edited (slider drag /
    // rapid edits) a recompile per change would be a recompile storm. With
    // baking on, the dirty flag is deferred until the edits settle (~250 ms);
    // with baking off a re-record is cheap, so it fires immediately. The settle
    // check runs from the GUI frame loop (pollDebouncedDirty). Call under
    // ScopedSolverPause like markParametersDirty.
    // bake_parameters is read off the session's SystemParameters rather than off
    // the solver, so the debounce policy is well-defined with no solver attached.
    void markParametersDirtyDebounced() {
        if ( !system_->bake_parameters ) {
            markParametersDirty();
            return;
        }
        last_edit_ = std::chrono::steady_clock::now();
        dirty_pending_ = true;
    }

    // Fires the deferred dirty flag once the edits settled. Returns true when
    // it did. Call once per GUI frame, after the windows rendered.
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
    SystemParameters*  system_ = nullptr; // always valid
    Solver*            solver_ = nullptr; // null while a session has no solver
    SolverThreadState* st_     = nullptr;
    bool               paused_ = false;

    // Debounced re-bake state.
    static constexpr std::chrono::milliseconds kDebounceDelay{ 250 };
    std::chrono::steady_clock::time_point last_edit_{};
    bool dirty_pending_ = false;
};

// RAII guard for "pause solver -> mutate parameters/matrices -> resume".
class ScopedSolverPause {
   public:
    explicit ScopedSolverPause( SolverControl& ctl ) : ctl_( ctl ), auto_paused_( ctl.pauseForUpdate() ) {}
    ~ScopedSolverPause() { ctl_.resumeAfterUpdate( auto_paused_ ); }
    ScopedSolverPause( const ScopedSolverPause& ) = delete;
    ScopedSolverPause& operator=( const ScopedSolverPause& ) = delete;

   private:
    SolverControl& ctl_;
    bool           auto_paused_;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
