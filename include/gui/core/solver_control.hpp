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
    explicit SolverControl( Solver& solver ) : solver_( &solver ) {}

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
    void markParametersDirty() { solver_->parameters_are_dirty = true; }

    // Debounced variant (D-29, subplan 17): while a baked parameter is being
    // edited (slider drag / rapid edits) a recompile per change would be a
    // recompile storm. With baking on, the dirty flag is deferred until the
    // edits settle (~250 ms); with baking off a re-record is cheap, so it fires
    // immediately. The settle check runs from the GUI frame loop
    // (pollDebouncedDirty). Call under ScopedSolverPause like markParametersDirty.
    void markParametersDirtyDebounced() {
        if ( !solver_->system.bake_parameters ) {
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
        solver_->parameters_are_dirty.store( true );
        return true;
    }

   private:
    Solver*            solver_ = nullptr;
    SolverThreadState* st_     = nullptr;
    bool               paused_ = false;

    // Debounced re-bake state (D-29).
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
