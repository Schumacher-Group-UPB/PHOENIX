#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "analysis/analysis_engine.hpp"
#include "misc/solver_thread.hpp"
#include "session/output_worker.hpp"
#include "system/phoenix_project.hpp"

/**
 * @file simulation_session.hpp
 * @brief One simulation run: its parameters, its solver and its worker thread.
 *
 * Host-compiler safe: SystemParameters and Solver are only forward-declared, so nothing
 * device-side leaks into includers.
 */

namespace PHOENIX {

class SystemParameters;
class Solver;

/**
 * @brief Owns one simulation run and its worker thread.
 * @note A session always owns a SystemParameters and only optionally a Solver, so a GUI setup
 * workspace keeps working before launch. A relaunch never reuses a parameter instance, since
 * SystemParameters::init() is only a partial reset: it serialises to a runstring and constructs a
 * fresh one.
 */
class SimulationSession {
   public:
    /**
     * @brief Lifecycle of the session's run.
     */
    enum class State {
        Configuring, ///< parameters exist, no solver yet.
        Running,     ///< solver thread is iterating.
        Finished,    ///< run completed normally.
        Failed,      ///< run ended with an error.
    };

    /**
     * @brief Adopts caller-owned parameters; the caller keeps them alive.
     * @param[in,out] external [SystemParameters&] Parameter set owned by the caller; must outlive the session.
     */
    explicit SimulationSession( SystemParameters& external );
    /**
     * @brief Parses `tokens` into an owned parameter set.
     * @param[in] tokens [std::vector<std::string>] Runstring tokens, without the program name.
     */
    explicit SimulationSession( std::vector<std::string> tokens );

    /**
     * @brief Takes ownership of an already-parsed parameter set.
     * @param[in] owned [std::unique_ptr<SystemParameters>] Parsed parameter set; the session takes ownership.
     * @note The GUI's launch validation has to construct one anyway, and parsing the same
     * runstring twice would re-print the startup banner and recreate the workspace directory.
     */
    explicit SimulationSession( std::unique_ptr<SystemParameters> owned );

    /**
     * @brief Stops the run so nothing is still touching the solver during teardown.
     */
    ~SimulationSession();

    /**
     * @brief Deleted copy constructor.
     */
    SimulationSession( const SimulationSession& ) = delete;
    /**
     * @brief Deleted copy assignment.
     * @return [SimulationSession&] Reference to this session (deleted).
     */
    SimulationSession& operator=( const SimulationSession& ) = delete;

    /**
     * @brief The session's parameter set.
     * @return [SystemParameters&] Parameter set the session runs with.
     */
    SystemParameters& system() {
        return system_;
    }
    /**
     * @brief The solver, or null before launch / after stop.
     * @return [Solver*] Solver pointer; nullptr when none exists.
     */
    Solver* solver() {
        return solver_.get();
    }
    /**
     * @brief Whether a solver currently exists.
     * @return [bool] true when a solver exists.
     */
    bool hasSolver() const {
        return solver_ != nullptr;
    }
    /**
     * @brief The session's current lifecycle state.
     * @return [State] Current lifecycle state.
     */
    State state() const {
        return state_;
    }
    /**
     * @brief The error message recorded when the run failed.
     * @return [const std::string&] Failure message; empty when the run has not failed.
     */
    const std::string& error() const {
        return error_;
    }
    /**
     * @brief Whether the run was stopped because its state became non-finite.
     * @return [bool] true once the solver thread has reported a divergence; the message is in error() after join().
     */
    bool diverged() const {
        return diverged_.load( std::memory_order_acquire );
    }
    /**
     * @brief The solver/GUI thread handshake state.
     * @return [SolverThreadState&] Handshake state shared by the solver thread and the GUI.
     */
    SolverThreadState& threadState() {
        return thread_state_;
    }
    /**
     * @brief Caps the simulated time advanced per wall-clock second. Thread-safe; takes effect on the next iteration.
     * @param[in] ps_per_second [double] Cap [ps/s]; 0 or negative removes the cap.
     */
    void setMaxSimPsPerSecond( double ps_per_second ) {
        thread_state_.max_sim_ps_per_second.store( ps_per_second > 0.0 ? ps_per_second : 0.0, std::memory_order_relaxed );
    }
    /**
     * @brief The current speed cap. Thread-safe.
     * @return [double] Cap [ps/s], or 0 when the run is unthrottled.
     */
    double maxSimPsPerSecond() const {
        return thread_state_.max_sim_ps_per_second.load( std::memory_order_relaxed );
    }

    /**
     * @brief Creates and initialises the solver, then wires the analysis pipeline.
     * The output directory is resolved before anything creates a file, and the
     * process-global instrumentation stores are cleared so a second run in the same
     * process does not report the first run's samples. A failed construction resets
     * the solver, so `false` always means there is no solver to use.
     * @return [bool] true when the solver and analysis engine were created; false on failure, with error() set.
     * @note The analysis transport and engine are always created, even with an empty
     *       spec set, because the GUI registers tracks at runtime and the shared store
     *       must be sample-ready from the first channel tick.
     */
    bool initializeSolver();
    /**
     * @brief Starts the worker thread; the caller must hold a solver.
     * @note Requires a successfully initialised solver: the worker body dereferences
     *       it immediately.
     */
    void startThread();
    /**
     * @brief Joins the solver thread and folds its outcome into the session state.
     * `state_` is a plain member and is only written by the thread that owns the
     * session; the worker reports through the atomics instead. The join is the
     * happens-before edge that makes those flags visible here. A divergence reported by the worker
     * makes the state Failed and sets error() to the divergence message.
     */
    void join();

    /**
     * @brief Stops the worker and waits for it, keeping the solver.
     * The stop flag alone would never reach a worker blocked in the pause handshake's
     * condition variable, so it is broadcast too. The solver stays alive on purpose:
     * finish() still needs it for finalize().
     * @note finish() needs a live solver and must not run against an iterating thread, so a clean
     * end of run is halt() -> finish() -> stop(). Idempotent.
     */
    void halt();

    /**
     * @brief Halts the run, stops the analysis worker, then destroys the solver.
     * The analysis worker stops before the solver because its handler dereferences
     * solver_->cache_map_scalar; stop() drains remaining batches first, so no sample
     * is lost. Destroying the solver under a still-running thread would be a
     * use-after-free, so the join happens first. The JIT compile workers need no
     * separate drain: the backend runtime destructors call stopWorkers().
     */
    void stop();
    /**
     * @brief Non-blocking end-of-run poll for a GUI frame loop.
     * @return [bool] true once the solver thread has exited its loop.
     */
    bool threadFinished() const;
    /**
     * @brief Finalises, exports the benchmark and prints the summary; shared with headless.
     * The analysis worker is drained before finalize(), because it may still hold the
     * last batches' observable results and their scalar-key pushes; finalize() flushes
     * cacheToFiles(), and every accumulated column must be complete by then.
     */
    void finish();

    /**
     * @brief Copies the analysis specs that belong to the run (CLI-declared and GUI-defined trackers) into the system parameters.
     * Afterwards toRunstring(), the run manifest and project saves emit them as `--trackPoint`, `--trackCut`,
     * `--matrixStats`, `--trackTopology` and `--trackMode` clauses; transient previews are left out.
     * @note No effect before the solver exists. Call it under the display lock when the solver thread is running.
     */
    void syncAnalysisSpecs();

    /**
     * @brief Makes finish() write a .phoenix project.
     * @param[in] enabled [bool] true to write the project at the end of the run.
     */
    void setSaveOnFinish( bool enabled );
    /**
     * @brief Whether finish() will write a .phoenix project.
     * @return [bool] true when a project will be written at the end of the run.
     */
    bool saveOnFinish() const;

    /**
     * @brief Configures the end-of-run .phoenix write, implying setSaveOnFinish(true).
     * @param[in] path [std::string] Empty means <--path>/<name>.phoenix.
     * @param[in] profile [PhoenixProfile] Archive profile; defaults to Full.
     */
    void setProjectExport( std::string path, PhoenixProfile profile );

    /**
     * @brief Attaches GUI-only layout, snapshot and timeline members to a Full end-of-run save.
     * @param[in,out] extras [std::function<void( PhoenixSaveData& )>] Callback invoked with the save data before a Full end-of-run save is written.
     */
    void setProjectExportExtras( std::function<void( PhoenixSaveData& )> extras );

    /**
     * @brief Installs the receiver of the `snapshot` channel's events.
     * @param[in] sink [std::function<void( Solver& )>] Called on the solver thread, with the display mutex held, whenever a `snapshot` event fires; it must only capture and hand the state over. Without a sink the events are skipped with a one-time warning.
     * @note Set it before startThread(): the worker reads it without a lock.
     */
    void setSnapshotSink( std::function<void( Solver& )> sink );

    /**
     * @brief Enables or disables per-launch output suffixing for the process.
     * @param[in] enabled [bool] true to place each launch's output in its own run directory.
     * @note When enabled, initializeSolver() redirects output into <workspace>/run_NNN/ before the
     * solver exists. Process-wide and off by default, so --harness, scripts and headless runs keep
     * writing straight into --path; only the GUI run mode turns it on.
     */
    static void setOutputAutoSuffix( bool enabled );
    /**
     * @brief Whether per-launch output suffixing is enabled for the process.
     * @return [bool] true when per-launch output suffixing is enabled.
     */
    static bool outputAutoSuffix();

    /**
     * @brief The shared measurement store, or nullptr without a solver.
     * @return [PHOENIX::Analysis::AnalysisEngine*] Engine pointer; nullptr when no solver exists.
     * @note The solver thread samples it at each channel cadence under the display mutex, so GUI
     * readers must hold that lock too.
     */
    PHOENIX::Analysis::AnalysisEngine* analysisEngine() {
        return solver_ ? &analysis_ : nullptr;
    }

   private:
    /**
     * @brief The worker body: advances the simulation and publishes display state.
     * Each channel keeps its own last-served markers in wall, simulation-time and
     * iteration units, seeded from the current state so a resumed run schedules
     * relative to where it starts. A pass runs to the earliest due boundary across
     * the enabled channels, so a batched replay still lands exactly on the tightest
     * one. Only a `ps exactly` cadence sets an exact boundary and shortens the final
     * step; otherwise the run may overshoot by up to one step. Wall-clock channels
     * are unpredictable, so they set no boundary and are checked per batch.
     * @param[in] cuda_device [int] CUDA device ordinal the solver thread binds to.
     * @note A pause is honoured between steps, not only at the top of a pass: a pass
     *       can otherwise run for a whole output cadence, long enough for the GUI's
     *       pause handshake to time out and mutate matrices mid-iteration. A guard
     *       flip discovered from a timeline event defers its structural reconcile to
     *       the GUI thread for the same reason.
     * @note The worker calls Solver::checkStability() on the `stability` channel's cadence, after the
     *       other channels of the same pass so it reuses their host download, and once at the end of the
     *       run, and sets no boundary (a tick is served at the first batch end past its time, so the
     *       channel never cuts a batch); a non-finite state is reported once through print::error, sets diverged() and stops the
     *       loop. With `--process stability never` a run is not checked in flight.
     * @note The `snapshot` channel hands the solver to snapshot_sink_ after the other channels of the pass; the sink runs on this thread.
     * @note The first completed output step pays JIT compilation and warm-up; it is
     *       recorded as preparation and excluded from the steady-state clock the
     *       reported rate and ETA come from.
     */
    void solverThreadFunc( int cuda_device );

    std::unique_ptr<SystemParameters> owned_system_;   ///< null when adopting an external one
    SystemParameters&                 system_;          ///< the active parameter set.
    PHOENIX::Analysis::AnalysisEngine                           analysis_; ///< Headless analysis engine, built from the CLI specs once the solver exists.
    std::unique_ptr<PHOENIX::Analysis::MatrixSource>            analysis_source_; ///< transport feeding the analysis engine.
    PHOENIX::OutputAnalysisWorker                               worker_; ///< Dedicated output thread running the CPU passes off the solver's per-tick path.
    std::unique_ptr<Solver>           solver_;           ///< the run's solver, when one exists.
    std::thread                       thread_;           ///< the worker thread, when running.
    SolverThreadState                 thread_state_;     ///< solver/GUI handshake state.
    std::atomic<bool>                 thread_done_{ false }; ///< worker has exited its loop.
    std::atomic<bool>                 thread_failed_{ false }; ///< Set by the worker's catch blocks, then folded into state_ = Failed by join().
    std::atomic<bool>                 diverged_{ false }; ///< Set by the worker, after divergence_message_ is written, when the state became non-finite.
    std::string                       divergence_message_; ///< Report of the divergence; written by the worker before it sets diverged_, read by join().
    State                             state_ = State::Configuring; ///< lifecycle state.
    std::string                       error_;            ///< failure message, when failed.
    bool                              save_on_finish_ = false; ///< write a .phoenix at finish().
    std::string                       project_export_path_; ///< explicit export path ("" = default).
    PhoenixProfile                    project_export_profile_ = PhoenixProfile::Full; ///< export profile.
    std::function<void( PhoenixSaveData& )> project_export_extras_; ///< GUI-only archive extras.
    std::function<void( Solver& )>    snapshot_sink_;    ///< Receiver of the `snapshot` channel's events; empty without a GUI.

    static bool output_auto_suffix_; ///< process-wide per-launch output suffixing toggle.
};

}
