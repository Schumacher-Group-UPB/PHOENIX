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
 * @brief One simulation run: its parameters, its solver, its worker thread.
 *
 * Host-compiler safe: SystemParameters and Solver are only forward-declared, so
 * nothing device-side leaks into includers. The implementation lives in
 * source/session/simulation_session.cpp because it constructs Solver via
 * SolverFactory.
 */

namespace PHOENIX {

class SystemParameters;
class Solver;

/**
 * @brief Owns one simulation run and its worker thread.
 *
 * A session ALWAYS owns a SystemParameters and OPTIONALLY owns a Solver. That
 * asymmetry is the point: a GUI setup workspace is a session whose solver does
 * not exist yet (or has already been destroyed), so parameter-only code keeps
 * working unchanged.
 *
 * SystemParameters is non-copyable and SystemParameters::init() is only a
 * PARTIAL reset, so a relaunch never reuses an instance: it serializes to a
 * runstring and constructs a fresh one, exactly as source/bench_harness.cpp does.
 */
class SimulationSession {
   public:
    /** @brief Lifecycle of the session's run. */
    enum class State {
        Configuring, ///< parameters exist, no solver yet.
        Running,     ///< solver thread is iterating.
        Finished,    ///< run completed normally.
        Failed,      ///< run ended with an error.
    };

    /** @brief Adopts caller-owned parameters. */
    explicit SimulationSession( SystemParameters& external );
    /** @brief Owns parameters parsed from tokens. */
    explicit SimulationSession( std::vector<std::string> tokens );

    /**
     * @brief Adopts an ALREADY-PARSED parameter set. The GUI's launch validation has to
     * construct one anyway (parsing is what catches a malformed envelope), and
     * parsing the same runstring a second time would re-print the whole startup
     * banner and re-create the workspace directory for nothing.
     */
    explicit SimulationSession( std::unique_ptr<SystemParameters> owned );

    /** @brief stop(), then destroy solver. */
    ~SimulationSession();

    /** @brief Deleted copy constructor. */
    SimulationSession( const SimulationSession& ) = delete;
    /** @brief Deleted copy assignment. */
    SimulationSession& operator=( const SimulationSession& ) = delete;

    /** @brief The session's parameter set. */
    SystemParameters& system() {
        return system_;
    }
    /** @brief The solver, or null before launch / after stop. */
    Solver* solver() {
        return solver_.get();
    }
    /** @brief Whether a solver currently exists. */
    bool hasSolver() const {
        return solver_ != nullptr;
    }
    /** @brief The session's current lifecycle state. */
    State state() const {
        return state_;
    }
    /** @brief The error message recorded when the run failed. */
    const std::string& error() const {
        return error_;
    }
    /** @brief The solver/GUI thread handshake state. */
    SolverThreadState& threadState() {
        return thread_state_;
    }

    /** @brief cudaSetDevice, clear global stores, create + initialize solver. */
    bool initializeSolver();
    /** @brief Precondition: hasSolver(). */
    void startThread();
    /** @brief Join the worker thread. */
    void join();

    /**
     * @brief Stop the worker and wait for it, but KEEP the solver. finish() (finalize +
     * benchmark export + summary) needs a live solver and must not run against a
     * thread that is still iterating, so every caller that wants to end a run
     * cleanly does halt() -> finish() -> stop(). Idempotent.
     */
    void halt();

    /** @brief halt(), then destroy the solver. */
    void stop();
    /** @brief Non-blocking poll (for the GUI frame loop). */
    bool threadFinished() const;
    /** @brief finalize + benchmark export + summary (shared with headless). */
    void finish();

    /**
     * @brief When set, finish() writes a .phoenix project. The headless run mode
     * enables it by default; the GUI's own Setup "Export at end" toggle and Save
     * Project dialog drive it off its own state.
     */
    void setSaveOnFinish( bool enabled );
    /** @brief Whether finish() will write a .phoenix project. */
    bool saveOnFinish() const;

    /**
     * @brief Configure the end-of-run .phoenix write: path ("" = default
     * <--path>/<name>.phoenix) and profile (default Full). Implies
     * setSaveOnFinish(true). Shared by the CLI --project export and the GUI
     * Setup "Export at end".
     */
    void setProjectExport( std::string path, PhoenixProfile profile );

    /**
     * @brief Optional provider that attaches GUI-only members (layout/snapshots/timeline)
     * to the end-of-run save for a Full archive. Headless never sets it; the GUI
     * registers one so its end-export is a complete archive.
     */
    void setProjectExportExtras( std::function<void( PhoenixSaveData& )> extras );

    /**
     * @brief Opt-in per-launch output suffixing: when enabled, initializeSolver()
     * redirects the run's output into <workspace>/run_NNN/ before the solver (and
     * therefore any file) is created. PROCESS-WIDE and off by default, so
     * --harness, scripts and every headless invocation keep writing straight into
     * --path; only the GUI run mode turns it on.
     */
    static void setOutputAutoSuffix( bool enabled );
    /** @brief Whether per-launch output suffixing is enabled (see setOutputAutoSuffix). */
    static bool outputAutoSuffix();

    /**
     * @brief The shared measurement store (point/cut/stats series), or nullptr
     * without a solver. The solver thread samples it at each channel cadence
     * under the display mutex; GUI readers must hold that lock too.
     */
    PHOENIX::Analysis::AnalysisEngine* analysisEngine() {
        return solver_ ? &analysis_ : nullptr;
    }

   private:
    /**
     * @brief The worker body. Advances the simulation, applies timeline events, and
     * publishes display state under the pause/stop handshake with the GUI thread.
     */
    void solverThreadFunc( int cuda_device );

    std::unique_ptr<SystemParameters> owned_system_;   ///< null when adopting an external one
    SystemParameters&                 system_;          ///< the active parameter set.
    /**
     * @brief Headless analysis engine (--trackPoint / --trackCut / --matrixStats).
     * Built from the CLI specs once the solver exists; sampled per output cadence.
     */
    PHOENIX::Analysis::AnalysisEngine                           analysis_;
    std::unique_ptr<PHOENIX::Analysis::MatrixSource>            analysis_source_; ///< transport feeding the analysis engine.
    /**
     * @brief Dedicated output/analysis thread. The solver thread performs the
     *        batched device read and hands the owned snapshot to this worker,
     *        which runs the O(N²) observable/topology/mode CPU passes off the
     *        per-tick critical path and commits the results under the display lock.
     */
    PHOENIX::OutputAnalysisWorker                               worker_;
    std::unique_ptr<Solver>           solver_;           ///< the run's solver, when one exists.
    std::thread                       thread_;           ///< the worker thread, when running.
    SolverThreadState                 thread_state_;     ///< solver/GUI handshake state.
    std::atomic<bool>                 thread_done_{ false }; ///< worker has exited its loop.
    /**
     * @brief Set by the worker's catch blocks (the worker must not write state_), then
     * folded into state_ = Failed by the owner thread in join().
     */
    std::atomic<bool>                 thread_failed_{ false };
    State                             state_ = State::Configuring; ///< lifecycle state.
    std::string                       error_;            ///< failure message, when failed.
    bool                              save_on_finish_ = false; ///< write a .phoenix at finish().
    std::string                       project_export_path_; ///< explicit export path ("" = default).
    PhoenixProfile                    project_export_profile_ = PhoenixProfile::Full; ///< export profile.
    std::function<void( PhoenixSaveData& )> project_export_extras_; ///< GUI-only archive extras.

    static bool output_auto_suffix_; ///< process-wide per-launch output suffixing toggle.
};

} // namespace PHOENIX
