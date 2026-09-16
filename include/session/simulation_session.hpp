#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <memory>

#include "analysis/analysis_engine.hpp"
#include "misc/solver_thread.hpp"
#include "system/phoenix_project.hpp"

// One simulation run: its parameters, its solver, its worker thread.
//
// This header is host-compiler safe: SystemParameters and Solver are only
// forward-declared, so nothing device-side leaks into includers. The
// implementation lives in source/session/simulation_session.cpp because it
// constructs Solver via SolverFactory.

namespace PHOENIX {

class SystemParameters;
class Solver;

// A session ALWAYS owns a SystemParameters and OPTIONALLY owns a Solver. That
// asymmetry is the point: a future GUI setup workspace is a session whose solver
// does not exist yet (or has already been destroyed), so parameter-only code
// keeps working unchanged.
//
// SystemParameters is non-copyable and SystemParameters::init() is only a
// PARTIAL reset, so a relaunch never reuses an instance: it serializes to a
// runstring and constructs a fresh one, exactly as source/bench_harness.cpp does
// per spec line.
class SimulationSession {
   public:
    enum class State { Configuring, Running, Finished, Failed };

    explicit SimulationSession( SystemParameters& external );      // adopts caller-owned params
    explicit SimulationSession( std::vector<std::string> tokens ); // owns params parsed from tokens

    // Adopts an ALREADY-PARSED parameter set. The GUI's launch validation has to
    // construct one anyway (parsing is what catches a malformed envelope), and
    // parsing the same runstring a second time would re-print the whole startup
    // banner and re-create the workspace directory for nothing.
    explicit SimulationSession( std::unique_ptr<SystemParameters> owned );

    ~SimulationSession();                                          // stop(), then destroy solver

    SimulationSession( const SimulationSession& ) = delete;
    SimulationSession& operator=( const SimulationSession& ) = delete;

    SystemParameters& system() {
        return system_;
    }
    Solver* solver() {
        return solver_.get();
    } // null before launch / after stop
    bool hasSolver() const {
        return solver_ != nullptr;
    }
    State state() const {
        return state_;
    }
    const std::string& error() const {
        return error_;
    }
    SolverThreadState& threadState() {
        return thread_state_;
    }

    bool initializeSolver();      // cudaSetDevice, clear global stores, create + initialize solver
    void startThread();           // precondition: hasSolver()
    void join();                  // join the worker thread

    // Stop the worker and wait for it, but KEEP the solver. finish() (finalize +
    // benchmark export + summary) needs a live solver and must not run against a
    // thread that is still iterating, so every caller that wants to end a run
    // cleanly does halt() -> finish() -> stop(). Idempotent.
    void halt();

    void stop();                  // halt(), then destroy the solver
    bool threadFinished() const;  // non-blocking poll (for the GUI frame loop)
    void finish();                // finalize + benchmark export + summary (shared with headless)

    // When set, finish() writes a .phoenix project (D-A2-9). The headless run
    // mode enables it by default; the GUI's own Setup "Export at end" toggle and
    // Save Project dialog drive it off its own state.
    void setSaveOnFinish( bool enabled );
    bool saveOnFinish() const;

    // Configure the end-of-run .phoenix write: path ("" = default
    // <--path>/<name>.phoenix) and profile (default Full). Implies
    // setSaveOnFinish(true). Shared by the CLI --project export and the GUI
    // Setup "Export at end".
    void setProjectExport( std::string path, PhoenixProfile profile );

    // Optional provider that attaches GUI-only members (layout/snapshots/timeline)
    // to the end-of-run save for a Full archive. Headless never sets it; the GUI
    // registers one so its end-export is a complete archive.
    void setProjectExportExtras( std::function<void( PhoenixSaveData& )> extras );

    // Opt-in per-launch output suffixing: when enabled, initializeSolver()
    // redirects the run's output into <workspace>/run_NNN/ before the solver (and
    // therefore any file) is created. PROCESS-WIDE and off by default, so
    // --harness, scripts and every headless invocation keep writing straight into
    // --path; only the GUI run mode turns it on.
    static void setOutputAutoSuffix( bool enabled );
    static bool outputAutoSuffix();

   private:
    // The worker body. Advances the simulation, applies timeline events, and
    // publishes display state under the pause/stop handshake with the GUI thread.
    void solverThreadFunc( int cuda_device );

    std::unique_ptr<SystemParameters> owned_system_;   // null when adopting an external one
    SystemParameters&                 system_;
    // Headless analysis engine (--trackPoint / --trackCut / --matrixStats).
    // Built from the CLI specs once the solver exists; sampled per output cadence.
    PHOENIX::Analysis::AnalysisEngine                           analysis_;
    std::unique_ptr<PHOENIX::Analysis::MatrixSource>            analysis_source_;
    std::unique_ptr<Solver>           solver_;
    std::thread                       thread_;
    SolverThreadState                 thread_state_;
    std::atomic<bool>                 thread_done_{ false };
    // Set by the worker's catch blocks (the worker must not write state_), then
    // folded into state_ = Failed by the owner thread in join().
    std::atomic<bool>                 thread_failed_{ false };
    State                             state_ = State::Configuring;
    std::string                       error_;
    bool                              save_on_finish_ = false;
    std::string                       project_export_path_;
    PhoenixProfile                    project_export_profile_ = PhoenixProfile::Full;
    std::function<void( PhoenixSaveData& )> project_export_extras_;

    static bool output_auto_suffix_;
};

} // namespace PHOENIX
