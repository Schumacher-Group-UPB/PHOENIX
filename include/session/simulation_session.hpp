#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "misc/solver_thread.hpp"

// One simulation run: its parameters, its solver, its worker thread.
//
// This header is host-compiler safe: SystemParameters and Solver are only
// forward-declared, so nothing device-side leaks into includers. The
// implementation lives in source/session/simulation_session.cu (nvcc) because it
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
// runstring and constructs a fresh one, exactly as source/bench_harness.cu does
// per spec line.
class SimulationSession {
   public:
    enum class State { Configuring, Running, Finished, Failed };

    explicit SimulationSession( SystemParameters& external );      // adopts caller-owned params
    explicit SimulationSession( std::vector<std::string> tokens ); // owns params parsed from tokens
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
    void stop();                  // signal stop, join, then destroy the solver
    bool threadFinished() const;  // non-blocking poll (for a future GUI frame loop)
    void finish();                // finalize + benchmark export + summary (shared with headless)

   private:
    // The worker body. Advances the simulation, applies timeline events, and
    // publishes display state under the pause/stop handshake with the GUI thread.
    void solverThreadFunc( int cuda_device );

    std::unique_ptr<SystemParameters> owned_system_;   // null when adopting an external one
    SystemParameters&                 system_;
    std::unique_ptr<Solver>           solver_;
    std::thread                       thread_;
    SolverThreadState                 thread_state_;
    std::atomic<bool>                 thread_done_{ false };
    State                             state_ = State::Configuring;
    std::string                       error_;
};

} // namespace PHOENIX
