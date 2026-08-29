#include "harness.hpp"

#include <iostream>

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "misc/solver_thread.hpp"
#include "misc/commandline_io.hpp"
#include "session/simulation_session.hpp"
#include "solver/solver.hpp"
#include "system/change_timeline.hpp"

namespace PHOENIX::Harness {

int runSimulation( SystemParameters& system ) {
    // Headless run mode. The interactive counterpart is PHOENIX::GuiMode::run
    // (source/gui_mode.cpp); everything they share -- solver lifetime, worker
    // thread, end-of-run exports -- lives in SimulationSession, so this mode only
    // owns what is specific to it (the test hook and the timeline load).
    PHOENIX::SimulationSession session( system );
    if ( !session.initializeSolver() ) {
        std::cerr << PHOENIX::CLIO::prettyPrint( "Solver initialization failed: " + session.error(),
                                                 PHOENIX::CLIO::Control::FullError ) << std::endl;
        return 1;
    }

    // Test hook: exercise the backend-migration scaffold with a same-backend
    // round-trip before the simulation starts. The host-mirror drain ->
    // re-record -> restore transport must leave the state intact, so a run with
    // this flag produces identical output to one without it.
    if ( system.test_backend_migration ) {
        if ( !session.solver()->migrateBackend( system.backend ) ) {
            std::cerr << PHOENIX::CLIO::prettyPrint(
                "Backend migration round-trip failed", PHOENIX::CLIO::Control::Error ) << std::endl;
            return 1;
        }
    }

    // Load timeline for replay if --timeline was provided
    if ( !system.timeline_filepath.empty() ) {
        if ( system.timeline.loadFromFile( system.timeline_filepath ) ) {
            std::cout << PHOENIX::CLIO::prettyPrint(
                "Timeline loaded: " + std::to_string( system.timeline.eventCount() )
                + " events from " + system.timeline_filepath, PHOENIX::CLIO::Control::Info ) << std::endl;
        } else {
            std::cerr << PHOENIX::CLIO::prettyPrint(
                "Timeline: failed to load " + system.timeline_filepath, PHOENIX::CLIO::Control::Error ) << std::endl;
        }
    }

    session.startThread();

    // Headless has no frame loop: the worker's own loop condition
    // (t < t_max, plus an iterate() that reports failure) is the termination
    // criterion, so simply joining waits for the run to actually complete.
    // Deliberately NOT session.stop() -- that raises the stop flag first, which
    // would abort the run at its next output step, and it destroys the solver
    // that finish() still needs for finalize().
    session.join();

    // Benchmark auto-export, finishCMD, finalize and the timing summary all live
    // in the session so both run modes share one end-of-run path.
    session.finish();

    return 0;
}

} // namespace PHOENIX::Harness
