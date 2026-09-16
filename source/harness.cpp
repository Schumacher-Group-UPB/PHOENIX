#include "harness.hpp"

#include <iostream>

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "misc/solver_thread.hpp"
#include "misc/commandline_io.hpp"
#include "session/simulation_session.hpp"
#include "solver/solver.hpp"
#include "system/change_timeline.hpp"
#include "system/phoenix_cli.hpp"
#include "system/phoenix_resume.hpp"

namespace PHOENIX::Harness {

int runSimulation( SystemParameters& system, const ProjectDirective& project ) {
    // Headless run mode. The interactive counterpart is PHOENIX::GuiMode::run
    // (source/gui_mode.cpp); everything they share -- solver lifetime, worker
    // thread, end-of-run exports -- lives in SimulationSession, so this mode only
    // owns what is specific to it (the test hook, the timeline load and --project).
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

    // --project import / export: an IMPORT applies the .phoenix (resume / replay)
    // once the solver is up; an EXPORT (or the plain default) writes one at the
    // end. Both go through the session's shared export mechanism.
    if ( project.verb == ProjectDirective::Verb::Import ) {
        std::string load_err;
        if ( !PHOENIX::applyLoadedProject( session, project, load_err ) ) {
            std::cerr << PHOENIX::CLIO::prettyPrint( "--project import failed: " + load_err,
                                                     PHOENIX::CLIO::Control::FullError ) << std::endl;
            return 1;
        }
        std::cout << PHOENIX::CLIO::prettyPrint(
            project.replay ? "Project replayed from t=0: " + project.file
                           : "Project resumed: " + project.file,
            PHOENIX::CLIO::Control::Info ) << std::endl;
    } else if ( project.verb == ProjectDirective::Verb::Export ) {
        session.setProjectExport( project.export_path, project.export_profile );
    } else {
        // Headless runs write a .phoenix project at the end by default (D-A2-9).
        session.setProjectExport( {}, PhoenixProfile::Full );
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
    // in the session so both run modes share one end-of-run path. The .phoenix
    // end-run save happens in finish() too.
    session.finish();

    // A device/API failure on the solver thread aborts the run: the worker
    // records it and join() folds it into State::Failed, so the process exits
    // non-zero instead of reporting success after printing an error.
    return session.state() == SimulationSession::State::Failed ? 1 : 0;
}

} // namespace PHOENIX::Harness
