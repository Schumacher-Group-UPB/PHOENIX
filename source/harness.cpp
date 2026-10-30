#include "harness.hpp"

#include <iostream>

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "misc/solver_thread.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "session/simulation_session.hpp"
#include "solver/solver.hpp"
#include "system/change_timeline.hpp"
#include "system/phoenix_cli.hpp"
#include "system/phoenix_resume.hpp"

namespace PHOENIX::Harness {

int runSimulation( SystemParameters& system, const ProjectDirective& project ) {
    PHOENIX::SimulationSession session( system );
    if ( !session.initializeSolver() ) {
        PHOENIX::print::error( "Solver initialization failed: " + session.error(), PHOENIX::print::Style::ColorText );
        return 1;
    }

    // The host-mirror drain -> re-record -> restore transport must leave the state
    // intact, so a run with this flag produces identical output to one without it.
    if ( system.test_backend_migration ) {
        if ( !session.solver()->migrateBackend( system.backend ) ) {
            PHOENIX::print::error( "Backend migration round-trip failed" );
            return 1;
        }
    }

    if ( project.verb == ProjectDirective::Verb::Import ) {
        std::string load_err;
        if ( !PHOENIX::applyLoadedProject( session, project, load_err ) ) {
            PHOENIX::print::error( "--project import failed: " + load_err, PHOENIX::print::Style::ColorText );
            return 1;
        }
        PHOENIX::print::info( project.replay ? "Project replayed from t=0: " + project.file
                           : "Project resumed: " + project.file );
    } else if ( project.verb == ProjectDirective::Verb::Export ) {
        session.setProjectExport( project.export_path, project.export_profile );
    }
    // Else (no directive, or an explicit `--project none`): M6.3 makes the
    // headless default "write no .phoenix". A project is written only when the
    // user asks (`--project export`) or the GUI "Export at end" checkbox is set.
    // `project.no_export` needs no special handling here because the implicit
    // save is gone; it exists so the directive is explicit/round-trippable.

    if ( !system.timeline_filepath.empty() ) {
        if ( system.timeline.loadFromFile( system.timeline_filepath ) ) {
            if ( system.timeline_offset_override_set )
                system.timeline.time_offset = system.timeline_offset_override;
            PHOENIX::print::info( "Timeline loaded: " + std::to_string( system.timeline.eventCount() )
                + " events from " + system.timeline_filepath );
        } else {
            PHOENIX::print::error( "Timeline: failed to load " + system.timeline_filepath );
        }
    }

    session.startThread();

    // Headless has no frame loop: the worker's own loop condition (t < t_max, plus
    // an iterate() that reports failure) is the termination criterion, so joining
    // waits for the run to actually complete. Deliberately NOT session.stop() --
    // that raises the stop flag first, which would abort the run at its next output
    // step, and it destroys the solver that finish() still needs for finalize().
    session.join();

    session.finish();

    // A device/API failure on the solver thread aborts the run: the worker records
    // it and join() folds it into State::Failed, so the process exits non-zero
    // instead of reporting success after printing an error.
    return session.state() == SimulationSession::State::Failed ? 1 : 0;
}

} // namespace PHOENIX::Harness
