/**
 * @file harness.cpp
 * @brief The headless simulation run: solver setup, worker thread, teardown.
 */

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

    session.join();

    session.finish();

    if ( session.diverged() ) return 3;
    return session.state() == SimulationSession::State::Failed ? 1 : 0;
}

}

