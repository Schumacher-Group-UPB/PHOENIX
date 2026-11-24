/**
 * @file gui_mode.cpp
 * @brief The interactive GUI run, with a headless forwarder for SFML-free builds.
 */

#include "gui_mode.hpp"

#ifdef SFML_RENDER

    #include <iostream>

    #include "core/types.hpp"
    #include "compute/device.hpp"
    #include "gui/phoenix_gui.hpp"
    #include "misc/commandline_io.hpp"
#include "misc/print.hpp"
    #include "misc/solver_thread.hpp"
    #include "session/simulation_session.hpp"
    #include "solver/solver.hpp"
    #include "system/change_timeline.hpp"
    #include "system/system_parameters.hpp"

namespace PHOENIX::GuiMode {

int run( SystemParameters& system, const ProjectDirective& project,
         const std::vector<std::string>& boot_tokens, bool auto_suffix ) {
    PHOENIX::SimulationSession::setOutputAutoSuffix( auto_suffix );

    PHOENIX::SimulationSession boot( system );

    if ( system.start_immediately ) {
        if ( !boot.initializeSolver() ) {
            PHOENIX::print::error( "Solver initialization failed: " + boot.error(), PHOENIX::print::Style::ColorText );
            return 1;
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
    }

    auto gui_window = PHOENIX::PhoenixGUI( boot, project, boot_tokens );

    bool running = true;

    if ( boot.hasSolver() )
        boot.startThread();

    while ( running ) {
        PHOENIX::Compute::Device::bindCurrentThread( system.backend, system.cuda_device );

        try {
            running = gui_window.update();
        } catch ( const std::exception& e ) {
            PHOENIX::print::error( std::string( "GUI frame failed: " ) + e.what(),
                                   PHOENIX::print::Style::ColorText );
            running = false;
        }

        if ( system.disableRender && ( !boot.hasSolver() || boot.threadFinished() ) )
            break;
    }

    {
        PHOENIX::SimulationSession& active = gui_window.activeSession();
        if ( active.hasSolver() ) {
            active.halt();

            active.finish();
        }
    }

    return gui_window.exitCode();
}

}


#else

    #include "harness.hpp"
    #include "misc/print.hpp"
    #include "system/phoenix_cli.hpp"

namespace PHOENIX::GuiMode {

int run( SystemParameters& system, const ProjectDirective& project,
         const std::vector<std::string>&, bool ) {
    PHOENIX::print::warn( "GUI requested, but this build has no SFML renderer; running headless." );
    return PHOENIX::Harness::runSimulation( system, project );
}

}

#endif
