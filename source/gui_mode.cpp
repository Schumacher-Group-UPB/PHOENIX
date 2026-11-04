#include "gui_mode.hpp"

#ifdef SFML_RENDER

    #include <iostream>

    #include "core/types.hpp"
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
    // Every interactive GUI run gets its own <workspace>/run_NNN/ output folder,
    // resolved in SimulationSession::initializeSolver() before anything writes a
    // file. This is a RUN-MODE decision: the headless harness, --harness and every
    // existing script keep writing straight into --path, so their recorded output
    // locations do not move. `--runs ... gui` passes false because its per-spec
    // <root>/<name>_NNN directory is already unique.
    PHOENIX::SimulationSession::setOutputAutoSuffix( auto_suffix );

    // Declaration order is load-bearing: PhoenixGUI holds a SimulationSession&
    // for its whole lifetime. Declaring the session FIRST means it is destroyed
    // LAST, so the GUI is gone before the boot session (and any solver inside
    // it). Reversing these two is a use-after-free at scope exit. Sessions the
    // GUI creates later for itself are owned by the GUI and destroyed with it.
    PHOENIX::SimulationSession boot( system );

    // `-start` skips the Setup workspace: the solver is built straight from the
    // parsed command line and the run begins immediately. WITHOUT it the GUI opens
    // in AppMode::Setup with no solver at all, so initializeSolver() must not run
    // here — building a solver the user has not asked for would allocate the whole
    // grid and compile kernels for a configuration they are about to change.
    if ( system.start_immediately ) {
        if ( !boot.initializeSolver() ) {
            PHOENIX::print::error( "Solver initialization failed: " + boot.error(), PHOENIX::print::Style::ColorText );
            return 1;
        }

        // Only meaningful for the run the command line describes; a run launched
        // from the Setup window is built from a runstring, which carries no
        // timeline file.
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

    // Only a session that HAS a solver has a worker to start; without -start the
    // first thread is started by the Setup Launch button instead.
    if ( boot.hasSolver() )
        boot.startThread();

    // The GUI's lifetime is governed by the WINDOW, not by simulation time: the
    // GUI has a stopped state and must stay open in it (a Stop, or reaching t_max,
    // must not close the application).
    //
    // Both endings are handled inside the GUI: it polls session.threadFinished()
    // each frame and runs the same teardown the Stop button requests (freeze
    // panels, detach the registries, finish(), destroy the solver), so there is
    // nothing to poll here — `running` goes false only when the user closes the
    // window.
    while ( running ) {
        running = gui_window.update();

        // --disableRender creates no window and no GuiApp at all (PhoenixGUI's
        // update() then returns true unconditionally), so there is nothing to
        // govern the lifetime and nothing that could poll the session. End with the
        // solver instead, the way the headless harness does; without -start there is
        // no solver and nothing would ever finish, so the flag is what bounds this.
        if ( system.disableRender && ( !boot.hasSolver() || boot.threadFinished() ) )
            break;
    }

    // The window was closed. Act on whatever session is CURRENT — a Launch may have
    // replaced the boot one, and that replacement is owned by the GUI.
    //
    // If the GUI already tore the run down (Stop, or end-of-run) the session has no
    // solver left and there is nothing to do — finish() was called back then, while
    // the solver was still alive.
    //
    // Otherwise the user closed the window on a still-running solver: halt()
    // signals + wakes + joins but deliberately KEEPS the solver, which finish()
    // still needs for finalize(). The session destructor does the destroying.
    {
        PHOENIX::SimulationSession& active = gui_window.activeSession();
        if ( active.hasSolver() ) {
            active.halt();

            // Benchmark auto-export, finishCMD, finalize and the timing summary live
            // in the session, so this run mode and the headless one share one
            // end-of-run path.
            active.finish();
        }
    }

    return 0;
}

} // namespace PHOENIX::GuiMode

#else // !SFML_RENDER

    #include "harness.hpp"
    #include "misc/print.hpp"
    #include "system/phoenix_cli.hpp"

namespace PHOENIX::GuiMode {

// Without SFML there is no window to drive, but main() may still reach this
// entry point (disableRender is forced true in such a build, yet keeping the
// symbol defined means no dispatch site needs an #ifdef). Forward to the
// headless harness rather than silently doing nothing, so the run still happens.
int run( SystemParameters& system, const ProjectDirective& project,
         const std::vector<std::string>&, bool ) {
    PHOENIX::print::warn( "GUI requested, but this build has no SFML renderer; running headless." );
    return PHOENIX::Harness::runSimulation( system, project );
}

} // namespace PHOENIX::GuiMode

#endif // SFML_RENDER
