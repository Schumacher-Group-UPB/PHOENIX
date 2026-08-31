#include "gui_mode.hpp"

#ifdef SFML_RENDER

    #include <iostream>

    #include "core/types.hpp"
    #include "gui/phoenix_gui.hpp"
    #include "misc/commandline_io.hpp"
    #include "misc/solver_thread.hpp"
    #include "session/simulation_session.hpp"
    #include "solver/solver.hpp"
    #include "system/change_timeline.hpp"
    #include "system/system_parameters.hpp"

namespace PHOENIX::GuiMode {

int run( SystemParameters& system, const ProjectDirective& project,
         const std::vector<std::string>& boot_tokens ) {
    // Every GUI run gets its own <workspace>/run_NNN/ output folder, resolved in
    // SimulationSession::initializeSolver() before anything writes a file. This
    // is a RUN-MODE decision, set here and nowhere else: the headless harness,
    // --harness and every existing script keep writing straight into --path, so
    // their recorded output locations do not move.
    PHOENIX::SimulationSession::setOutputAutoSuffix( true );

    // Declaration order is load-bearing: PhoenixGUI holds a SimulationSession&
    // for its whole lifetime. Declaring the session FIRST means it is destroyed
    // LAST, so the GUI is gone before the boot session (and any solver inside
    // it). Reversing these two is a use-after-free at scope exit. Sessions the
    // GUI creates later for itself are owned by the GUI and destroyed with it.
    PHOENIX::SimulationSession boot( system );

    // `-start` skips the Setup workspace: the solver is built straight from the
    // parsed command line and the run begins immediately, which is exactly what
    // the GUI mode did unconditionally before this stage. WITHOUT it the GUI now
    // opens in AppMode::Setup with no solver at all, so initializeSolver() must
    // not run here — building a solver the user has not asked for would allocate
    // the whole grid and compile kernels for a configuration they are about to
    // change.
    if ( system.start_immediately ) {
        if ( !boot.initializeSolver() ) {
            std::cerr << PHOENIX::CLIO::prettyPrint( "Solver initialization failed: " + boot.error(),
                                                     PHOENIX::CLIO::Control::FullError ) << std::endl;
            return 1;
        }

        // Load timeline for replay if --timeline was provided. Only meaningful
        // for the run the command line describes; a run launched from the Setup
        // window is built from a runstring, which carries no timeline file.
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
    }

    auto gui_window = PHOENIX::PhoenixGUI( boot, project, boot_tokens );

    bool running = true;

    // Only a session that HAS a solver has a worker to start. Without -start the
    // GUI opens on the Setup workspace and the first thread is started by its
    // Launch button instead.
    if ( boot.hasSolver() )
        boot.startThread();

    // The GUI's lifetime is governed by the WINDOW, not by simulation time.
    // Gating on `system.p.t < system.t_max` (as this loop used to) would close
    // the application the moment the simulation stopped advancing — which is
    // precisely what a Stop does, and also what reaching t_max does. The GUI now
    // has a stopped state and must stay open in it.
    //
    // Both endings are handled inside the GUI: it polls session.threadFinished()
    // each frame and runs the same teardown the Stop button requests (freeze
    // panels, detach the registries, finish(), destroy the solver). So there is
    // nothing to poll here — `running` goes false only when the user closes the
    // window.
    while ( running ) {
        running = gui_window.update();

        // --disableRender creates no window and no GuiApp at all (PhoenixGUI's
        // update() then returns true unconditionally), so there is nothing to
        // govern the lifetime and nothing that could poll the session. End with
        // the solver instead, the way the headless harness does. Without -start
        // there is no solver in that configuration and nothing would ever
        // finish, so the flag is what bounds this.
        if ( system.disableRender && ( !boot.hasSolver() || boot.threadFinished() ) )
            break;
    }

    // The window was closed. Act on whatever session is CURRENT — a Launch may
    // have replaced the boot one, and that replacement is owned by the GUI.
    //
    // If the GUI already tore the run down (Stop, or end-of-run) the session has
    // no solver left and there is nothing to do — finish() was called back then,
    // while the solver was still alive.
    //
    // Otherwise the user closed the window on a still-running solver: halt()
    // signals + wakes + joins but deliberately KEEPS the solver, which finish()
    // still needs for finalize(). The session destructor does the destroying.
    {
        PHOENIX::SimulationSession& active = gui_window.activeSession();
        if ( active.hasSolver() ) {
            active.halt();

            // Benchmark auto-export, finishCMD, finalize and the timing summary
            // live in the session, so this run mode and the headless one share
            // one end-of-run path.
            active.finish();
        }
    }

    return 0;
}

} // namespace PHOENIX::GuiMode

#else // !SFML_RENDER

    #include "harness.hpp"
    #include "system/phoenix_cli.hpp"

namespace PHOENIX::GuiMode {

// Without SFML there is no window to drive, but main() may still reach this
// entry point (disableRender is forced true in such a build, yet keeping the
// symbol defined means no dispatch site needs an #ifdef). Forward to the
// headless harness rather than silently doing nothing, so the run still happens.
int run( SystemParameters& system, const ProjectDirective& project,
         const std::vector<std::string>& ) {
    return PHOENIX::Harness::runSimulation( system, project );
}

} // namespace PHOENIX::GuiMode

#endif // SFML_RENDER
