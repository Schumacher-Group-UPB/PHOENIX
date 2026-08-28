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

int run( SystemParameters& system ) {
    // Declaration order is load-bearing: PhoenixGUI holds a SimulationSession&
    // for its whole lifetime. Declaring the session FIRST means it is destroyed
    // LAST, so the GUI is gone before the session (and the solver inside it) it
    // references. Reversing these two is a use-after-free at scope exit.
    PHOENIX::SimulationSession session( system );

    // `-start` (system.start_immediately) is parsed but deliberately inert in
    // this stage: the launcher/setup workspace it will switch off does not exist
    // yet, so the GUI run mode always constructs the solver and launches right
    // away. Wiring the flag to a branch that does not exist would be dead code.
    if ( !session.initializeSolver() ) {
        std::cerr << PHOENIX::CLIO::prettyPrint( "Solver initialization failed: " + session.error(),
                                                 PHOENIX::CLIO::Control::FullError ) << std::endl;
        return 1;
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

    auto gui_window = PHOENIX::PhoenixGUI( session );

    bool running = true;

    PHOENIX::SolverThreadState& st = session.threadState();
    session.startThread();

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
        running = gui_window.update( st.display_t.load(), st.display_elapsed.load(), st.display_iteration.load(), st );

        // --disableRender creates no window and no GuiApp at all (PhoenixGUI's
        // update() then returns true unconditionally), so there is nothing to
        // govern the lifetime and nothing that could poll the session. End with
        // the solver instead, the way the headless harness does.
        if ( system.disableRender && session.threadFinished() )
            break;
    }

    // The window was closed. If the GUI already tore the run down (Stop, or
    // end-of-run) the session has no solver left and there is nothing to do —
    // finish() was called back then, while the solver was still alive.
    //
    // Otherwise the user closed the window on a still-running solver, and this
    // is the same sequence onSessionStopped() performs: signal + wake + join,
    // but NOT session.stop() — stop() also destroys the solver and finish()
    // still needs it for finalize(). The session destructor does the destroying.
    if ( session.hasSolver() ) {
        st.stop.store( true );
        st.pause_cv.notify_all();
        session.join();

        // Benchmark auto-export, finishCMD, finalize and the timing summary live
        // in the session, so this run mode and the headless one share one
        // end-of-run path.
        session.finish();
    }

    return 0;
}

} // namespace PHOENIX::GuiMode

#else // !SFML_RENDER

    #include "harness.hpp"

namespace PHOENIX::GuiMode {

// Without SFML there is no window to drive, but main() may still reach this
// entry point (disableRender is forced true in such a build, yet keeping the
// symbol defined means no dispatch site needs an #ifdef). Forward to the
// headless harness rather than silently doing nothing, so the run still happens.
int run( SystemParameters& system ) {
    return PHOENIX::Harness::runSimulation( system );
}

} // namespace PHOENIX::GuiMode

#endif // SFML_RENDER
