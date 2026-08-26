#include "gui/phoenix_gui.hpp"

#include <iostream>
#include "misc/commandline_io.hpp"
#include "misc/solver_thread.hpp"
#include "solver/solver.hpp"

#ifdef SFML_RENDER

#include <cstdio>
#include <filesystem>
#include <iostream>
#include "imgui.h"
#include "imgui-SFML.h"

#include "gui/core/colormap_store.hpp"
#include "gui/core/dock_layout.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/imgui_surface.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/notifications.hpp"
#include "gui/core/popout_manager.hpp"
#include "gui/core/render_window.hpp"
#include "gui/core/shortcuts.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_dispatch.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/windows/envelope_plot_window.hpp"
#include "gui/windows/snapshot_manager.hpp"
#include "gui/windows/tracked_cuts.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

// ============================================================
// GuiApp - application shell: owns all services, models and
// windows, runs the per-frame event/update/render sequence.
// ============================================================

class GuiApp {
   public:
    explicit GuiApp( Solver& solver )
        : solver_( solver ),
          solver_ctl_( solver ),
          timeline_recorder_( solver.system.timeline ),
          ctx_{ solver_, surface_.rw, solver_ctl_, colormaps_, matrices_, envelopes_,
                dock_, panels_, env_editors_, tracked_points_, tracked_cuts_,
                env_histories_, snapshots_, timeline_recorder_, notifications_, windows_,
                popouts_ } {}

    ~GuiApp() {
        // Popouts first: destroying the main surface must not leave other
        // ImGui-SFML contexts registered behind it.
        popouts_.shutdown();
        surface_.destroy();
    }

    void init() {
        colormaps_.build();

        surface_.create( 1920, 1080, "PHOENIX", colormaps_, /*docking=*/true, "imgui.ini" );

        matrices_.build( solver_ );
        env_histories_.build( solver_.system );

        // Auto-load a saved default layout (in the program's data folder) if
        // present — replaces the default single-panel split.
        {
            const std::string def = solver_.system.filehandler.outputPath + "default.layout";
            if ( std::filesystem::exists( def ) )
                applyLayout( def );
        }
        if ( panels_.panels.empty() )
            panels_.add( ctx_, 0 );
        envelopes_.build( solver_ );

        windows_.parameters.initDefaults( solver_.system );

        // Start paused when no arguments were supplied (moved here from
        // doFrame so the startup policy lives with the rest of init).
        if ( solver_.system.started_without_args )
            solver_ctl_.setPaused( true );
    }

    bool update( double simulation_time, double elapsed_time, size_t iterations, SolverThreadState& st ) {
        solver_ctl_.attachThreadState( &st );

        bool alive = doFrame( simulation_time, elapsed_time, iterations );
        if ( !alive ) {
            // Window closed: stop the solver so main.cu's loop can exit.
            st.paused.store( false );
            st.pause_cv.notify_all();
            return false;
        }

        // Keep UI responsive while paused (solver is blocked on pause_cv)
        while ( solver_ctl_.paused() && surface_.rw.window.isOpen() ) {
            doFrame( simulation_time, elapsed_time, iterations );
            sf::sleep( sf::milliseconds( 16 ) );
        }
        // Unblock solver on resume (handles resume via the pause loop's doFrame() toggling pause)
        if ( surface_.rw.window.isOpen() ) {
            st.paused.store( false );
            st.pause_cv.notify_all();
        }

        return surface_.rw.window.isOpen();
    }

    bool paused() const { return solver_ctl_.paused(); }

   private:
    Solver& solver_;

    // Core services
    ImGuiSurface          surface_; // main OS window + its ImGui/ImPlot contexts
    SolverControl         solver_ctl_;
    ColormapStore         colormaps_;
    MatrixRegistry        matrices_;
    EnvelopeRegistry      envelopes_;
    DockLayout            dock_;
    PopoutManager         popouts_{ surface_, colormaps_ };

    // Shared models
    PanelManager          panels_;
    EnvelopeEditorManager env_editors_;
    TrackedPointSeries    tracked_points_;
    TrackedCutSeries      tracked_cuts_;
    EnvelopeHistorySet    env_histories_;
    SnapshotManager       snapshots_;
    TimelineRecorder      timeline_recorder_;
    NotificationCenter    notifications_;

    // Singleton windows
    WindowRegistry windows_;

    // Aggregated references handed to every render()/sample() call.
    // Must be initialized after all referenced members above.
    GuiContext ctx_;

    // Load a layout file, logging any warnings once (shared by init()'s
    // auto-load and doFrame's pending-load).
    void applyLayout( const std::string& path ) {
        // A layout describes the main window's docking state, so bring every
        // popped-out window home first — otherwise the loaded geometry would
        // apply to windows that are not being submitted here.
        popouts_.shutdown();
        const std::string msg = loadLayout( path, ctx_ );
        if ( !msg.empty() )
            std::cout << CLIO::prettyPrint( msg, CLIO::Control::Warning ) << std::endl;
    }

    bool doFrame( double sim_t, double elapsed, size_t iter ) {
        // --- Event handling ---
        while ( const auto event = surface_.rw.window.pollEvent() ) {
            ImGui::SFML::ProcessEvent( surface_.rw.window, *event );
            if ( event->getIf<sf::Event::Closed>() )
                surface_.rw.window.close();
            if ( const auto* kp = event->getIf<sf::Event::KeyPressed>() ) {
                if ( !ImGui::GetIO().WantCaptureKeyboard )
                    handleShortcut( kp->code, ctx_ );
            }
        }
        if ( !surface_.rw.window.isOpen() ) return false;

        // --- Apply a pending layout load before NewFrame (imgui.ini is
        // consumed there; window geometry/docking must be in place first) ---
        if ( ctx_.pending_load_layout ) {
            applyLayout( *ctx_.pending_load_layout );
            ctx_.pending_load_layout.reset();
        }

        ImGui::SFML::Update( surface_.rw.window, surface_.rw.tick() );

        // --- Run the shortcuts queued by any surface's event loop (they need
        // an active ImGui frame and/or a solver pause, so only the main frame
        // can execute them) ---
        auto& kb = ctx_.shortcuts;
        if ( kb.snapshot ) {
            // Snapshot take does a device->host read while the solver runs — park
            // it so the read is consistent and doesn't race the CUDA graph.
            ScopedSolverPause pause( solver_ctl_ );
            snapshots_.take( solver_ );
        }
        if ( kb.tile )       dock_.tileViews( panels_.openTitles() );
        if ( kb.new_panel )  panels_.add( ctx_, 0 );
        if ( kb.env_editor ) env_editors_.add( ctx_ );
        kb = {};

        ctx_.frame = { sim_t, elapsed, iter };

        // --- Update texture data and tracked series (skip when paused) ---
        if ( !solver_ctl_.paused() ) {
            panels_.updateAll( ctx_ );
            env_histories_.sample( solver_.system, solver_ctl_ );
            tracked_points_.sample( ctx_ );
            tracked_cuts_.sample( ctx_ );
        }

        // --- Remove panels the user closed via the × button ---
        panels_.removeClosed();
        env_editors_.removeClosed();

        // --- Fullscreen dockspace host (transparent central node) ---
        dock_.renderDockspaceHost( panels_.panels.empty() ? "" : panels_.panels[0].title.c_str() );

        // --- Update window title ---
        {
            auto& sys = solver_.system;
            char title_buf[80];
            snprintf( title_buf, sizeof( title_buf ), "PHOENIX  |  t = %.2f / %.2f ps",
                      (double)sys.p.t, (double)sys.t_max );
            surface_.rw.window.setTitle( title_buf );
        }

        // --- Clear & render ---
        surface_.rw.window.clear( sf::Color( 13, 13, 20 ) );

        // Every poppable subwindow renders exactly once per frame: here if it
        // lives in the main window, or in pumpAll() below if it is popped out.
        const WindowTable table = buildWindowTable( ctx_ );
        windows_.menu_bar.render( ctx_, table );
        for ( const auto& e : table )
            if ( !popouts_.isPoppedOut( e.id ) )
                e.render( ctx_ );

        // Not in the table: the menu bar is not a window, and the config
        // dialogs are modal popups with nothing to pop out.
        windows_.config.render( ctx_ );

        renderNotifications( notifications_ );

        // Fire a settled baked-parameter edit as a single re-bake request
        // (≤1 recompile + graph re-capture after a drag).
        solver_ctl_.pollDebouncedDirty();

        ImGui::SFML::Render( surface_.rw.window );

        // --- Capture a pending layout save after Render so the imgui.ini
        // snapshot reflects the finished frame's window geometry ---
        if ( ctx_.pending_save_layout ) {
            saveLayout( *ctx_.pending_save_layout, ctx_ );
            ctx_.pending_save_layout.reset();
        }

        surface_.rw.window.display();

        // Popouts are pumped here, inside doFrame, for two reasons: their
        // frames must not interleave with the main surface's, and the paused
        // loop above calls doFrame — so they keep repainting while paused
        // instead of appearing hung to the OS.
        popouts_.pumpAll( ctx_, table );
        popouts_.processRequests(); // window/context creation, outside any frame
        return true;
    }
};

} // namespace PHOENIX::Gui

namespace PHOENIX {

// ============================================================
// PhoenixGUI facade
// ============================================================

PhoenixGUI::PhoenixGUI( Solver& solver )
    : solver_( solver ) {
    init();
}

PhoenixGUI::~PhoenixGUI() = default;

void PhoenixGUI::init() {
    if ( solver_.system.disableRender ) {
        std::cout << CLIO::prettyPrint( "SFML Renderer disabled", CLIO::Control::Warning ) << std::endl;
        return;
    }
    impl_ = std::make_unique<Gui::GuiApp>( solver_ );
    impl_->init();
}

bool PhoenixGUI::update( double simulation_time, double elapsed_time, size_t iterations, SolverThreadState& st ) {
    if ( !impl_ ) return true;
    return impl_->update( simulation_time, elapsed_time, iterations, st );
}

bool PhoenixGUI::is_paused() const {
    return impl_ ? impl_->paused() : false;
}

} // namespace PHOENIX

#else // !SFML_RENDER

namespace PHOENIX {

PhoenixGUI::PhoenixGUI( Solver& solver )
    : solver_( solver ) {
    init();
}

PhoenixGUI::~PhoenixGUI() = default;

void PhoenixGUI::init() {}

bool PhoenixGUI::update( double, double, size_t, SolverThreadState& ) {
    return true;
}

bool PhoenixGUI::is_paused() const {
    return false;
}

} // namespace PHOENIX

#endif // SFML_RENDER
