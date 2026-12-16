/**
 * @file gui_app.cpp
 * @brief The GUI application shell: construction, process-level setup, layout loading and the per-frame sequence.
 */

#ifdef SFML_RENDER

#include "gui/sfml/detail/gui_app.hpp"

#include <cstdio>
#include "imgui_internal.h"
#include "misc/print.hpp"
#include "misc/solver_thread.hpp"
#include "solver/solver.hpp"
#include "gui/core/phoenix_theme.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/ui_scale.hpp"
#include "gui/core/workbench.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr const char* kIniFile = "imgui.ini"; ///< The main surface's ImGui ini file in the working directory; also holds the persisted UI scale.

}

GuiApp::GuiApp( SimulationSession& session, const ProjectDirective& project,
                 const std::vector<std::string>& boot_tokens )
    : session_( &session ),
      project_directive_( project ),
      boot_tokens_( boot_tokens ),
      solver_ctl_( session.system(), session.solver() ),
      timeline_recorder_( session.system().timeline ),
      ctx_{ session_, surface_.rw, solver_ctl_, colormaps_, matrices_, envelopes_,
            dock_, panels_, env_editors_, tracked_points_, tracked_cuts_, tracked_topologies_,
            env_histories_, matrix_stats_, snapshots_, timeline_recorder_, notifications_, windows_,
            popouts_, catalog_, setup_ } {}

GuiApp::~GuiApp() {
    if ( launch_job_ ) {
        if ( launch_job_->thread.joinable() ) launch_job_->thread.join();
        launch_job_.reset();
    }
    popouts_.shutdown();
    exporter_.shutdown();
    surface_.destroy();
}

void GuiApp::init() {
    colormaps_.build();
    resolveStartupUiScale();
    guiAppearance().mode = session_->system().gui_theme == "light" ? ThemeMode::Light : ThemeMode::Dark;
    surface_.create( 1920, 1080, "PHOENIX", colormaps_, true, kIniFile );
    registerUiScaleSettings( ctx_.ui_scale );

    cli_shot_ = session_->system().screenshot;
    if ( cli_shot_.hidden )
        PanelExporter::hideWindow( surface_.rw.window );
    if ( cli_shot_.enabled && session_->hasSolver() ) {
        auto& st = session_->threadState();
        if ( cli_shot_.trigger == ScreenshotDirective::Trigger::Time )
            st.hold_at_t.store( cli_shot_.after_t );
        else if ( cli_shot_.trigger == ScreenshotDirective::Trigger::Steps )
            st.hold_at_iteration.store( (size_t)cli_shot_.after_steps );
    }

    if ( project_directive_.verb == ProjectDirective::Verb::Export ) {
        setup_.export_project = true;
        setup_.export_path    = project_directive_.export_path;
        setup_.export_profile = project_directive_.export_profile;
        if ( session_ ) {
            session_->setProjectExport( project_directive_.export_path, project_directive_.export_profile );
            session_->setProjectExportExtras( [this]( PHOENIX::PhoenixSaveData& data ) {
                attachProjectExtras( data );
            } );
        }
    }
    if ( project_directive_.verb == ProjectDirective::Verb::Import )
        ctx_.goto_setup_project_tab = true;

    onSessionLaunched();
}

bool GuiApp::update() {
    solver_ctl_.attachThreadState( &session_->threadState() );

    if ( !doFrame() ) {
        auto& st = session_->threadState();
        st.paused.store( false );
        st.pause_cv.notify_all();
        return false;
    }

    while ( solver_ctl_.paused() && surface_.rw.window.isOpen() ) {
        if ( !doFrame() ) break;
        if ( idle_frames_ >= kIdleFrames && !cli_shot_.enabled )
            pending_event_ = surface_.rw.window.waitEvent( sf::milliseconds( 100 ) );
        else
            sf::sleep( sf::milliseconds( 16 ) );
    }

    if ( surface_.rw.window.isOpen() ) {
        auto& st = session_->threadState();
        st.paused.store( false );
        st.pause_cv.notify_all();
    }

    if ( !session_->hasSolver() )
        sf::sleep( sf::milliseconds( 8 ) );

    return surface_.rw.window.isOpen();
}

void GuiApp::resolveStartupUiScale() {
    UiScaleState& s = ctx_.ui_scale;
    s.cli_explicit  = session_->system().ui_scale_explicit;
    s.persisted     = readPersistedUiScale( kIniFile );
    s.setting       = startupUiScaleSetting( s.cli_explicit ? std::optional<double>( session_->system().ui_scale )
                                                            : std::nullopt,
                                             s.persisted );
    if ( s.setting.automatic ) s.auto_scale = autoUiScale( queryUiScaleEnv( {} ) );
    guiAppearance().scale = (float)effectiveUiScale( s.setting, s.auto_scale );
}

void GuiApp::applyUiScale() {
    UiScaleState& s = ctx_.ui_scale;
    if ( s.pending ) {
        s.setting   = *s.pending;
        s.persisted = *s.pending;
        s.pending.reset();
        ImGui::MarkIniSettingsDirty();
        ui_scale_polled_ = {};
    }
    const auto now = std::chrono::steady_clock::now();
    if ( ( s.setting.automatic || ctx_.windows.preferences.open ) && now - ui_scale_polled_ >= kUiScalePollPeriod ) {
        ui_scale_polled_ = now;
        s.auto_scale     = autoUiScale( queryUiScaleEnv( surface_.rw.window.getNativeHandle() ) );
    }
    const float scale = (float)effectiveUiScale( s.setting, s.auto_scale );
    if ( scale == guiAppearance().scale ) return;
    guiAppearance().scale = scale;
    surface_.refreshAppearance();
}

void GuiApp::applyLayout( const std::string& path ) {
    popouts_.shutdown();
    const std::string msg = loadLayout( path, ctx_ );
    if ( !msg.empty() )
        PHOENIX::print::warn( msg );
}

bool GuiApp::doFrame() {
    const auto handleEvent = [&]( const sf::Event& event ) {
        ImGui::SFML::ProcessEvent( surface_.rw.window, event );
        if ( event.getIf<sf::Event::Closed>() )
            surface_.rw.window.close();
        if ( const auto* kp = event.getIf<sf::Event::KeyPressed>() ) {
            if ( !ImGui::GetIO().WantTextInput )
                handleShortcut( kp->code, ctx_ );
        }
    };
    bool had_event = pending_event_.has_value();
    if ( pending_event_ ) {
        handleEvent( *pending_event_ );
        pending_event_.reset();
    }
    while ( const auto event = surface_.rw.window.pollEvent() ) {
        had_event = true;
        handleEvent( *event );
    }
    idle_frames_ = had_event ? 0 : idle_frames_ + 1;
    if ( !surface_.rw.window.isOpen() ) return false;

    if ( ctx_.pending_load_layout ) {
        applyLayout( *ctx_.pending_load_layout );
        ctx_.pending_load_layout.reset();
    }
    applyUiScale();
    dock_.workbenches.process( ctx_ );

    ImGui::SFML::Update( surface_.rw.window, surface_.rw.tick() );

    auto& kb = ctx_.shortcuts;
    if ( kb.snapshot && session_->hasSolver() ) {
        ScopedSolverPause pause( solver_ctl_ );
        snapshots_.take( *session_->solver() );
    }
    snapshots_.drainIncoming( session_->system() );
    if ( kb.tile )       dock_.tileViews( panels_.openTitles() );
    if ( kb.new_panel )  panels_.add( ctx_, 0 );
    if ( kb.env_editor ) env_editors_.add( ctx_ );
    kb = {};
    processEditorRequests( ctx_ );

    {
        auto& st   = session_->threadState();
        ctx_.frame = { st.display_t.load(), st.display_elapsed.load(), st.display_iteration.load(),
                       st.display_mirror_serial.load( std::memory_order_acquire ) };
    }

    session_->threadState().level_display_wanted.store( panels_.wantsLevelData(), std::memory_order_relaxed );

    solver_ctl_.setThreadRunning( session_->hasSolver()
                                  && session_->state() == SimulationSession::State::Running
                                  && !session_->threadFinished() );

    if ( !solver_ctl_.paused() && session_->hasSolver() ) {
        panels_.updateAll( ctx_ );
        env_histories_.sample( session_->system(), solver_ctl_ );
        tracked_points_.sample( ctx_ );
        tracked_cuts_.sample( ctx_ );
        tracked_topologies_.sample( ctx_ );
        matrix_stats_.sample( ctx_ );
    } else {
        panels_.updateDirty( ctx_ );
    }

    panels_.removeClosed();
    env_editors_.removeClosed();
    panels_.disambiguateTitles();
    env_editors_.refreshTitles( ctx_ );

    {
        auto& sys = session_->system();
        char title_buf[80];
        if ( ctx_.mode == AppMode::Setup )
            snprintf( title_buf, sizeof( title_buf ), "PHOENIX  |  Setup" );
        else
            snprintf( title_buf, sizeof( title_buf ), "PHOENIX  |  t = %s",
                      formatTimeProgress( (double)sys.p.t, (double)sys.t_max ).c_str() );
        surface_.rw.window.setTitle( title_buf );
    }

    surface_.rw.window.clear( themeClearColor() );

    const WindowTable table = buildWindowTable( ctx_ );
    windows_.shell.render( ctx_, table );
    if ( dock_.renderDockspaceHost( panels_.openTitles() ) ) {
        for ( auto& p : panels_.panels )     p.saved_dock_id = dock_.default_dock_id;
        for ( auto& p : env_editors_.panels ) p.saved_dock_id = dock_.default_dock_id;
    }
    for ( const auto& e : table )
        if ( !popouts_.isPoppedOut( e.id ) )
            e.render( ctx_ );

    windows_.projects.render( ctx_ );

    renderNotifications( notifications_ );

    if ( session_->diverged() &&
         statusBanner( BannerLevel::Error, "Run stopped: the state became non-finite", session_->error().c_str(),
                       "Open Run Summary" ) )
        windows_.run_summary.open = true;

    if ( session_->hasSolver() && session_->solver()->structural_reconcile_requested.load() ) {
        ScopedSolverPause pause( solver_ctl_ );
        Solver& solver = *session_->solver();
        solver.structural_reconcile_requested.store( false );
        if ( solver.refreshGuardsAndReconcile() ) {
            matrices_.build( solver );
            envelopes_.build( solver );
        }
    }

    solver_ctl_.pollDebouncedDirty();

    ImGui::SFML::Render( surface_.rw.window );

    if ( grab_workspace_ || !ctx_.pending_window_pngs.empty() ) {
        const sf::Image frame = grabWindowImage( surface_.rw.window );
        if ( grab_workspace_ ) workspace_image_ = frame;
        grab_workspace_ = false;
        for ( const auto& path : ctx_.pending_window_pngs )
            if ( !frame.saveToFile( path ) )
                notifications_.push( NotificationLevel::Warning, "Screenshot", "Could not write " + path );
        ctx_.pending_window_pngs.clear();
    }

    if ( ctx_.pending_save_layout ) {
        (void)saveLayout( *ctx_.pending_save_layout, ctx_ );
        ctx_.pending_save_layout.reset();
    }
    if ( ctx_.pending_save_project ) {
        const ProjectSaveRequest req = *ctx_.pending_save_project;
        ctx_.pending_save_project.reset();
        performProjectSave( req );
    }

    surface_.rw.window.display();

    popouts_.pumpAll( ctx_, table );
    popouts_.processRequests();

    armCliScreenshot();
    runPendingScreenshot();
    if ( quit_requested_ ) {
        surface_.rw.window.close();
        return false;
    }

    if ( session_->hasSolver() && session_->threadFinished() ) {
        session_->join();
        ctx_.pending_stop = true;
    }
    if ( ctx_.pending_stop ) {
        ctx_.pending_stop = false;
        if ( session_->hasSolver() )
            onSessionStopped();
    }

    pollLaunchJob();

    if ( ctx_.pending_launch ) {
        const std::string runstring = *ctx_.pending_launch;
        ctx_.pending_launch.reset();
        startLaunch( runstring );
    }

    if ( ctx_.pending_setup_import ) {
        const SetupImportRequest req = *ctx_.pending_setup_import;
        ctx_.pending_setup_import.reset();
        stageProjectImport( req, req.run_now );
    }
    return true;
}

}

#endif
