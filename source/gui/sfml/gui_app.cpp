/**
 * @file gui_app.cpp
 * @brief The GUI application shell: launch/stop lifecycle, per-frame sequence and the facade.
 */

#include "gui/phoenix_gui.hpp"

#include <iostream>
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/solver_thread.hpp"
#include "session/simulation_session.hpp"
#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"

#ifdef SFML_RENDER

#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "imgui.h"
#include "imgui-SFML.h"

#include "gui/core/colormap_store.hpp"
#include "gui/core/dock_layout.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/imgui_surface.hpp"
#include "gui/core/launch_runstring.hpp"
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
#include "gui/render/panel_export.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/overview_window.hpp"
#include "gui/windows/snapshot_manager.hpp"
#include "gui/windows/tracked_cuts.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/windows/tracked_topology.hpp"
#include "gui/windows/window_registry.hpp"
#include "system/change_timeline.hpp"
#include "system/definition/system_catalog.hpp"
#include "system/phoenix_cli.hpp"
#include "system/phoenix_project.hpp"
#include "system/phoenix_resume.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Wall-clock stage timer for the launch path; logs a stage that took at least 5 ms.
 */
struct StageTimer {
    const char*                            name; ///< TODO
    std::chrono::steady_clock::time_point  t0 = std::chrono::steady_clock::now(); ///< TODO
    /**
     * @brief TODO
     * @param[in] n [const char*] TODO
     */
    explicit StageTimer( const char* n ) : name( n ) {}
    /**
     * @brief TODO
     */
    ~StageTimer() {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0 ).count();
        if ( ms >= 5.0 )
            PHOENIX::print::info( std::string( "Launch: " ) + name + " " +
                                  PHOENIX::CLIO::to_str( ms ) + " ms" );
    }
};

/**
 * @brief Lowercases a matrix name and drops underscores, spaces and hyphens.
 * Both the declared name and the display label reduce to one key, so a CLI analysis spec can
 * name a matrix either way.
 * @param[in] raw [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string normalizeMatrixName( const std::string& raw ) {
    std::string n;
    for ( char c : raw ) {
        const char l = (char)std::tolower( (unsigned char)c );
        if ( l == '_' || l == ' ' || l == '-' ) continue;
        n += l;
    }
    return n;
}

/**
 * @brief Index of the matrix registry row matching @p name, or -1 when no row does.
 * Tried in document order: the declared matrix name, then the display label, then the declared
 * group tag (its first member).
 * @param[in] ctx [const GuiContext&] TODO
 * @param[in] name [const std::string&] TODO
 * @return [int] TODO
 */
int findMatrixRow( const GuiContext& ctx, const std::string& name ) {
    const std::string want = normalizeMatrixName( name );
    if ( want.empty() ) return -1;

    for ( int i = 0; i < ctx.matrices.count(); ++i )
        if ( normalizeMatrixName( ctx.matrices[i].name ) == want ) return i;
    for ( int i = 0; i < ctx.matrices.count(); ++i )
        if ( normalizeMatrixName( ctx.matrices[i].label ) == want ) return i;
    for ( int i = 0; i < ctx.matrices.count(); ++i )
        if ( !ctx.matrices[i].group.empty() && normalizeMatrixName( ctx.matrices[i].group ) == want )
            return i;
    return -1;
}

}

/**
 * @brief TODO
 */
class GuiApp {
   public:
    /**
     * @brief Binds the services to @p session and seeds the aggregated context.
     * Members initialise in declaration order with ctx_ last, since it aggregates references to
     * every member above it. solver_ctl_ and timeline_recorder_ bind to session state that exists
     * as soon as the session does; attachSystem/attachSolver/attach rebind all three when a Launch
     * replaces the session.
     * @param[in,out] session [SimulationSession&] TODO
     * @param[in] project [const ProjectDirective&] TODO
     * @param[in] boot_tokens [const std::vector<std::string>&] TODO
     */
    explicit GuiApp( SimulationSession& session, const ProjectDirective& project,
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

    /**
     * @brief The session currently displayed.
     * End-of-application teardown must act on whatever session is current, not on the boot
     * session this object happens to own.
     * @return [SimulationSession&] TODO
     */
    SimulationSession& session() { return *session_; }

    /**
     * @brief Joins any launch worker, then tears the surfaces down in order.
     * A launch still building must be joined before anything it touches is destroyed; an
     * un-consumed future would destroy the finished session itself. Popouts and the capture
     * surface go before the main surface, which must not leave other ImGui-SFML contexts
     * registered behind it.
     */
    ~GuiApp() {
        if ( launch_job_ ) {
            if ( launch_job_->thread.joinable() ) launch_job_->thread.join();
            launch_job_.reset();
        }
        popouts_.shutdown();
        exporter_.shutdown();
        surface_.destroy();
    }

    /**
     * @brief One-time application setup: everything that belongs to the process, not to a run.
     * None of it may be redone per session: recreating the surface would destroy the live
     * ImGui/ImPlot contexts and every popout with them, and rebuilding the colormaps would
     * invalidate the colormap ids the panels already hold. The capture surface is created here so
     * its hidden host window never appears at the moment of a capture; init() then lands back on
     * the main surface.
     * @note A boot `--project export` seeds the Setup checkbox and also registers the end-of-run
     * write on the boot session, which never passes through the Setup Launch path below.
     */
    void init() {
        colormaps_.build();
        surface_.create( 1920, 1080, "PHOENIX", colormaps_, true, "imgui.ini" );
        exporter_.ensureCreated();
        surface_.makeCurrent();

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

    /**
     * @brief Per-session setup: everything bound to one run.
     * Split out of init() so the same work is redone for a later run without touching the
     * process-level state. The default layout is auto-loaded once per process, not once per
     * session, because loadLayout() rebuilds the panel set and would throw away the previous
     * run's retained result panels. A live view is added only when a solver exists and no live
     * panel survived; retained result panels must not count as live ones.
     */
    void onSessionLaunched() {
        auto& sys = session_->system();

        windows_.run_summary.reset();

        catalog_.noteActive( sys.system_name, PHOENIX::System::activeSystemText() );

        if ( Solver* solver = session_->solver() )
            matrices_.build( *solver );
        else
            matrices_.detach();

        env_histories_.build( sys );
        matrix_stats_.rebuild( ctx_ );

        if ( !layout_autoloaded_ ) {
            layout_autoloaded_        = true;
            const std::string def     = sys.filehandler.workspacePath + "default.layout";
            if ( std::filesystem::exists( def ) )
                applyLayout( def );
        }

        if ( session_->hasSolver() ) {
            bool has_live_panel = false;
            for ( const auto& p : panels_.panels )
                if ( !p.is_result ) has_live_panel = true;
            if ( !has_live_panel )
                panels_.add( ctx_, 0 );
        }

        if ( Solver* solver = session_->solver() )
            envelopes_.build( *solver );
        else
            envelopes_.buildFromSystem( sys );

        registerCliAnalysis();

        windows_.parameters.initDefaults( sys );

        setup_.seedFrom( sys );

        ctx_.mode = session_->hasSolver() ? AppMode::Running : AppMode::Setup;

        solver_ctl_.setPaused( ctx_.mode == AppMode::Running && setup_.start_paused );
    }

    /**
     * @brief Seeds the tracked-point, tracked-cut and topology models from the CLI analysis specs.
     * A spec's matrix name is resolved against the registry with findMatrixRow(). Runs once per
     * process, since a relaunch re-enters onSessionLaunched() and the registered entities must not
     * be duplicated.
     */
    void registerCliAnalysis() {
        if ( cli_analysis_registered_ ) return;
        if ( !session_->hasSolver() ) return;
        auto& sys = session_->system();

        bool point_added = false, cut_added = false, topology_added = false;

        for ( std::size_t si = 0; si < sys.analysis_point_tracks.size(); ++si ) {
            const auto& spec = sys.analysis_point_tracks[si];
            const int mi = findMatrixRow( ctx_, spec.matrix );
            if ( mi < 0 ) continue;

            TrackedPoint tp;
            tp.matrix_idx = mi;
            tp.engine_idx = (int)si;
            tp.col        = spec.col;
            tp.row        = spec.row;
            tp.x_phys     = (float)( ( spec.col + 0.5 ) * (double)sys.p.dx - 0.5 * (double)sys.p.L_x );
            tp.y_phys     = (float)( ( spec.row + 0.5 ) * (double)sys.p.dy - 0.5 * (double)sys.p.L_y );
            if ( !spec.tag.empty() ) {
                tp.label = spec.tag;
            } else {
                char lbuf[128];
                std::snprintf( lbuf, sizeof( lbuf ), "%s @ (%d,%d)  t\xe2\x82\x80=%.1fps",
                               ctx_.matrices[mi].label.c_str(), spec.col, spec.row, (double)sys.p.t );
                tp.label = lbuf;
            }
            tp.is_complex = ctx_.matrices[mi].isComplex();
            const int eidx = tp.engine_idx;
            tracked_points_.add( std::move( tp ), nullptr, eidx );
            point_added = true;
        }

        for ( std::size_t si = 0; si < sys.analysis_cut_tracks.size(); ++si ) {
            const auto& spec = sys.analysis_cut_tracks[si];
            const int mi = findMatrixRow( ctx_, spec.matrix );
            if ( mi < 0 ) continue;

            TrackedCut tc;
            tc.matrix_idx  = mi;
            tc.engine_idx  = (int)si;
            tc.slice_axis  = spec.slice_axis;
            tc.slice_index = spec.slice_index;
            tc.slice_len   = ( spec.slice_axis == 0 ) ? (int)sys.p.N_r : (int)sys.p.N_c;
            tc.is_complex  = ctx_.matrices[mi].isComplex();
            if ( !spec.tag.empty() ) {
                tc.label = spec.tag;
            } else {
                char lbuf[160];
                const char axis_ch = ( spec.slice_axis == 0 ) ? 'X' : 'Y';
                std::snprintf( lbuf, sizeof( lbuf ), "%s | %c-cut @ %d  t\xe2\x82\x80=%.1fps",
                               ctx_.matrices[mi].label.c_str(), axis_ch, spec.slice_index,
                               (double)sys.p.t );
                tc.label = lbuf;
            }
            tracked_cuts_.cuts.push_back( std::move( tc ) );
            cut_added = true;
        }

        for ( std::size_t si = 0; si < sys.analysis_topology_tracks.size(); ++si ) {
            const auto& spec = sys.analysis_topology_tracks[si];
            const int mi = findMatrixRow( ctx_, spec.matrix );
            if ( mi < 0 ) continue;
            TrackedTopology tt;
            tt.matrix_idx = mi;
            tt.engine_idx = (int)si;
            tt.matrix     = ctx_.matrices[mi].name;
            tt.label      = spec.tag.empty() ? ctx_.matrices[mi].label : spec.tag;
            tt.center_x   = spec.center_x;
            tt.center_y   = spec.center_y;
            tt.radius     = spec.radius;
            tracked_topologies_.add( std::move( tt ) );
            topology_added = true;
        }

        if ( !sys.analysis_matrix_stats.empty() )
            ctx_.windows.overview.open = true;

        if ( point_added )    ctx_.windows.tracked_points.open = true;
        if ( cut_added )      ctx_.windows.tracked_cuts.open   = true;
        if ( topology_added ) ctx_.windows.topology.open       = true;

        const bool has_observables = !sys.analysis_observables.empty();
        if ( has_observables )              ctx_.windows.observables.open = true;
        if ( !sys.analysis_mode_tracks.empty() ) ctx_.windows.mode.open  = true;

        cli_analysis_registered_ = point_added || cut_added || topology_added
                                   || !sys.analysis_matrix_stats.empty()
                                   || has_observables || !sys.analysis_mode_tracks.empty();
    }

    /**
     * @brief Ends the run and keeps everything it produced.
     * Called from a frame boundary only, never while windows render: every step pulls the ground
     * out from under objects the windows read. Steps 1-5 run while the solver is still alive and
     * step 6 is what destroys it; reordering any of them past step 6 is a use-after-free or a blit
     * from freed device memory.
     */
    void onSessionStopped() {
        auto& sys = session_->system();

        solver_ctl_.setPaused( false );

        session_->halt();

        session_->finish();

        const std::vector<int> frozen_panels = freezePanelsAsResults();

        windows_.run_summary.capture( ctx_, frozen_panels );
        windows_.run_summary.open = true;

        windows_.benchmark.captureStoppedTimings( ctx_ );

        matrices_.detach();

        envelopes_.buildFromSystem( sys );

        solver_ctl_.setThreadRunning( false );
        solver_ctl_.detachSolver();

        session_->stop();

        ctx_.mode = AppMode::Setup;

        notifications_.push( NotificationLevel::Info, "Run stopped",
                             "Solver released. Panels, plots and tracked series are kept as results; "
                             "the Run Summary window holds the final statistics." );
    }

    /**
     * @brief Outcome of a launch built on the worker thread.
     */
    struct LaunchResult {
        std::unique_ptr<SimulationSession> session;  ///< built session, or null on failure
        std::string                        error;    ///< failure message (when session is null)
    };

    /**
     * @brief A launch in flight; only the blocking solver build runs on the worker.
     * initializeSolver() does device selection, kernel warm-up and the initial matrix dump, which
     * used to freeze the render thread for its whole duration. Everything that touches GUI state
     * (registries, layouts, panels, notifications) runs on the render thread in finishLaunch(), at
     * a frame boundary.
     */
    struct LaunchJob {
        std::thread   thread; ///< TODO
        std::promise<LaunchResult> promise; ///< TODO
        std::future<LaunchResult>  future; ///< TODO
        std::vector<std::string>   warnings; ///< validator notes, kept for finishLaunch
    };

    /**
     * @brief Starts building a session from @p runstring on the launch thread.
     * Parsing and validation stay on this thread: they are cheap, give immediate feedback, and
     * swap the process-global active system document that every window reads each frame, so they
     * must never overlap a frame. The worker touches no GuiApp state; the result travels back
     * through the promise, whose readiness is the happens-before edge for every field.
     * @param[in] runstring [const std::string&] TODO
     */
    void startLaunch( const std::string& runstring ) {
        if ( launch_job_ ) return;

        LaunchCandidate cand = prepareLaunch( runstring );
        if ( !cand.ok() ) {
            windows_.setup.setLaunchReport( false, cand.errors, cand.warnings );
            notifications_.push( NotificationLevel::Error, "Launch rejected",
                                 cand.errors.empty() ? "Configuration is invalid."
                                                     : cand.errors.front() );
            return;
        }

        launch_job_           = std::make_unique<LaunchJob>();
        launch_job_->warnings = cand.warnings;
        launch_job_->future   = launch_job_->promise.get_future();
        launch_t0_            = std::chrono::steady_clock::now();
        ctx_.launch_busy      = true;
        ctx_.launch_stage     = "Building solver...";

        LaunchJob* job = launch_job_.get();
        auto params = std::move( cand.system );
        job->thread = std::thread( [job, params = std::move( params )]() mutable {
            LaunchResult res;
            try {
                auto next = std::make_unique<SimulationSession>( std::move( params ) );
                if ( next->initializeSolver() ) res.session = std::move( next );
                else                            res.error   = next->error();
            } catch ( const std::exception& e ) {
                res.session.reset();
                res.error = e.what();
            } catch ( ... ) {
                res.session.reset();
                res.error = "unknown (non-std::exception)";
            }
            job->promise.set_value( std::move( res ) );
        } );
    }

    /**
     * @brief Consume a finished launch job; finish the launch on this thread.
     */
    void pollLaunchJob() {
        if ( !launch_job_ ) return;
        LaunchJob& job = *launch_job_;
        if ( job.future.wait_for( std::chrono::milliseconds( 0 ) ) != std::future_status::ready )
            return;

        LaunchResult       res      = job.future.get();
        std::vector<std::string> warnings = std::move( job.warnings );
        if ( job.thread.joinable() ) job.thread.join();
        launch_job_.reset();
        ctx_.launch_busy  = false;
        ctx_.launch_stage = "";

        if ( !res.session ) {
            const std::string err = res.error.empty() ? "Configuration is invalid." : res.error;
            windows_.setup.setLaunchReport( false, { err }, std::move( warnings ) );
            notifications_.push( NotificationLevel::Error, "Launch failed", err );
            return;
        }
        finishLaunch( std::move( res.session ), std::move( warnings ) );
    }

    /**
     * @brief Adopts the session the launch thread built and rebinds every reference into it.
     * Runs at the same frame boundary as onSessionStopped(), for a stronger reason: the swap
     * destroys the previous SystemParameters, which every window holds references into (envelope
     * source_env pointers, registry labels, live editor values), so doing it mid-render is a
     * use-after-free. An import restores the GUI-only members after the registries are rebuilt and
     * before the worker starts, because the layout must be applied before the next NewFrame.
     * @param[in] next [std::unique_ptr<SimulationSession>] TODO
     * @param[in] warnings [std::vector<std::string>] TODO
     */
    void finishLaunch( std::unique_ptr<SimulationSession> next, std::vector<std::string> warnings ) {
        if ( setup_.export_project ) {
            next->setProjectExport( setup_.export_path, setup_.export_profile );
            next->setProjectExportExtras( [this]( PHOENIX::PhoenixSaveData& data ) {
                attachProjectExtras( data );
            } );
        }

        const bool import_restore = setup_.import_staged;
        if ( import_restore ) {
            std::vector<std::string> log;
            std::string              restore_err;
            if ( !PHOENIX::applyLoadedProjectData( *next, setup_.imported, setup_.import_directive,
                                                   restore_err, &log ) ) {
                notifications_.push( NotificationLevel::Error, "Import restore failed", restore_err );
                return;
            }
            for ( const auto& m : log )
                notifications_.push( NotificationLevel::Info, "Project import", m );
        }

        if ( session_->hasSolver() )
            onSessionStopped();

        {
            StageTimer stage( "session swap" );
            owned_session_ = std::move( next );
            session_       = owned_session_.get();
        }

        ctx_.session = session_;
        solver_ctl_.attachSystem( session_->system() );
        solver_ctl_.attachSolver( session_->solver() );
        solver_ctl_.attachThreadState( &session_->threadState() );
        timeline_recorder_.attach( session_->system().timeline );

        {
            StageTimer stage( "session registries" );
            onSessionLaunched();
        }

        if ( import_restore ) {
            auto& imported = setup_.imported;
            auto& d        = setup_.import_directive;

            if ( !PHOENIX::projectExcludes( d, "layout" )
                 && ( !imported.layout_ini.empty() || !imported.panels_json.empty() ) ) {
                LayoutState layout_state;
                layout_state.imgui_ini_snapshot = imported.layout_ini;
                std::string layout_err;
                if ( deserializePortableLayout( imported.panels_json, layout_state, layout_err ) ) {
                    popouts_.shutdown();
                    const std::string msg = applyLayoutState( ctx_, layout_state );
                    if ( !msg.empty() )
                        notifications_.push( NotificationLevel::Warning, "Layout restore", msg );
                } else {
                    notifications_.push( NotificationLevel::Warning, "Layout restore", layout_err );
                }
            }
            if ( !PHOENIX::projectExcludes( d, "timeline" ) && !imported.timeline_json.empty()
                 && session_->system().timeline.events.empty() ) {
                if ( !session_->system().timeline.loadFromString( imported.timeline_json ) )
                    notifications_.push( NotificationLevel::Warning, "Timeline restore",
                                         "Failed to parse the embedded timeline.json." );
            }
            if ( !PHOENIX::projectExcludes( d, "snapshots" ) && !imported.snapshots.empty() ) {
                snapshots_.snapshots.clear();
                snapshots_.selected = -1;
                snapshots_.snapshots.reserve( imported.snapshots.size() );
                for ( const auto& ph : imported.snapshots )
                    snapshots_.snapshots.push_back( fromPhoenixSnapshot( ph ) );
            }
            setup_.import_staged = false;
        }

        windows_.setup.setLaunchReport( true, {}, std::move( warnings ) );
        session_->startThread();
        solver_ctl_.setThreadRunning( true );

        if ( import_restore )
            solver_ctl_.setPaused( !session_->system().start_immediately );

        {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - launch_t0_ ).count();
            PHOENIX::print::info( "Launch: session running " + PHOENIX::CLIO::to_str( ms ) +
                                  " ms after the request" );
        }

        notifications_.push( NotificationLevel::Info, "Run started",
                             setup_.start_paused ? "Solver created; paused before the first step."
                                                 : "Solver created and running." );
    }

    /**
     * @brief Attaches the GUI-only members of a Full archive.
     * The workspace view state (imgui.ini as layout.ini, panel content and window-open flags as
     * panels.json), the change timeline and the snapshots; shared by the Save Project dialog and
     * the session's end-export extras provider.
     * @param[in,out] data [PHOENIX::PhoenixSaveData&] TODO
     */
    void attachProjectExtras( PHOENIX::PhoenixSaveData& data ) {
        const auto layout = captureLayout( ctx_ );
        data.layout_ini  = layout.imgui_ini_snapshot;
        data.panels_json = serializePortableLayout( layout );

        if ( timeline_recorder_.timeline && !timeline_recorder_.timeline->events.empty() )
            data.timeline_json = timeline_recorder_.timeline->toJson();

        data.snapshots.clear();
        for ( const auto& s : snapshots_.snapshots )
            data.snapshots.push_back( toPhoenixSnapshot( s ) );
    }

    /**
     * @brief Gathers the device matrices and writes the project file.
     * Runs at the post-Render frame boundary so captureLayout() sees the finished frame's window
     * geometry, and parks the solver around the device-to-host gather. Success and failure are
     * reported through the notification centre.
     * @param[in] req [const ProjectSaveRequest&] TODO
     */
    void performProjectSave( const ProjectSaveRequest& req ) {
        PHOENIX::PhoenixSaveData data;
        std::string              err;

        {
            ScopedSolverPause pause( solver_ctl_ );
            if ( !PHOENIX::buildProjectSaveData( *session_, req.profile, data, err ) ) {
                notifications_.push( NotificationLevel::Error, "Project save failed", err );
                return;
            }
        }
        if ( !req.staged_content.empty() ) data.runstring = req.staged_content;

        if ( req.profile == PhoenixProfile::Full )
            attachProjectExtras( data );

        if ( PHOENIX::PhoenixProject::save( req.path, data, err ) )
            notifications_.push( NotificationLevel::Info, "Project saved", req.path );
        else
            notifications_.push( NotificationLevel::Error, "Project save failed", err );
    }

    /**
     * @brief Renders every registered window and tab offscreen and writes one PNG each.
     * Runs at the frame boundary, so the offscreen contexts may be switched in and out. The
     * candidate list is the dispatch table itself, so a newly registered window or tab needs no
     * change here. Conditional FFT popouts are enabled for the batch and their toggles restored
     * afterwards; a popout with no data renders no frame and is skipped.
     */
    void runPendingScreenshot() {
        if ( !ctx_.pending_screenshot ) return;
        ctx_.pending_screenshot.reset();

        auto&             sys = ctx_.system();
        const std::string dir = exportDir( sys, ExportKind::Screenshot );

        const bool tev_fft_saved = ctx_.windows.tracked_points.show_fft_;
        ctx_.windows.tracked_points.show_fft_ = true;
        struct CutToggle { int cut; bool spatial; bool saved; };
        std::vector<CutToggle> cut_toggles;
        for ( int i = 0; i < (int)ctx_.tracked_cuts.cuts.size(); i++ ) {
            auto& tc = ctx_.tracked_cuts.cuts[i];
            cut_toggles.push_back( { i, true, tc.show_spatial_fft } );
            tc.show_spatial_fft = true;
            cut_toggles.push_back( { i, false, tc.show_temporal_fft } );
            tc.show_temporal_fft = true;
        }
        const AppMode mode_saved  = ctx_.mode;
        const int     force_saved = ctx_.screenshot_force_tab;

        int total = 0, ok = 0, skipped = 0, failed = 0;
        {
            ScopedSolverPause pause( solver_ctl_ );

            const WindowTable table = buildWindowTable( ctx_, true );
            for ( const auto& e : table ) {
                ctx_.mode = ( e.id == "Setup##setup" ) ? AppMode::Setup : AppMode::Running;

                const bool was_open = e.open ? *e.open : true;
                if ( e.open ) *e.open = true;

                const auto capture = [&]( int tab_index, const std::string& component, const char* kind ) {
                    ++total;
                    ctx_.screenshot_force_tab = tab_index;
                    sf::Image img = exporter_.captureWindow( ctx_, e.id, e.render );
                    if ( img.getSize().x == 0 || img.getSize().y == 0 ) {
                        ++skipped;
                        return;
                    }
                    const std::string path = uniqueExportPath(
                        dir, exportFileName( "screenshot", component, (double)sys.p.t, kind, "png" ) );
                    if ( img.saveToFile( path ) ) ++ok;
                    else                          ++failed;
                };

                capture( e.tabs.empty() ? -1 : 0, stripImGuiId( e.id ), "window" );
                for ( int i = 0; i < (int)e.tabs.size(); i++ )
                    capture( i, stripImGuiId( e.id ) + "_" + e.tabs[i], "tab" );

                ctx_.screenshot_force_tab = force_saved;
                if ( e.open ) *e.open = was_open;
            }
        }

        ctx_.mode = mode_saved;
        ctx_.screenshot_force_tab = force_saved;
        ctx_.windows.tracked_points.show_fft_ = tev_fft_saved;
        for ( const auto& t : cut_toggles ) {
            auto& tc = ctx_.tracked_cuts.cuts[t.cut];
            if ( t.spatial ) tc.show_spatial_fft = t.saved;
            else             tc.show_temporal_fft = t.saved;
        }

        if ( failed > 0 )
            notifications_.push( NotificationLevel::Warning, "Screenshot",
                                 std::to_string( ok ) + " of " + std::to_string( total ) +
                                     " window/tab(s) captured to " + dir + "; " +
                                     std::to_string( failed ) + " failed" );
        else if ( ok > 0 )
            notifications_.push( NotificationLevel::Info, "Screenshot",
                                 std::to_string( ok ) + " of " + std::to_string( total ) +
                                     " window/tab(s) captured to " + dir );
        else
            notifications_.push( NotificationLevel::Warning, "Screenshot",
                                 "No windows captured (" + std::to_string( skipped ) +
                                     " skipped/not open)." );
    }

    /**
     * @brief Stages a .phoenix into the pre-launch configuration.
     * The project's config is the base, overlaid by the boot CLI tokens (CLI > project), and the
     * Setup's own staged structural edits win at launch. With @p run_now the launch runstring is
     * composed and a pending launch raised, so finishLaunch() restores the saved state; otherwise
     * only the staged state and the diff panel are populated.
     * @param[in] req [const SetupImportRequest&] TODO
     * @param[in] run_now [bool] TODO
     */
    void stageProjectImport( const SetupImportRequest& req, bool run_now ) {
        PHOENIX::PhoenixLoadData project;
        std::string               err;
        if ( !PHOENIX::PhoenixProject::load( req.directive.file, project, err ) ) {
            notifications_.push( NotificationLevel::Error, "Project import failed", err );
            return;
        }

        if ( !project.system_definition.empty() && !project.system_name.empty() ) {
            std::string reg_err;
            if ( !PHOENIX::System::registerSystemText( project.system_name, project.system_definition, reg_err ) ) {
                notifications_.push( NotificationLevel::Error, "Project import rejected", reg_err );
                return;
            }
            catalog_.noteActive( project.system_name, project.system_definition );
        }

        const std::string base = composeImportedRunstring( project.config_runstring, boot_tokens_ );
        LaunchCandidate    cand = prepareLaunch( base );
        if ( !cand.ok() ) {
            notifications_.push( NotificationLevel::Error, "Project import rejected",
                                 cand.errors.empty() ? "Configuration is invalid." : cand.errors.front() );
            return;
        }

        ProjectDirective d = req.directive;
        d.verb = ProjectDirective::Verb::Import;
        if ( !req.restore_matrices ) d.exclude.push_back( "matrices" );
        if ( !req.restore_state )    d.exclude.push_back( "state" );
        if ( !req.restore_layout )   d.exclude.push_back( "layout" );
        if ( !req.restore_snapshots ) d.exclude.push_back( "snapshots" );
        if ( !req.restore_timeline ) d.exclude.push_back( "timeline" );

        const std::string current = composeLaunchRunstring( ctx_.system(), setup_.staged );
        const auto        diff    = PHOENIX::buildProjectDiff( project.config_runstring, current );

        setup_.imported         = std::move( project );
        setup_.import_directive = d;
        setup_.import_runstring = base;
        setup_.import_diff      = diff;
        setup_.import_staged    = true;
        setup_.seedFrom( *cand.system );

        if ( run_now ) {
            const std::string runstring = composeLaunchRunstringFromBase( setup_.import_runstring, setup_.staged );
            notifications_.push( NotificationLevel::Info, "Project imported", req.directive.file );
            ctx_.pending_launch = runstring;
        } else {
            notifications_.push( NotificationLevel::Info, "Project imported (staged)",
                                 req.directive.file + " — review the diff, then Launch." );
        }
    }

    /**
     * @brief Converts every panel into an immutable result panel: frozen, unbound, self-contained.
     * The Run Summary uses the returned ids to decide what its Dismiss button owns, so panels kept
     * from an earlier run are excluded. The source data is retained rather than the rendered image,
     * because a result panel keeps switching transform and colormap after the solver is gone.
     * Real-valued matrices retain result_real only; the render path branches on
     * result_is_complex, never on a null complex buffer. Only the visible label changes: the
     * "##view_N" suffix is rebuilt from the same panel_id, so the window reappears under the new
     * title in the dock node saved_dock_id names.
     * @return [std::vector<int>] The ids of the panels frozen by this stop.
     */
    std::vector<int> freezePanelsAsResults() {
        auto& sys = session_->system();
        std::vector<int> frozen_ids;
        for ( auto& p : panels_.panels ) {
            if ( p.is_result ) continue;

            const std::string label = ctx_.matrices.validIndex( p.selected )
                                          ? ctx_.matrices[p.selected].label
                                          : stripImGuiId( p.title );

            if ( ctx_.matrices.validIndex( p.selected ) ) {
                const auto&  desc = ctx_.matrices[p.selected];
                const size_t need = (size_t)sys.p.N_c * (size_t)sys.p.N_r;
                auto lock = solver_ctl_.displayLock();
                if ( desc.complex_mat ) {
                    const auto& hd = desc.complex_mat->getDisplayData();
                    if ( hd.size() >= need ) {
                        p.result_complex.assign( hd.begin(), hd.begin() + need );
                        p.result_is_complex = true;
                    }
                } else if ( desc.real_mat ) {
                    const auto& hd = desc.real_mat->getDisplayData();
                    if ( hd.size() >= need ) {
                        p.result_real.assign( hd.begin(), hd.begin() + need );
                        p.result_is_complex = false;
                    }
                }
                if ( !p.result_complex.empty() || !p.result_real.empty() ) {
                    p.result_N_c   = (int)sys.p.N_c;
                    p.result_N_r   = (int)sys.p.N_r;
                    p.result_label = label;
                }
            }

            p.is_result = true;
            p.frozen    = true;

            p.selected = -1;

            if ( p.view_mode == MatrixPanel::ViewMode::Surface3D )
                p.view_mode = MatrixPanel::ViewMode::Image2D;
            if ( p.result_N_c == 0 || p.result_N_r == 0 )
                p.view_mode = MatrixPanel::ViewMode::Image2D;

            p.result_L_x = (float)sys.p.L_x;
            p.result_L_y = (float)sys.p.L_y;
            p.result_t   = (double)sys.p.t;
            p.history_region_pick = false;
            p.show_history_region = false;

            p.title = label + " [result]##view_" + std::to_string( p.panel_id );
            frozen_ids.push_back( p.panel_id );
        }
        return frozen_ids;
    }

    /**
     * @brief Runs one frame, keeping the UI alive while the worker is paused.
     * The session is re-read on every use: doFrame() can replace it at its frame boundary, so a
     * SolverThreadState& captured before the call may refer to a destroyed object. While paused the
     * loop keeps rendering and sleeping, then releases the worker on resume; with no solver nothing
     * paces the loop, so a short sleep keeps the Setup workspace from spinning a core.
     * @return [bool] false when the window was closed.
     */
    bool update() {
        solver_ctl_.attachThreadState( &session_->threadState() );

        if ( !doFrame() ) {
            auto& st = session_->threadState();
            st.paused.store( false );
            st.pause_cv.notify_all();
            return false;
        }

        while ( solver_ctl_.paused() && surface_.rw.window.isOpen() ) {
            if ( !doFrame() ) break;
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

    /**
     * @brief Whether the run is currently paused.
     * @return [bool] TODO
     */
    bool paused() const { return solver_ctl_.paused(); }

   private:
    SimulationSession*                 session_ = nullptr; ///< The displayed session; its solver and its ownership are both optional. The boot session belongs to GuiMode::run, sessions a Launch creates belong here.
    std::unique_ptr<SimulationSession> owned_session_; ///< TODO

    ProjectDirective              project_directive_; ///< parsed `--project` directive
    std::vector<std::string>      boot_tokens_;       ///< original CLI tokens, for CLI > project precedence

    ImGuiSurface          surface_; ///< main OS window and its ImGui/ImPlot contexts
    SolverControl         solver_ctl_; ///< TODO
    ColormapStore         colormaps_; ///< TODO
    MatrixRegistry        matrices_; ///< TODO
    EnvelopeRegistry      envelopes_; ///< TODO
    DockLayout            dock_; ///< TODO
    PopoutManager         popouts_{ surface_, colormaps_ }; ///< TODO

    PanelExporter         exporter_{ surface_, colormaps_ }; ///< Offscreen capture surface; declared after surface_/colormaps_ so it is destroyed before them, since shutdown() restores the main context.

    PanelManager          panels_; ///< TODO
    EnvelopeEditorManager env_editors_; ///< TODO
    TrackedPointSeries    tracked_points_; ///< TODO
    TrackedCutSeries      tracked_cuts_; ///< TODO
    TrackedTopologySeries tracked_topologies_; ///< TODO
    EnvelopeHistorySet    env_histories_; ///< TODO
    MatrixStatsSeries     matrix_stats_; ///< TODO
    SnapshotManager       snapshots_; ///< TODO
    TimelineRecorder      timeline_recorder_; ///< TODO
    NotificationCenter    notifications_; ///< TODO

    SetupModel            setup_; ///< Staged structural edits and launch options for the next run; both the Setup window and the Developer window's structural tab edit it.

    System::SystemCatalog catalog_; ///< Selectable system definitions (built-ins plus loaded files), rendered by the Setup picker; process-lifetime, since it survives the relaunch a system switch performs.

    WindowRegistry windows_; ///< TODO

    GuiContext ctx_; ///< Aggregated references handed to every render()/sample() call; initialised after all the members it references.

    bool layout_autoloaded_ = false; ///< TODO

    bool cli_analysis_registered_ = false; ///< TODO

    std::unique_ptr<LaunchJob>            launch_job_; ///< The launch being built on the worker thread; at most one at a time, and the Setup window disables Launch while it runs.
    std::chrono::steady_clock::time_point launch_t0_{}; ///< when the request was raised

    /**
     * @brief Loads a layout file, logging any warning once.
     * Every popped-out window is brought home first: a layout describes the main window's docking
     * state, so its geometry would otherwise apply to windows that are not submitted here.
     * @param[in] path [const std::string&] TODO
     */
    void applyLayout( const std::string& path ) {
        popouts_.shutdown();
        const std::string msg = loadLayout( path, ctx_ );
        if ( !msg.empty() )
            PHOENIX::print::warn( msg );
    }

    /**
     * @brief Runs one event/update/render frame and pumps every surface.
     * ImGui's WantCaptureKeyboard is true whenever keyboard navigation is enabled, so the "user is
     * typing" test for shortcuts is WantTextInput. A pending layout load is applied before NewFrame,
     * because imgui.ini is consumed there. The worker-live flag is recomputed every frame: otherwise
     * an edit could wait for a thread that does not exist yet or mutate memory while the worker
     * iterates. Sampling is skipped without a solver, since appending at a frozen t would push the
     * envelope histories out of their fixed-size buffers. Popouts are pumped here so they keep
     * repainting while paused, and a structural reconcile runs parked on this thread because it
     * reallocates device storage the panel registries must follow.
     * @return [bool] TODO
     * @note Stop, launch, screenshot and layout requests are consumed at the boundary at the end of
     * this function, where no ImGui frame is open on any surface: their handlers destroy or replace
     * objects that every window holds references into.
     */
    bool doFrame() {
        while ( const auto event = surface_.rw.window.pollEvent() ) {
            ImGui::SFML::ProcessEvent( surface_.rw.window, *event );
            if ( event->getIf<sf::Event::Closed>() )
                surface_.rw.window.close();
            if ( const auto* kp = event->getIf<sf::Event::KeyPressed>() ) {
                if ( !ImGui::GetIO().WantTextInput )
                    handleShortcut( kp->code, ctx_ );
            }
        }
        if ( !surface_.rw.window.isOpen() ) return false;

        if ( ctx_.pending_load_layout ) {
            applyLayout( *ctx_.pending_load_layout );
            ctx_.pending_load_layout.reset();
        }

        ImGui::SFML::Update( surface_.rw.window, surface_.rw.tick() );

        auto& kb = ctx_.shortcuts;
        if ( kb.snapshot && session_->hasSolver() ) {
            ScopedSolverPause pause( solver_ctl_ );
            snapshots_.take( *session_->solver() );
        }
        if ( kb.tile )       dock_.tileViews( panels_.openTitles() );
        if ( kb.new_panel )  panels_.add( ctx_, 0 );
        if ( kb.env_editor ) env_editors_.add( ctx_ );
        kb = {};

        {
            auto& st   = session_->threadState();
            ctx_.frame = { st.display_t.load(), st.display_elapsed.load(), st.display_iteration.load(),
                           st.display_mirror_serial.load( std::memory_order_acquire ) };
        }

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

        dock_.renderDockspaceHost( panels_.panels.empty() ? "" : panels_.panels[0].title.c_str() );

        {
            auto& sys = session_->system();
            char title_buf[80];
            if ( ctx_.mode == AppMode::Setup )
                snprintf( title_buf, sizeof( title_buf ), "PHOENIX  |  Setup" );
            else
                snprintf( title_buf, sizeof( title_buf ), "PHOENIX  |  t = %.2f / %.2f ps",
                          (double)sys.p.t, (double)sys.t_max );
            surface_.rw.window.setTitle( title_buf );
        }

        surface_.rw.window.clear( sf::Color( 13, 13, 20 ) );

        const WindowTable table = buildWindowTable( ctx_ );
        windows_.menu_bar.render( ctx_, table );
        for ( const auto& e : table )
            if ( !popouts_.isPoppedOut( e.id ) )
                e.render( ctx_ );

        windows_.projects.render( ctx_ );

        renderNotifications( notifications_ );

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

        runPendingScreenshot();

        if ( session_->hasSolver() && session_->threadFinished() )
            ctx_.pending_stop = true;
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
};

}

namespace PHOENIX {

PhoenixGUI::PhoenixGUI( SimulationSession& session, const ProjectDirective& project,
                        const std::vector<std::string>& boot_tokens )
    : session_( session ), project_( project ), boot_tokens_( boot_tokens ) {
    init();
}

PhoenixGUI::~PhoenixGUI() = default;

void PhoenixGUI::init() {
    if ( session_.system().disableRender ) {
        PHOENIX::print::warn( "SFML Renderer disabled" );
        return;
    }
    impl_ = std::make_unique<Gui::GuiApp>( session_, project_, boot_tokens_ );
    impl_->init();
}

bool PhoenixGUI::update() {
    if ( !impl_ ) return true;
    return impl_->update();
}

SimulationSession& PhoenixGUI::activeSession() {
    return impl_ ? impl_->session() : session_;
}

bool PhoenixGUI::is_paused() const {
    return impl_ ? impl_->paused() : false;
}

}

#else

namespace PHOENIX {

PhoenixGUI::PhoenixGUI( SimulationSession& session, const ProjectDirective& project,
                        const std::vector<std::string>& boot_tokens )
    : session_( session ), project_( project ), boot_tokens_( boot_tokens ) {
    init();
}

PhoenixGUI::~PhoenixGUI() = default;

void PhoenixGUI::init() {}

bool PhoenixGUI::update() {
    return true;
}

SimulationSession& PhoenixGUI::activeSession() {
    return session_;
}

bool PhoenixGUI::is_paused() const {
    return false;
}

}

#endif
