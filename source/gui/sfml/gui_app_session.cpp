/**
 * @file gui_app_session.cpp
 * @brief GuiApp run lifecycle: per-session setup, stop, and the asynchronous launch pipeline.
 */

#ifdef SFML_RENDER

#include "gui/sfml/detail/gui_app.hpp"
#include "gui/render/grid_sampling.hpp"

#include <cstdio>
#include <filesystem>
#include "analysis/spectral_analysis.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/solver_thread.hpp"
#include "misc/string_util.hpp"
#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Wall-clock stage timer for the launch path; logs a stage that took at least 5 ms.
 */
struct StageTimer {
    const char*                            name; ///< Stage label printed with the elapsed time.
    std::chrono::steady_clock::time_point  t0 = std::chrono::steady_clock::now(); ///< Time the stage started.
    /**
     * @brief Starts timing a stage.
     * @param[in] n [const char*] Stage label; must outlive the timer.
     */
    explicit StageTimer( const char* n ) : name( n ) {}
    /**
     * @brief Logs the elapsed time when the stage took at least 5 ms.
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
 * @param[in] raw [const std::string&] Name or label as written.
 * @return [std::string] The reduced comparison key.
 */
std::string normalizeMatrixName( const std::string& raw ) {
    std::string n;
    for ( char c : Str::toLower( raw ) ) {
        if ( c == '_' || c == ' ' || c == '-' ) continue;
        n += c;
    }
    return n;
}

/**
 * @brief Index of the matrix registry row matching @p name, or -1 when no row does.
 * Tried in document order: the declared matrix name, then the display label, then the declared
 * group tag (its first member).
 * @param[in] ctx [const GuiContext&] Context whose matrix registry is searched.
 * @param[in] name [const std::string&] Matrix name from a CLI analysis spec.
 * @return [int] Registry row index, or -1 when nothing matches.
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

void GuiApp::onSessionLaunched() {
    auto& sys = session_->system();

    session_->setSnapshotSink( [this]( Solver& solver ) {
        snapshots_.enqueue( SnapshotManager::capture( solver, snapshots_.storage_mode ) );
    } );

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
    windows_.setup.discardRunstringEdits();

    setup_.seedFrom( sys );

    ctx_.mode = session_->hasSolver() ? AppMode::Running : AppMode::Setup;

    solver_ctl_.setPaused( ctx_.mode == AppMode::Running && setup_.start_paused );
}

void GuiApp::registerCliAnalysis() {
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
        tp.x_phys     = (float)( nodeCoord( spec.col, (int)sys.p.N_c, (double)sys.p.L_x ) );
        tp.y_phys     = (float)( nodeCoord( spec.row, (int)sys.p.N_r, (double)sys.p.L_y ) );
        if ( !spec.tag.empty() ) {
            tp.label = spec.tag;
        } else {
            char lbuf[128];
            std::snprintf( lbuf, sizeof( lbuf ), "%s @ (%d,%d)  t\xe2\x82\x80=%.1fps",
                           ctx_.matrices[mi].label.c_str(), spec.col, spec.row, (double)sys.p.t );
            tp.label = lbuf;
        }
        tp.is_complex = ctx_.matrices[mi].isComplex();
        tp.fft_mask   = PHOENIX::Analysis::componentMask( spec.comp );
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

void GuiApp::onSessionStopped() {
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

void GuiApp::startLaunch( const std::string& runstring ) {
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

void GuiApp::pollLaunchJob() {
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

void GuiApp::finishLaunch( std::unique_ptr<SimulationSession> next, std::vector<std::string> warnings ) {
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
                if ( const auto scale = projectUiScaleRequest( layout_state.ui_scale, ctx_.ui_scale.cli_explicit ) )
                    ctx_.ui_scale.pending = *scale;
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

std::vector<int> GuiApp::freezePanelsAsResults() {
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
            const DisplayView v = desc.displayView();
            if ( v.cdata ) {
                if ( v.size >= need ) {
                    p.result_complex.assign( v.cdata, v.cdata + need );
                    p.result_is_complex = true;
                }
            } else if ( v.rdata ) {
                if ( v.size >= need ) {
                    p.result_real.assign( v.rdata, v.rdata + need );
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

        p.title = label + " [result]###view_" + std::to_string( p.panel_id );
        frozen_ids.push_back( p.panel_id );
    }
    return frozen_ids;
}

}

#endif
