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
#include "gui/widgets/gui_widgets.hpp" // stripImGuiId (result-panel retitling)
#include "gui/widgets/plot_controls.hpp" // exportDir / exportFileName (screenshot export)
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
 * @brief Wall-clock stage timer for the launch path.
 *
 * Launch used to be one opaque synchronous block; these lines make a slow
 * launch attributable at a glance ("Launch: initializeSolver 1420.3 ms") instead
 * of guessing. They run once per launch, so the log cost is irrelevant.
 */
struct StageTimer {
    const char*                            name;
    std::chrono::steady_clock::time_point  t0 = std::chrono::steady_clock::now();
    explicit StageTimer( const char* n ) : name( n ) {}
    ~StageTimer() {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0 ).count();
        if ( ms >= 5.0 )
            PHOENIX::print::info( std::string( "Launch: " ) + name + " " +
                                  PHOENIX::CLIO::to_str( ms ) + " ms" );
    }
};

// Normalise a matrix name (lowercase, strip _/space/-) so a CLI analysis spec
// can name a matrix by its declared name or its display label.
std::string normalizeMatrixName( const std::string& raw ) {
    std::string n;
    for ( char c : raw ) {
        const char l = (char)std::tolower( (unsigned char)c );
        if ( l == '_' || l == ' ' || l == '-' ) continue;
        n += l;
    }
    return n;
}

// Index of the MatrixRegistry row matching `name`, or -1 when no row does.
// Resolution is document-driven: the declared matrix name first, then the
// display label, then the declared group tag (first member).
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

} // namespace

// GuiApp - application shell: owns all services, models and
// windows, runs the per-frame event/update/render sequence.

class GuiApp {
   public:
    // Init-list order follows declaration order (session_, then solver_ctl_,
    // then timeline_recorder_, then ctx_ last). ctx_ must stay last: it
    // aggregates references/pointers to every member above it.
    //
    // solver_ctl_ and timeline_recorder_ bind to session state that exists as
    // soon as the session does: system() and system().timeline are always
    // valid, and session.solver() is read for its CURRENT value — null at boot
    // unless -start was given. attachSystem/attachSolver/attach rebind all three
    // when a Launch replaces the session.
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

    // The session currently being displayed. GuiMode::run needs it for the
    // end-of-application teardown, which must act on whatever is current rather
    // than on the boot session it happens to own.
    SimulationSession& session() { return *session_; }

    ~GuiApp() {
        // A launch still building on the worker must be joined before anything
        // it touches is torn down; an un-consumed future destroys the finished
        // session itself (its destructor halts + releases the solver).
        if ( launch_job_ ) {
            if ( launch_job_->thread.joinable() ) launch_job_->thread.join();
            launch_job_.reset();
        }
        // Popouts first: destroying the main surface must not leave other
        // ImGui-SFML contexts registered behind it. The offscreen capture
        // surface goes with them (it restores the main context on teardown).
        popouts_.shutdown();
        exporter_.shutdown();
        surface_.destroy();
    }

    // One-time application setup: everything that belongs to the PROCESS rather
    // than to a run. None of it may be redone per session — recreating the
    // surface would destroy the live ImGui/ImPlot contexts and every popout with
    // them, and rebuilding the colormaps would invalidate the ImPlot colormap
    // ids the panels already hold.
    void init() {
        colormaps_.build();
        surface_.create( 1920, 1080, "PHOENIX", colormaps_, /*docking=*/true, "imgui.ini" );
        // Create the offscreen capture surface now so the small hidden host window
        // is never created (and briefly shown) at the moment of a capture. Its
        // create() leaves the offscreen ImGui context current, so land back on the
        // main surface for the rest of init().
        exporter_.ensureCreated();
        surface_.makeCurrent();

        // A boot `--project export ...` pre-checks the Setup's "Export at end"
        // (the CLI flag is headless by intent, but seeding the checkbox keeps the
        // same persistence visible when the same command boots the GUI).
        //
        // It must ALSO register the end-of-run write on the boot session itself:
        // with `-start` GuiMode::run builds and runs that session directly, never
        // going through the Setup Launch path below, so without this the boot run
        // finishes without writing its .phoenix. (Headless registers the same way
        // in Harness::runSimulation.)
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
        // A boot `--project import ...` opens the Setup on its Project tab so the
        // user is one Import away from continuing a saved run.
        if ( project_directive_.verb == ProjectDirective::Verb::Import )
            ctx_.goto_setup_project_tab = true;

        // The boot session may already have a solver (`-start`), but its worker
        // thread is started by GuiMode::run AFTER this GUI exists: the per-frame
        // refresh in doFrame() is what keeps SolverControl's "worker live" flag
        // in step, so nothing is set here.

        // The boot session exists but usually has NO solver: GuiMode::run only
        // initializes one when -start was given. onSessionLaunched() handles both
        // (its registry builds have parameter-only fallbacks), and the mode
        // follows from whether a solver came out of it.
        onSessionLaunched();
    }

    // Per-session setup: everything bound to ONE run. Split out of init() so the
    // same work can be redone for a later run without touching the process-level
    // state above.
    void onSessionLaunched() {
        auto& sys = session_->system();

        // A new run invalidates the previous run's summary; keeping the window
        // open is fine, it simply returns to its "run in progress" placeholder.
        windows_.run_summary.reset();

        // Keep the picker's catalogue in step with the system this session
        // actually runs: a `--system <path>` (or a `.phoenix` embedded
        // definition) must be selectable and re-embeddable from the picker.
        catalog_.noteActive( sys.system_name, PHOENIX::System::activeSystemText() );

        // The two registries are the only device-backed part of this. Both take
        // the build( Solver& ) path whenever a solver exists; the parameter-only
        // fallbacks keep the GUI renderable for a session that has none.
        if ( Solver* solver = session_->solver() )
            matrices_.build( *solver );
        else
            matrices_.detach(); // keeps existing labels, drops every device pointer

        env_histories_.build( sys );
        matrix_stats_.rebuild( ctx_ );

        // Auto-load a saved default layout if present — replaces the default
        // single-panel split. From the WORKSPACE root, not the run directory:
        // a layout describes the workspace, and each launch's run_NNN/ is new
        // and would never contain one.
        //
        // ONCE per process, not once per session: loadLayout() rebuilds the
        // panel set from the file, which on a relaunch would throw away the
        // previous run's retained result panels — the exact thing a Stop went to
        // some trouble to keep.
        if ( !layout_autoloaded_ ) {
            layout_autoloaded_        = true;
            const std::string def     = sys.filehandler.workspacePath + "default.layout";
            if ( std::filesystem::exists( def ) )
                applyLayout( def );
        }

        // A live view only makes sense with a solver. In Setup mode there is
        // nothing to display, and a placeholder panel created against the
        // pre-launch grid would carry the wrong image dimensions into the run.
        // "No panels at all" is the wrong test after a relaunch, because the
        // previous run's frozen RESULT panels are still there.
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

        // Register the headless analysis specs parsed from the command line into
        // the GUI's own live models, so the Time Evolution / Kymograph / Overview
        // windows display them. Done once per process (a relaunch re-runs
        // onSessionLaunched, and the registered points must not be duplicated).
        registerCliAnalysis();

        windows_.parameters.initDefaults( sys );

        // The structural staging is seeded from whatever configuration is now
        // loaded, so the Setup window and the Developer tab open on the values
        // this session actually uses.
        setup_.seedFrom( sys );

        // The mode IS "does a solver exist": there is no third state, and
        // deriving it here means a failed launch cannot leave the GUI in Running
        // mode with nothing to control.
        ctx_.mode = session_->hasSolver() ? AppMode::Running : AppMode::Setup;

        // "Start paused" is an explicit Setup checkbox; honouring it here means
        // the pause is in place before the worker thread is started.
        solver_ctl_.setPaused( ctx_.mode == AppMode::Running && setup_.start_paused );
    }

    // Seed the GUI's tracked-point / tracked-cut / matrix-stats models from the
    // CLI analysis specs (--trackPoint / --trackCut / --matrixStats), so a
    // headless-style runstring launched into the GUI shows the same analysis
    // windows. The spec's `matrix` name is resolved against the active Matrix
    // Registry labels with a document-driven resolver (see findMatrixRow above).
    void registerCliAnalysis() {
        if ( cli_analysis_registered_ ) return;
        if ( !session_->hasSolver() ) return; // labels need a built registry for isComplex()
        auto& sys = session_->system();

        bool point_added = false, cut_added = false, topology_added = false;

        for ( std::size_t si = 0; si < sys.analysis_point_tracks.size(); ++si ) {
            const auto& spec = sys.analysis_point_tracks[si];
            const int mi = findMatrixRow( ctx_, spec.matrix );
            if ( mi < 0 ) continue;

            TrackedPoint tp;
            tp.matrix_idx = mi;
            // The session store built one point entity per CLI spec, in order.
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

        // Topology tracks: the session registered one engine entity per CLI
        // spec, in order, so engine_idx == si regardless of whether the matrix
        // row resolves. The GUI model only adds label/registry bookkeeping.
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

        // matrixStats needs no seeding: the Overview readout already records every
        // registry row; the CLI spec merely names which ones the user cares about.
        if ( !sys.analysis_matrix_stats.empty() )
            ctx_.windows.overview.open = true;

        if ( point_added )    ctx_.windows.tracked_points.open = true;
        if ( cut_added )      ctx_.windows.tracked_cuts.open   = true;
        if ( topology_added ) ctx_.windows.topology.open       = true;

        // Observables are system-declared or GUI-defined; mode tracks are read
        // straight off the engine by the Mode window.
        const bool has_observables = !sys.analysis_observables.empty();
        if ( has_observables )              ctx_.windows.observables.open = true;
        if ( !sys.analysis_mode_tracks.empty() ) ctx_.windows.mode.open  = true;

        cli_analysis_registered_ = point_added || cut_added || topology_added
                                   || !sys.analysis_matrix_stats.empty()
                                   || has_observables || !sys.analysis_mode_tracks.empty();
    }

    // End the run and keep everything it produced.
    //
    // Called from a FRAME BOUNDARY only (see doFrame's pending_stop consume) —
    // never while windows are rendering, because every step below pulls the
    // ground out from under objects the windows read.
    //
    // The ordering is the whole point of this function. Steps 1-5 all run while
    // the solver is STILL ALIVE; step 6 is what destroys it. Reordering any of
    // them past step 6 is a use-after-free or a blit from freed device memory.
    void onSessionStopped() {
        auto& sys = session_->system();

        // --- 0. Leave the pause state -------------------------------------
        // The GUI's pause loop spins on solver_ctl_.paused(), and the worker may
        // be parked in the pause handshake. Clearing the flag first means the
        // stop signal below actually reaches the worker, and that the frame loop
        // does not stay in a pause that no longer has anything to pause.
        solver_ctl_.setPaused( false );

        // --- 0b. Halt the worker, but do NOT destroy the solver yet --------
        // finish() (finalize + benchmark export + summary) needs a live solver,
        // and it must not run against a thread that is still iterating. So the
        // stop flag + join happen here, and SimulationSession::stop() — which
        // halts AND destroys — is deferred to step 6. halt() is idempotent, so
        // calling it twice costs nothing.
        session_->halt();

        // --- 0c. End-of-run bookkeeping, solver alive, worker joined ------
        // Shared with the headless path, so a GUI run and a headless run write
        // the same files and print the same summary.
        session_->finish();

        // --- 1. Turn live panels into result panels -----------------------
        // Before the registry is detached, so each panel can still be identified
        // by the matrix it was showing while the descriptor is intact. After
        // this every panel is frozen and unbound, so nothing on their render or
        // update path can reach a descriptor at all.
        const std::vector<int> frozen_panels = freezePanelsAsResults();

        // --- 1b. Snapshot the finished run's statistics -------------------
        // Still before matrices_.detach() and session_->stop(): this reads the
        // final host mirrors for the per-matrix table. The window then owns the
        // copy, so it keeps rendering after the solver is gone.
        windows_.run_summary.capture( ctx_, frozen_panels );
        windows_.run_summary.open = true;

        // --- 2. Copy the process-global timing stores into the window -----
        // TimeIt and KernelCostStore belong to the process, not to the run:
        // SimulationSession::initializeSolver() clears both, so a future
        // relaunch erases whatever was not copied out right here.
        windows_.benchmark.captureStoppedTimings( ctx_ );

        // --- 3. Detach the matrix registry --------------------------------
        // MUST precede the solver's destruction. The descriptors point straight
        // at DeviceMatrix objects owned by Solver::matrix, and PanelManager
        // blits from whatever they point at every frame — a dangling descriptor
        // is a read of freed memory, not a blank panel. detach() keeps the
        // labels and nulls the pointers, marking every row unavailable, which is
        // what every reader already branches on.
        matrices_.detach();

        // --- 4. Rebuild the envelope registry from parameters only --------
        // Same reason: EnvelopeRegistry::build( Solver& ) attached device
        // targets. buildFromSystem() re-creates the identical row set with the
        // labels and source_env pointers (which live in SystemParameters and
        // outlive the solver) but no device targets.
        envelopes_.buildFromSystem( sys );

        // --- 5. Unbind the solver from the pause/dirty protocol -----------
        // After this every SolverControl call is a no-op instead of a call
        // through a pointer that is about to dangle. Clearing the thread flag
        // first means no pause request can wait for a worker that is already gone.
        solver_ctl_.setThreadRunning( false );
        solver_ctl_.detachSolver();

        // --- 6. Destroy the solver ----------------------------------------
        // Halts + joins (already done above, so this is just the destroy) and
        // then releases the solver. Nothing in the GUI points into it any more.
        session_->stop();

        // --- 7. Back to the Setup workspace -------------------------------
        // The session, its parameters and every result the steps above retained
        // stay exactly as they are; only the mode changes, which swaps the
        // Control window for the Setup one and re-opens every parameter for
        // editing (ParamEditContext::Setup).
        ctx_.mode = AppMode::Setup;

        notifications_.push( NotificationLevel::Info, "Run stopped",
                             "Solver released. Panels, plots and tracked series are kept as results; "
                             "the Run Summary window holds the final statistics." );
    }

    /** @brief Outcome of a launch built on the worker thread. */
    struct LaunchResult {
        std::unique_ptr<SimulationSession> session;  ///< built session, or null on failure
        std::string                        error;    ///< failure message (when session is null)
    };

    /**
     * @brief A launch in flight.
     *
     * initializeSolver() does device selection, kernel warm-up and the initial
     * matrix dump — seconds of blocking work that used to run on the render
     * thread and froze the window for its whole duration. Only that part runs on
     * the worker; everything that touches GUI state (registries, layouts,
     * panels, notifications) runs on the render thread in finishLaunch(), at a
     * frame boundary.
     */
    struct LaunchJob {
        std::thread   thread;
        std::promise<LaunchResult> promise;
        std::future<LaunchResult>  future;
        std::vector<std::string>   warnings; ///< validator notes, kept for finishLaunch
    };

    /**
     * @brief Start building a session from @p runstring on the launch thread.
     *
     * Parsing/validation stays on THIS thread on purpose: it is cheap, it gives
     * immediate feedback, and it is what swaps the process-global active system
     * document (System::selectActiveSystem), which every rendering window reads
     * each frame — so it must never run concurrently with a frame. Only the
     * expensive part (device init, JIT warm-up, the initial matrix dump) runs on
     * the worker, and the worker never touches GuiApp state: the result travels
     * back through the promise, whose future readiness is the happens-before
     * edge for every field of LaunchResult.
     */
    void startLaunch( const std::string& runstring ) {
        if ( launch_job_ ) return; // one launch at a time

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
        // Adopt the already-parsed parameters rather than re-parsing: parsing
        // created the workspace directory and printed the startup banner.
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

    /** @brief Consume a finished launch job; finish the launch on this thread. */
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

    // Adopt the session the launch thread built: everything from here on touches
    // GUI state, so it all runs on the render thread at a frame boundary.
    //
    // Called from the SAME frame boundary as onSessionStopped(), and for a
    // stronger version of the same reason: the swap destroys the previous
    // SystemParameters, which every window holds references into (envelope
    // source_env pointers, the matrix registry's labels, the parameter editor's
    // live values). Doing it mid-render is a use-after-free.
    void finishLaunch( std::unique_ptr<SimulationSession> next, std::vector<std::string> warnings ) {
        // Additive "Export at end": register the session's end-of-run .phoenix
        // write with the GUI extras provider so a full archive is produced
        // (headless never registers one).
        if ( setup_.export_project ) {
            next->setProjectExport( setup_.export_path, setup_.export_profile );
            next->setProjectExportExtras( [this]( PHOENIX::PhoenixSaveData& data ) {
                attachProjectExtras( data );
            } );
        }

        // A staged project import is consumed by this launch: restore the saved
        // matrices/state on the new solver before it starts. Failure must not
        // move the session — `next` is destroyed below and the current one stays.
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

        // If a run is somehow still live (the Launch button only exists in Setup
        // mode, so this is defensive), end it properly rather than letting the
        // assignment below destroy it from under its own worker thread.
        if ( session_->hasSolver() )
            onSessionStopped();

        // The swap. Assigning owned_session_ destroys the PREVIOUS owned session
        // (the boot session is externally owned and is simply let go of), which
        // invalidates every reference into its SystemParameters — so the rebinds
        // and onSessionLaunched() below must run before anything renders again.
        // They do: this is a frame boundary with no ImGui frame open on any
        // surface.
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

        // Rebuilds the matrix/envelope registries against the new solver, seeds
        // the staging from the new parameters and sets the mode.
        {
            StageTimer stage( "session registries" );
            onSessionLaunched();
        }

        // An import restores the GUI-only members (layout/snapshots/timeline)
        // AFTER the registries are rebuilt, and before the worker starts. The
        // layout must be applied before the next NewFrame (imgui.ini is consumed
        // there); the matrix registry (built just above) is what panel labels
        // resolve against.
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
        // The worker is live from here on: pause requests must park it again.
        solver_ctl_.setThreadRunning( true );

        // An import-and-run-now resumes the run; pause it so the restored
        // matrices/layout can be inspected first, unless the process was launched
        // with -start.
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

    // Attach the GUI-only members of a Full archive: the workspace view state
    // (imgui.ini as layout.ini, panel content + window-open flags as panels.json),
    // the change timeline and the snapshots. Shared by the on-demand Save Project
    // dialog and the session's end-export extras provider.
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

    // Runs at the post-Render frame boundary, so captureLayout() sees the
    // finished frame's window geometry. The device->host matrix gather needs the
    // solver parked (ScopedSolverPause). Returns nothing; success/failure is
    // reported through the notification centre.
    void performProjectSave( const ProjectSaveRequest& req ) {
        PHOENIX::PhoenixSaveData data;
        std::string              err;

        {
            ScopedSolverPause pause( solver_ctl_ ); // matrices + clock stable during the gather
            if ( !PHOENIX::buildProjectSaveData( *session_, req.profile, data, err ) ) {
                notifications_.push( NotificationLevel::Error, "Project save failed", err );
                return;
            }
        }
        // A staged runstring (rare) overrides the live system's.
        if ( !req.staged_content.empty() ) data.runstring = req.staged_content;

        if ( req.profile == PhoenixProfile::Full )
            attachProjectExtras( data );

        if ( PHOENIX::PhoenixProject::save( req.path, data, err ) )
            notifications_.push( NotificationLevel::Info, "Project saved", req.path );
        else
            notifications_.push( NotificationLevel::Error, "Project save failed", err );
    }

    // Renders each registered window AND each of its tabs offscreen
    // (frame-to-texture), writing a PNG per window and per tab to the run's
    // screenshots folder. Runs at the frame boundary (no ImGui frame open on any
    // surface) so the offscreen contexts may be switched in and out.
    //
    // The candidate list is the dispatch table itself: buildWindowTable() is the
    // single registration point, so a newly registered window or tab needs no
    // change here.
    void runPendingScreenshot() {
        if ( !ctx_.pending_screenshot ) return;
        ctx_.pending_screenshot.reset();

        auto&             sys = ctx_.system();
        const std::string dir = exportDir( sys, ExportKind::Screenshot );

        // Transiently enable the conditional FFT popouts (Time Evolution FFT +
        // each cut's k/f-FFT) so they enter the dispatch table; restore the
        // previous toggle state afterwards. A popout with no data renders no
        // frame and is simply skipped.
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
            // One-shot capture batch: park the solver so live panels render a
            // consistent frame (same convention as snapshot compare under pause).
            ScopedSolverPause pause( solver_ctl_ );

            // include_other_mode lists Setup while running, so both
            // mode-exclusive windows (and their tabs) are captured.
            const WindowTable table = buildWindowTable( ctx_, /*include_other_mode=*/true );
            for ( const auto& e : table ) {
                // Control renders in Running mode, Setup in Setup mode — they are
                // mutually exclusive, so the mode is set per window.
                ctx_.mode = ( e.id == "Setup##setup" ) ? AppMode::Setup : AppMode::Running;

                // Capture EVERY available window/tab, not just the ones already
                // open: transiently open a closed window, render it, then restore
                // its previous state. Windows with no toggle (Control/Setup)
                // render anyway.
                const bool was_open = e.open ? *e.open : true;
                if ( e.open ) *e.open = true;

                // tab_index >= 0 forces that tab for this capture; -1 = as-is.
                const auto capture = [&]( int tab_index, const std::string& component, const char* kind ) {
                    ++total;
                    ctx_.screenshot_force_tab = tab_index;
                    sf::Image img = exporter_.captureWindow( ctx_, e.id, e.render );
                    if ( img.getSize().x == 0 || img.getSize().y == 0 ) {
                        ++skipped; // window produced no frame even when open
                        return;
                    }
                    const std::string path = uniqueExportPath(
                        dir, exportFileName( "screenshot", component, (double)sys.p.t, kind, "png" ) );
                    if ( img.saveToFile( path ) ) ++ok;
                    else                          ++failed;
                };

                // Whole window: screenshot_<Win>_..._window.png. Force the first
                // tab when the window has tabs so the capture is deterministic
                // (the offscreen context otherwise remembers the last tab forced).
                capture( e.tabs.empty() ? -1 : 0, stripImGuiId( e.id ), "window" );
                // One PNG per tab: screenshot_<Win>_<Tab>_..._tab.png.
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

    // Stages a .phoenix into the pre-launch configuration: the project's config
    // is the base, overlaid by the boot CLI tokens (CLI > project), and the
    // Setup's own staged structural edits win at launch. `run_now` also composes
    // the launch runstring (import base + Setup overrides) and raises the
    // pending launch, so finishLaunch() restores the saved matrices/state.
    // Otherwise only the staged state + diff panel are populated.
    void stageProjectImport( const SetupImportRequest& req, bool run_now ) {
        PHOENIX::PhoenixLoadData project;
        std::string               err;
        if ( !PHOENIX::PhoenixProject::load( req.directive.file, project, err ) ) {
            notifications_.push( NotificationLevel::Error, "Project import failed", err );
            return;
        }

        // Register the project's embedded system definition under the `--system`
        // token so prepareLaunch() below resolves the exact system even when its
        // external file is absent on this machine. A project without an embed
        // falls back to name/file.
        if ( !project.system_definition.empty() && !project.system_name.empty() ) {
            std::string reg_err;
            if ( !PHOENIX::System::registerSystemText( project.system_name, project.system_definition, reg_err ) ) {
                notifications_.push( NotificationLevel::Error, "Project import rejected", reg_err );
                return;
            }
            // List the project's system in the picker too, so it can be selected
            // and re-embedded without the external file present.
            catalog_.noteActive( project.system_name, project.system_definition );
        }

        // Precedence-composed config: imported project base + boot CLI override.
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

        // Diff: what the project would change relative to the current setup config.
        const std::string current = composeLaunchRunstring( ctx_.system(), setup_.staged );
        const auto        diff    = PHOENIX::buildProjectDiff( project.config_runstring, current );

        setup_.imported         = std::move( project );
        setup_.import_directive = d;
        setup_.import_runstring = base;
        setup_.import_diff      = diff;
        setup_.import_staged    = true;
        // Show the composed grid/L/subgrid/boundary in the Setup fields.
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

    // Convert every panel into an immutable result panel: frozen, unbound from
    // the registry, rendering only from state it owns.
    //
    // Returns the ids of the panels frozen by THIS stop. The Run Summary uses
    // them to decide what its Dismiss button owns; result panels kept from an
    // earlier run are deliberately not included.
    std::vector<int> freezePanelsAsResults() {
        auto& sys = session_->system();
        std::vector<int> frozen_ids;
        for ( auto& p : panels_.panels ) {
            if ( p.is_result ) continue; // already a result of an earlier run

            // Mark it before clearing `selected`, so the title below can still
            // be read off the descriptor.
            const std::string label = ctx_.matrices.validIndex( p.selected )
                                          ? ctx_.matrices[p.selected].label
                                          : stripImGuiId( p.title );

            // Retain the SOURCE DATA, not just the rendered image. A result
            // panel must keep switching |z|^2 / |z| / Re / Im / Phase and
            // colormaps after the solver is gone, and every one of those is a
            // transform of the raw values — an image has them baked in. This
            // runs BEFORE matrices_.detach(), which is the only window in which
            // the descriptor's host mirror is still readable.
            if ( ctx_.matrices.validIndex( p.selected ) ) {
                const auto&  desc = ctx_.matrices[p.selected];
                const size_t need = (size_t)sys.p.N_c * (size_t)sys.p.N_r;
                // Same lock discipline as PanelManager::blit: the solver writes
                // host_data under display_mutex.
                auto lock = solver_ctl_.displayLock();
                if ( desc.complex_mat ) {
                    const auto& hd = desc.complex_mat->getDisplayData();
                    if ( hd.size() >= need ) {
                        p.result_complex.assign( hd.begin(), hd.begin() + need );
                        p.result_is_complex = true;
                    }
                } else if ( desc.real_mat ) {
                    // Real-valued matrices (pump, potential) have no complex
                    // mirror at all — retain the real values and leave
                    // result_complex empty; the render path branches on
                    // result_is_complex, never on a null complex buffer.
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
            p.frozen    = true; // honoured by PanelManager::update (early return)

            // Unbind from the registry. Every consumer guards on validIndex(),
            // so this alone makes it impossible for the panel to dereference a
            // detached row — belt and braces with detach()'s null pointers.
            p.selected = -1;

            // The 2D image and the line cut both resample the retained buffer
            // above, so both survive a stop. The 3D surface still walks the
            // registry every frame and keeps nothing of its own, so a panel
            // sitting in 3D falls back to the image.
            if ( p.view_mode == MatrixPanel::ViewMode::Surface3D )
                p.view_mode = MatrixPanel::ViewMode::Image2D;
            // Nothing was captured (no valid registry row): the panel has no
            // data to re-transform, so pin it to its rendered image.
            if ( p.result_N_c == 0 || p.result_N_r == 0 )
                p.view_mode = MatrixPanel::ViewMode::Image2D;

            // These read LIVE SystemParameters state, which a later run replaces.
            // The panel keeps its own copy of the box size instead.
            p.result_L_x = (float)sys.p.L_x;
            p.result_L_y = (float)sys.p.L_y;
            // Same reason as the box size: the PNG filename stamps the run's
            // time, and the live one belongs to the NEXT run after a relaunch.
            p.result_t   = (double)sys.p.t;
            p.history_region_pick = false;
            p.show_history_region = false;

            // Only the VISIBLE label changes; the "##view_N" suffix is rebuilt
            // byte-identically from the same panel_id. This is the exact same
            // retitling the matrix selector already does when the user picks a
            // different matrix (matrix_panel_window.cpp), and it is why panels
            // carry saved_dock_id: the window re-appears under the new title and
            // SetNextWindowDockID puts it back in the node it came from. No
            // window ID that imgui.ini pins for a NON-panel window is touched.
            p.title = label + " [result]##view_" + std::to_string( p.panel_id );
            frozen_ids.push_back( p.panel_id );
        }
        return frozen_ids;
    }

    // The GUI now drives itself off its CURRENT session instead of being handed
    // one run's readouts and thread state by the caller. That is not a
    // convenience: doFrame() can replace the session at its frame boundary, so a
    // SolverThreadState& captured before the call may refer to a destroyed
    // object afterwards. Every use below re-reads it through session_.
    bool update() {
        solver_ctl_.attachThreadState( &session_->threadState() );

        if ( !doFrame() ) {
            // Window closed: release the solver thread so the run mode's loop
            // can exit and tear the run down.
            auto& st = session_->threadState();
            st.paused.store( false );
            st.pause_cv.notify_all();
            return false;
        }

        // Keep the UI responsive while paused (the worker is blocked on pause_cv).
        while ( solver_ctl_.paused() && surface_.rw.window.isOpen() ) {
            if ( !doFrame() ) break;
            sf::sleep( sf::milliseconds( 16 ) );
        }

        // Unblock the worker on resume (the pause loop's doFrame() is where the
        // pause gets toggled off).
        if ( surface_.rw.window.isOpen() ) {
            auto& st = session_->threadState();
            st.paused.store( false );
            st.pause_cv.notify_all();
        }

        // Without a solver nothing paces this loop — there is no worker thread
        // producing frames to keep up with — so it would spin a core flat out on
        // the Setup workspace.
        if ( !session_->hasSolver() )
            sf::sleep( sf::milliseconds( 8 ) );

        return surface_.rw.window.isOpen();
    }

    bool paused() const { return solver_ctl_.paused(); }

   private:
    // The run being displayed. Never null; its solver is optional, and so is its
    // OWNERSHIP: the boot session belongs to GuiMode::run (which must outlive the
    // GUI to destroy it last), while every session a Launch creates belongs here.
    // session_ points at whichever is current, owned_session_ holds the ones this
    // object made. Assigning owned_session_ is what retires the previous
    // GUI-created session - see finishLaunch() for the ordering that makes that
    // safe.
    SimulationSession*                 session_ = nullptr;
    std::unique_ptr<SimulationSession> owned_session_;

    // The parsed `--project` directive + original CLI tokens (for CLI>project
    // precedence on a later Setup import) the GUI was started with.
    ProjectDirective              project_directive_;
    std::vector<std::string>      boot_tokens_;

    // Core services
    ImGuiSurface          surface_; // main OS window + its ImGui/ImPlot contexts
    SolverControl         solver_ctl_;
    ColormapStore         colormaps_;
    MatrixRegistry        matrices_;
    EnvelopeRegistry      envelopes_;
    DockLayout            dock_;
    PopoutManager         popouts_{ surface_, colormaps_ };

    // Offscreen frame-to-texture capture surface (Developer -> Screenshot).
    // Owned here because it needs the main surface + colormaps and must be used
    // at the GUI's frame boundary; declared after surface_/colormaps_ so it is
    // destroyed before them (it restores the main context on shutdown).
    PanelExporter         exporter_{ surface_, colormaps_ };

    // Shared models
    PanelManager          panels_;
    EnvelopeEditorManager env_editors_;
    TrackedPointSeries    tracked_points_;
    TrackedCutSeries      tracked_cuts_;
    TrackedTopologySeries tracked_topologies_;
    EnvelopeHistorySet    env_histories_;
    MatrixStatsSeries     matrix_stats_;
    SnapshotManager       snapshots_;
    TimelineRecorder      timeline_recorder_;
    NotificationCenter    notifications_;

    // Staged structural edits + launch options for the NEXT run. Owned here
    // rather than by either window, because both the Setup window and the
    // Developer window's structural tab edit it.
    SetupModel            setup_;

    // The selectable system definitions (built-ins + loaded external files),
    // rendered by the Setup window's picker. Process-lifetime: it survives the
    // session relaunch a system switch performs.
    System::SystemCatalog catalog_;

    // Singleton windows
    WindowRegistry windows_;

    // Aggregated references handed to every render()/sample() call.
    // Must be initialized after all referenced members above.
    GuiContext ctx_;

    // The default-layout auto-load is a process-level one-shot; see
    // onSessionLaunched().
    bool layout_autoloaded_ = false;

    // CLI analysis specs registered into the GUI models once (see
    // registerCliAnalysis). Prevents duplicates across a relaunch.
    bool cli_analysis_registered_ = false;

    // A launch being built on the worker thread (see startLaunch/pollLaunchJob).
    // At most one at a time; the Setup window disables Launch while it runs.
    std::unique_ptr<LaunchJob>            launch_job_;
    std::chrono::steady_clock::time_point launch_t0_{}; ///< when the request was raised

    // Load a layout file, logging any warnings once (shared by init()'s
    // auto-load and doFrame's pending-load).
    void applyLayout( const std::string& path ) {
        // A layout describes the main window's docking state, so bring every
        // popped-out window home first — otherwise the loaded geometry would
        // apply to windows that are not being submitted here.
        popouts_.shutdown();
        const std::string msg = loadLayout( path, ctx_ );
        if ( !msg.empty() )
            PHOENIX::print::warn( msg );
    }

    bool doFrame() {
        while ( const auto event = surface_.rw.window.pollEvent() ) {
            ImGui::SFML::ProcessEvent( surface_.rw.window, *event );
            if ( event->getIf<sf::Event::Closed>() )
                surface_.rw.window.close();
            if ( const auto* kp = event->getIf<sf::Event::KeyPressed>() ) {
                // WantCaptureKeyboard is true whenever keyboard nav is enabled
                // (NavActive), which would swallow every shortcut; the real
                // "user is typing" signal is WantTextInput.
                if ( !ImGui::GetIO().WantTextInput )
                    handleShortcut( kp->code, ctx_ );
            }
        }
        if ( !surface_.rw.window.isOpen() ) return false;

        // Apply a pending layout load before NewFrame (imgui.ini is consumed
        // there; window geometry/docking must be in place first).
        if ( ctx_.pending_load_layout ) {
            applyLayout( *ctx_.pending_load_layout );
            ctx_.pending_load_layout.reset();
        }

        ImGui::SFML::Update( surface_.rw.window, surface_.rw.tick() );

        // Run the shortcuts queued by any surface's event loop (they need an
        // active ImGui frame and/or a solver pause, so only the main frame can
        // execute them).
        auto& kb = ctx_.shortcuts;
        // Snapshots read device matrices, so the shortcut is inert without a
        // solver — which is the normal state in Setup mode.
        if ( kb.snapshot && session_->hasSolver() ) {
            // Snapshot take does a device->host read while the solver runs — park
            // it so the read is consistent and doesn't race the CUDA graph.
            ScopedSolverPause pause( solver_ctl_ );
            snapshots_.take( *session_->solver() );
        }
        if ( kb.tile )       dock_.tileViews( panels_.openTitles() );
        if ( kb.new_panel )  panels_.add( ctx_, 0 );
        if ( kb.env_editor ) env_editors_.add( ctx_ );
        kb = {};

        // Read off the CURRENT session rather than being passed in: a Launch
        // replaces the session at the frame boundary below, and the readouts must
        // follow it without the caller having to know.
        {
            auto& st   = session_->threadState();
            ctx_.frame = { st.display_t.load(), st.display_elapsed.load(), st.display_iteration.load(),
                           st.display_mirror_serial.load( std::memory_order_acquire ) };
        }

        // Keep SolverControl's "worker live" flag in step. startThread() flips the
        // session to Running; join() folds a finished thread to Finished. Without
        // this an edit could either wait 2 s for a thread that is not there yet
        // (build phase) or mutate memory while the worker is still iterating.
        solver_ctl_.setThreadRunning( session_->hasSolver()
                                      && session_->state() == SimulationSession::State::Running
                                      && !session_->threadFinished() );

        // Update texture data and tracked series (skip when paused).
        // Also skipped without a solver: there is no new data after a stop, and
        // sampling anyway would keep appending frames at a frozen t — which for
        // the envelope histories (no per-t de-duplication) would push the run's
        // real history out of its fixed-size buffers within seconds.
        if ( !solver_ctl_.paused() && session_->hasSolver() ) {
            panels_.updateAll( ctx_ );
            env_histories_.sample( session_->system(), solver_ctl_ );
            tracked_points_.sample( ctx_ );
            tracked_cuts_.sample( ctx_ );
            tracked_topologies_.sample( ctx_ );
            matrix_stats_.sample( ctx_ );
        } else {
            // Paused (or stopped): still honour one-shot panel redraws so a
            // source/colorize change made at a standstill shows immediately.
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

        // Every poppable subwindow renders exactly once per frame: here if it
        // lives in the main window, or in pumpAll() below if it is popped out.
        const WindowTable table = buildWindowTable( ctx_ );
        windows_.menu_bar.render( ctx_, table );
        for ( const auto& e : table )
            if ( !popouts_.isPoppedOut( e.id ) )
                e.render( ctx_ );

        // Not in the table: the menu bar is not a window, and the project
        // dialogs are modal popups with nothing to pop out.
        windows_.projects.render( ctx_ );

        renderNotifications( notifications_ );

        // A solver-thread timeline change may have flipped a guard (e.g. a
        // stochastic_amplitude event). The reconcile reallocates device storage,
        // so it must run parked on the GUI thread where the panel registries can
        // be rebuilt in lockstep — never on the solver thread while rendering.
        if ( session_->hasSolver() && session_->solver()->structural_reconcile_requested.load() ) {
            ScopedSolverPause pause( solver_ctl_ );
            Solver& solver = *session_->solver();
            solver.structural_reconcile_requested.store( false );
            if ( solver.refreshGuardsAndReconcile() ) {
                matrices_.build( solver );
                envelopes_.build( solver );
            }
        }

        // Fire a settled baked-parameter edit as a single re-bake request
        // (≤1 recompile + graph re-capture after a drag).
        solver_ctl_.pollDebouncedDirty();

        ImGui::SFML::Render( surface_.rw.window );

        // Capture a pending layout save after Render so the imgui.ini snapshot
        // reflects the finished frame's window geometry.
        if ( ctx_.pending_save_layout ) {
            (void)saveLayout( *ctx_.pending_save_layout, ctx_ );
            ctx_.pending_save_layout.reset();
        }
        // Same boundary for a project save: captureLayout() (above) sees the
        // finished frame, and the device->host gather parks under the pause.
        if ( ctx_.pending_save_project ) {
            const ProjectSaveRequest req = *ctx_.pending_save_project;
            ctx_.pending_save_project.reset();
            performProjectSave( req );
        }

        surface_.rw.window.display();

        // Popouts are pumped here, inside doFrame, for two reasons: their
        // frames must not interleave with the main surface's, and the paused
        // loop above calls doFrame — so they keep repainting while paused
        // instead of appearing hung to the OS.
        popouts_.pumpAll( ctx_, table );
        popouts_.processRequests(); // window/context creation, outside any frame

        // Developer -> Screenshot capture: same boundary as the popout pump
        // (no frame open on any surface), so the offscreen capture contexts can
        // be switched in and out. Runs before the stop/launch teardown so a
        // screenshot of a live run is captured with the solver still present.
        runPendingScreenshot();

        // Consume the pending stop request. Here, and nowhere else: this is past
        // popout pump, so no window is mid-render and no ImGui frame is open on
        // any surface. onSessionStopped() freezes panels, detaches the registry
        // and destroys the solver — all of which windows read from — so doing it
        // inline from the Stop button would tear the ground out from under the
        // frame that is drawing it. Same boundary discipline the pending layout
        // save/load use.
        //
        // Natural end-of-run funnels through the very same request, so a run
        // that reaches t_max leaves the GUI in exactly the state an explicit
        // Stop does: results retained, window open.
        if ( session_->hasSolver() && session_->threadFinished() )
            ctx_.pending_stop = true;
        if ( ctx_.pending_stop ) {
            ctx_.pending_stop = false;
            if ( session_->hasSolver() ) // ignore a stale request; nothing to stop
                onSessionStopped();
        }

        // Poll the launch worker. Its result is adopted HERE, at the same boundary
        // as the stop: the swap replaces the session (and every SystemParameters
        // reference a window holds), which is only safe with no ImGui frame open
        // on any surface. The build itself ran off-thread, so the window stayed
        // responsive while it happened.
        pollLaunchJob();

        // Consume the pending launch request. Same boundary, and after the stop:
        // as a stop should act on the already-stopped state. startLaunch() only
        // kicks off the worker; finishLaunch() performs the swap in a later
        // pollLaunchJob() once the session is built.
        if ( ctx_.pending_launch ) {
            const std::string runstring = *ctx_.pending_launch;
            ctx_.pending_launch.reset();
            startLaunch( runstring );
        }

        // Consume a pending Setup project import. Same frame boundary as the
        // launch, and after the stop: a run-now import
        // raises a pending_launch below, and staging populates the Setup. Nothing
        // here renders, so replacing the session is safe.
        if ( ctx_.pending_setup_import ) {
            const SetupImportRequest req = *ctx_.pending_setup_import;
            ctx_.pending_setup_import.reset();
            stageProjectImport( req, req.run_now );
        }
        return true;
    }
};

} // namespace PHOENIX::Gui

namespace PHOENIX {

// PhoenixGUI facade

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
    // Without a GuiApp (--disableRender) there is nothing that could have
    // replaced the session, so the boot one is still the active one.
    return impl_ ? impl_->session() : session_;
}

bool PhoenixGUI::is_paused() const {
    return impl_ ? impl_->paused() : false;
}

} // namespace PHOENIX

#else // !SFML_RENDER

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

} // namespace PHOENIX

#endif // SFML_RENDER
