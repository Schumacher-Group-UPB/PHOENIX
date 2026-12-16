#pragma once

/**
 * @file gui_app.hpp
 * @brief Private declaration of the GUI application shell shared by the `gui_app*.cpp` units.
 *
 * Only translation units built with SFML_RENDER may include this header. The public entry point
 * is `gui/phoenix_gui.hpp`.
 */

#include <chrono>
#include <future>
#include <memory>
#include <optional>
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
#include "session/simulation_session.hpp"
#include "system/change_timeline.hpp"
#include "system/definition/system_catalog.hpp"
#include "system/phoenix_cli.hpp"
#include "system/phoenix_project.hpp"
#include "system/phoenix_resume.hpp"

namespace PHOENIX::Gui {

/**
 * @brief The GUI application: owns the surfaces, registries and windows, and runs the frame loop.
 * The members are implemented across `gui_app.cpp` (construction, frame loop, layout),
 * `gui_app_session.cpp` (launch and stop lifecycle), `gui_app_project.cpp` (project save and
 * import) and `gui_app_screenshot.cpp` (batch window capture).
 */
class GuiApp {
   public:
    /**
     * @brief Binds the services to @p session and seeds the aggregated context.
     * Members initialise in declaration order with ctx_ last, since it aggregates references to
     * every member above it. solver_ctl_ and timeline_recorder_ bind to session state that exists
     * as soon as the session does; attachSystem/attachSolver/attach rebind all three when a Launch
     * replaces the session.
     * @param[in,out] session [SimulationSession&] Boot session; its ownership stays with the caller.
     * @param[in] project [const ProjectDirective&] Parsed `--project` directive.
     * @param[in] boot_tokens [const std::vector<std::string>&] Original CLI tokens, kept for CLI > project precedence on import.
     */
    explicit GuiApp( SimulationSession& session, const ProjectDirective& project,
                     const std::vector<std::string>& boot_tokens );

    /**
     * @brief Joins any launch worker, then tears the surfaces down in order.
     * A launch still building must be joined before anything it touches is destroyed; an
     * un-consumed future would destroy the finished session itself. Popouts and the capture
     * surface go before the main surface, which must not leave other ImGui-SFML contexts
     * registered behind it.
     */
    ~GuiApp();

    /**
     * @brief The session currently displayed.
     * End-of-application teardown must act on whatever session is current, not on the boot
     * session this object happens to own.
     * @return [SimulationSession&] The displayed session.
     */
    SimulationSession& session() { return *session_; }

    /**
     * @brief One-time application setup: everything that belongs to the process, not to a run.
     * None of it may be redone per session: recreating the surface would destroy the live
     * ImGui/ImPlot contexts and every popout with them, and rebuilding the colormaps would
     * invalidate the colormap ids the panels already hold. The capture surface is created here so
     * its hidden host window never appears at the moment of a capture; init() then lands back on
     * the main surface.
     * @note A boot `--project export` seeds the Setup checkbox and also registers the end-of-run
     * write on the boot session, which never passes through the Setup Launch path.
     */
    void init();

    /**
     * @brief Runs one frame, keeping the UI alive while the worker is paused.
     * The session is re-read on every use: doFrame() can replace it at its frame boundary, so a
     * SolverThreadState& captured before the call may refer to a destroyed object. While paused the
     * loop keeps rendering and sleeping, then releases the worker on resume; once kIdleFrames
     * frames pass without input it blocks on window events with a timeout instead of redrawing at
     * 60 Hz. With no solver nothing paces the loop, so a short sleep keeps the Setup workspace from
     * spinning a core.
     * @return [bool] false when the window was closed.
     */
    bool update();

    /**
     * @brief Process exit code the run should report.
     * @return [int] 0 unless a `--screenshot ... exit` capture wrote nothing or failed to write a file.
     */
    int exitCode() const { return exit_code_; }

   private:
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
     * would otherwise freeze the render thread for its whole duration. Everything that touches GUI
     * state (registries, layouts, panels, notifications) runs on the render thread in
     * finishLaunch(), at a frame boundary.
     */
    struct LaunchJob {
        std::thread                thread;   ///< Worker that builds the session.
        std::promise<LaunchResult> promise;  ///< Receives the worker's result.
        std::future<LaunchResult>  future;   ///< Render-thread side of promise.
        std::vector<std::string>   warnings; ///< validator notes, kept for finishLaunch
    };

    SimulationSession*                 session_ = nullptr; ///< The displayed session; its solver and its ownership are both optional. The boot session belongs to GuiMode::run, sessions a Launch creates belong here.
    std::unique_ptr<SimulationSession> owned_session_;     ///< Session adopted from a Launch; empty while the boot session is displayed.

    ProjectDirective              project_directive_; ///< parsed `--project` directive
    std::vector<std::string>      boot_tokens_;       ///< original CLI tokens, for CLI > project precedence

    ImGuiSurface          surface_;     ///< main OS window and its ImGui/ImPlot contexts
    SolverControl         solver_ctl_;  ///< Pause, thread-state and display-lock access to the displayed solver.
    ColormapStore         colormaps_;   ///< Process-lifetime colormap set shared by every surface.
    MatrixRegistry        matrices_;    ///< Displayable device matrices of the current solver.
    EnvelopeRegistry      envelopes_;   ///< Editable envelopes of the current system.
    DockLayout            dock_;        ///< Dockspace host and view tiling.
    PopoutManager         popouts_{ surface_, colormaps_ }; ///< Windows popped out into their own OS windows.

    PanelExporter         exporter_{ surface_, colormaps_ }; ///< Offscreen capture surface; declared after surface_/colormaps_ so it is destroyed before them, since shutdown() restores the main context.

    PanelManager          panels_;             ///< Matrix view panels.
    EnvelopeEditorManager env_editors_;        ///< Open envelope editor windows.
    TrackedPointSeries    tracked_points_;     ///< Tracked-point models and their sampled series.
    TrackedCutSeries      tracked_cuts_;       ///< Tracked-cut models and their sampled series.
    TrackedTopologySeries tracked_topologies_; ///< Tracked-topology models and their sampled series.
    EnvelopeHistorySet    env_histories_;      ///< Per-envelope value histories.
    MatrixStatsSeries     matrix_stats_;       ///< Sampled per-matrix statistics for the Overview window.
    SnapshotManager       snapshots_;          ///< Stored solver snapshots.
    TimelineRecorder      timeline_recorder_;  ///< Records parameter changes into the session timeline.
    NotificationCenter    notifications_;      ///< Queue of toast notifications.

    SetupModel            setup_; ///< Staged structural edits and launch options for the next run; both the Setup window and the Developer window's structural tab edit it.

    System::SystemCatalog catalog_; ///< Selectable system definitions (built-ins plus loaded files), rendered by the Setup picker; process-lifetime, since it survives the relaunch a system switch performs.

    WindowRegistry windows_; ///< State of every registered window.

    GuiContext ctx_; ///< Aggregated references handed to every render()/sample() call; initialised after all the members it references.

    bool layout_autoloaded_ = false; ///< True once the default layout has been auto-loaded for this process.

    bool cli_analysis_registered_ = false; ///< True once the CLI analysis specs have been turned into tracked entities.

    /**
     * @brief Progress of the `--screenshot` directive.
     */
    enum class CliShotPhase {
        Waiting, ///< The trigger condition has not held for long enough yet.
        Staged,  ///< The condition held; the next frame grabs the workspace image before the request is raised.
        Fired,   ///< The request was raised; the directive never fires again.
    };

    ScreenshotDirective cli_shot_;                              ///< The boot `--screenshot` directive, copied at init() because a Launch replaces the session it came from.
    CliShotPhase        cli_shot_phase_ = CliShotPhase::Waiting; ///< Progress of the directive.
    int                 cli_shot_settle_ = 0;                   ///< Consecutive frames the trigger condition has held.
    bool                cli_open_applied_ = false;              ///< Whether the directive's `open` list was applied (once, at the first frame).
    bool                grab_workspace_ = false;                ///< Set for one frame: read the main window between Render and display into workspace_image_.
    sf::Image           workspace_image_;                       ///< The grabbed docked workspace, consumed by the next batch.
    std::optional<sf::Event> pending_event_; ///< Event received by the idle wait in update(); doFrame() handles it first.
    int                 idle_frames_ = 0;                       ///< Consecutive frames without a window event; selects the idle wait while paused.
    std::chrono::steady_clock::time_point ui_scale_polled_{};   ///< When the display was last read for Auto; the epoch until the first frame, so the window's own DPI is read then.
    static constexpr std::chrono::milliseconds kUiScalePollPeriod{ 1000 }; ///< Wall-clock time between two display reads (while Auto is active or Preferences is open), so a move to a monitor with another DPI is followed within about a second of active frames; a paused, idle GUI draws a frame at least every 100 ms.
    static constexpr int kIdleFrames = 180;                     ///< Paused frames without input after which the loop waits for events instead of redrawing at 60 Hz.
    bool                quit_requested_ = false;                ///< A capture asked the application to exit; doFrame() closes the window.
    int                 exit_code_ = 0;                         ///< Result reported by exitCode().

    std::unique_ptr<LaunchJob>            launch_job_; ///< The launch being built on the worker thread; at most one at a time, and the Setup window disables Launch while it runs.
    std::chrono::steady_clock::time_point launch_t0_{}; ///< when the request was raised

    /**
     * @brief Per-session setup: everything bound to one run.
     * Split out of init() so the same work is redone for a later run without touching the
     * process-level state. The default layout is auto-loaded once per process, not once per
     * session, because loadLayout() rebuilds the panel set and would throw away the previous
     * run's retained result panels. A live view is added only when a solver exists and no live
     * panel survived; retained result panels must not count as live ones. Also routes the
     * session's `snapshot` channel events into snapshots_.
     */
    void onSessionLaunched();

    /**
     * @brief Seeds the tracked-point, tracked-cut and topology models from the CLI analysis specs.
     * A spec's matrix name is resolved against the registry by declared name, display label, then
     * group tag. Runs once per process, since a relaunch re-enters onSessionLaunched() and the
     * registered entities must not be duplicated.
     */
    void registerCliAnalysis();

    /**
     * @brief Ends the run and keeps everything it produced.
     * Called from a frame boundary only, never while windows render: every step pulls the ground
     * out from under objects the windows read. Steps 1-5 run while the solver is still alive and
     * step 6 is what destroys it; reordering any of them past step 6 is a use-after-free or a blit
     * from freed device memory.
     */
    void onSessionStopped();

    /**
     * @brief Starts building a session from @p runstring on the launch thread.
     * Parsing and validation stay on this thread: they are cheap, give immediate feedback, and
     * swap the process-global active system document that every window reads each frame, so they
     * must never overlap a frame. The worker touches no GuiApp state; the result travels back
     * through the promise, whose readiness is the happens-before edge for every field.
     * @param[in] runstring [const std::string&] Composed launch runstring.
     */
    void startLaunch( const std::string& runstring );

    /**
     * @brief Consume a finished launch job; finish the launch on this thread.
     */
    void pollLaunchJob();

    /**
     * @brief Adopts the session the launch thread built and rebinds every reference into it.
     * Runs at the same frame boundary as onSessionStopped(), for a stronger reason: the swap
     * destroys the previous SystemParameters, which every window holds references into (envelope
     * source_env pointers, registry labels, live editor values), so doing it mid-render is a
     * use-after-free. An import restores the GUI-only members after the registries are rebuilt and
     * before the worker starts, because the layout must be applied before the next NewFrame. A
     * restored layout that carries a UI scale requests it (applied at the next frame start, and
     * persisted), unless `--ui-scale` was given explicitly.
     * @param[in] next [std::unique_ptr<SimulationSession>] The built session, taken over.
     * @param[in] warnings [std::vector<std::string>] Validator notes shown in the Setup launch report.
     */
    void finishLaunch( std::unique_ptr<SimulationSession> next, std::vector<std::string> warnings );

    /**
     * @brief Attaches the GUI-only members of a Full archive.
     * The workspace view state (imgui.ini as layout.ini; panel content, window-open flags and the UI
     * scale setting as panels.json), the change timeline and the snapshots; shared by the Save Project dialog and
     * the session's end-export extras provider.
     * @param[in,out] data [PHOENIX::PhoenixSaveData&] Archive payload that receives the members.
     */
    void attachProjectExtras( PHOENIX::PhoenixSaveData& data );

    /**
     * @brief Gathers the device matrices and writes the project file.
     * Runs at the post-Render frame boundary so captureLayout() sees the finished frame's window
     * geometry, and parks the solver around the device-to-host gather. Success and failure are
     * reported through the notification centre.
     * @param[in] req [const ProjectSaveRequest&] Target path, profile and optional staged runstring.
     */
    void performProjectSave( const ProjectSaveRequest& req );

    /**
     * @brief Renders every registered window and tab offscreen and writes one PNG each.
     * Runs at the frame boundary, so the offscreen contexts may be switched in and out. The
     * candidate list is the dispatch table itself, so a newly registered window or tab needs no
     * change here; the request's window filter only narrows it. Conditional FFT popouts are
     * enabled for the batch and their toggles restored afterwards; a popout with no data renders no
     * frame and is skipped. A filter name that matches no window is warned about, listed in the
     * manifest's `unmatched` and makes the exit code 1. A solver parked by `after` is released
     * once the batch is written. Writes `screenshots.json` next to the PNGs, and `workspace.png` from
     * the grabbed main window when requested. With `exit_after` it records the exit code and asks
     * doFrame() to close the window.
     */
    void runPendingScreenshot();

    /**
     * @brief Advances the `--screenshot` directive by one frame.
     * Once the trigger condition has held for several frames it stages the capture; on the following
     * frame, after the workspace image was grabbed, it raises the request. Without a solver the
     * condition holds at once, so a run without `-start` captures the Setup workspace.
     */
    void armCliScreenshot();

    /**
     * @brief Opens the windows named by the directive's `open` list.
     * Names are matched like the `windows` filter (case, spaces and underscores ignored). Singleton windows get
     * their open flag set; `Envelope Editor` and `Mode Reference` create an editor panel when none of that kind exists;
     * `Time Evolution FFT` shows the spectral popout. A name that matches nothing is reported with the available ones.
     */
    void applyCliOpenWindows();

    /**
     * @brief Handles the capture-only open names that drive the editor shell: `Replace Editor: <type>` replaces the
     * first matrix view by an editor of that type in place, `Move Editor: <workbench>` (or `new`) moves it into that
     * workbench. Both go through the same requests as the header and the drag-and-drop.
     * @param[in] name [const std::string&] One entry of the `open` list.
     * @return [bool] true when the name was one of these actions.
     */
    bool applyCliEditorAction( const std::string& name );

    /**
     * @brief Whether the `--screenshot` trigger condition currently holds.
     * For `after <T> ps` and `after steps <N>` the solver thread parks itself at that point (see
     * SolverThreadState::hold, armed in init()), so the capture shows exactly that state and the
     * run continues afterwards. A run that ends first also counts.
     * @return [bool] True when no solver exists, or when the solver has reached the directive's `after` point.
     */
    bool cliShotConditionHolds() const;

    /**
     * @brief Stages a .phoenix into the pre-launch configuration.
     * The project's config is the base, overlaid by the boot CLI tokens (CLI > project), and the
     * Setup's own staged structural edits win at launch. With @p run_now the launch runstring is
     * composed and a pending launch raised, so finishLaunch() restores the saved state; otherwise
     * only the staged state and the diff panel are populated.
     * @param[in] req [const SetupImportRequest&] Project file, restore toggles and run flag.
     * @param[in] run_now [bool] True to raise the launch immediately after staging.
     */
    void stageProjectImport( const SetupImportRequest& req, bool run_now );

    /**
     * @brief Converts every panel into an immutable result panel: frozen, unbound, self-contained.
     * The Run Summary uses the returned ids to decide what its Dismiss button owns, so panels kept
     * from an earlier run are excluded. The source data is retained rather than the rendered image,
     * because a result panel keeps switching transform and colormap after the solver is gone.
     * Real-valued matrices retain result_real only; the render path branches on
     * result_is_complex, never on a null complex buffer. Only the visible label changes: the
     * "###view_N" suffix is rebuilt from the same panel_id, so the window reappears under the new
     * title in the dock node saved_dock_id names.
     * @return [std::vector<int>] The ids of the panels frozen by this stop.
     */
    std::vector<int> freezePanelsAsResults();

    /**
     * @brief Resolves the UI scale before the main surface exists, so the surface is created at it.
     * An explicit `--ui-scale` wins, then the setting persisted in imgui.ini (readPersistedUiScale(), a text parse
     * that leaves ImGui's own ini loading alone), then Auto (startupUiScaleSetting()). For Auto the display is read
     * without a window (queryUiScaleEnv() with a null handle: the primary monitor's DPI on Windows). The first
     * applyUiScale() re-reads it with the window's own DPI and rebuilds only when that differs, so the common case
     * builds the main atlas once.
     */
    void resolveStartupUiScale();

    /**
     * @brief Applies a pending UI scale request and follows the display while Auto is active.
     * A request (Preferences window, project load) becomes the setting in effect and the persisted one, and
     * imgui.ini is marked dirty so ImGui saves it. While Auto is active or the Preferences window is open, the
     * display is re-read at most every kUiScalePollPeriod of wall-clock time, and at once on the first frame and
     * after a request. When the resolved factor changed, guiAppearance().scale is updated and the main
     * surface rebuilds its fonts and style; popouts and the capture surface follow before their next frame.
     * @note Runs at the start of doFrame(), before ImGui::NewFrame(), on the main surface.
     */
    void applyUiScale();

    /**
     * @brief Loads a layout file, logging any warning once.
     * Every popped-out window is brought home first: a layout describes the main window's docking
     * state, so its geometry would otherwise apply to windows that are not submitted here.
     * @param[in] path [const std::string&] Layout file to load.
     */
    void applyLayout( const std::string& path );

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
     * @return [bool] false when the window was closed.
     * @note Stop, launch, screenshot and layout requests are consumed at the boundary at the end of
     * this function, where no ImGui frame is open on any surface: their handlers destroy or replace
     * objects that every window holds references into.
     */
    bool doFrame();
};

}
