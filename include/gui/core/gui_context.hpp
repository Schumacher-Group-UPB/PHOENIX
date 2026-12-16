#pragma once

#ifdef SFML_RENDER

/**
 * @file gui_context.hpp
 * @brief The shared state object handed to every GUI window each frame.
 */

namespace PHOENIX {
class Solver;
class SystemParameters;
class SimulationSession;
namespace Analysis {
class AnalysisEngine;
}
}

namespace PHOENIX::System {
class SystemCatalog;
}

#include <optional>
#include <string>
#include <vector>

#include "gui/core/editor_types.hpp"
#include "gui/core/timeline_recorder.hpp"
#include "gui/core/notifications.hpp"
#include "gui/core/ui_scale.hpp"
#include "system/phoenix_cli.hpp"
#include "system/phoenix_project.hpp"

namespace PHOENIX::Gui {

/**
 * @brief A deferred "Save Project..." request.
 *
 * The dialog collects path and profile; the GUI consumes it at the post-Render
 * frame boundary, where captureLayout has the finished frame's geometry and the
 * device-to-host matrix gather can run against a paused solver. A non-empty
 * `staged_content` writes that runstring instead of the live system's, which is
 * the Setup and Developer "Save as Config" flow.
 */
struct ProjectSaveRequest {
    std::string            path;                                  ///< destination .phoenix path.
    PhoenixProfile         profile = PhoenixProfile::ConfigState; ///< how much to embed.
    std::string            staged_content;                        ///< non-empty = write this runstring instead of the live system's.
};

/**
 * @brief A deferred "import this project into the Setup" request.
 *
 * The Setup Project tab's Import button raises it and the GUI consumes it at the
 * frame boundary. `run_now` stages and launches, since the import is consumed by
 * the run; otherwise it only populates the Setup's staged state and diff panel.
 */
struct SetupImportRequest {
    ProjectDirective directive;         ///< file / replay / exclude
    bool             run_now = false;   ///< stage AND launch the import.
    bool             restore_matrices = true;  ///< restore saved matrix data.
    bool             restore_state    = true;  ///< restore saved solver state.
    bool             restore_layout   = true;  ///< restore the saved workspace layout.
    bool             restore_snapshots = true; ///< restore saved snapshots.
    bool             restore_timeline  = true; ///< restore the saved timeline.
};

/**
 * @brief A deferred "capture every window and tab to PNG" request.
 *
 * Raised by the Developer Screenshot tab's Capture button and by the `--screenshot` CLI
 * directive, and consumed by GuiApp at the post-frame boundary, where no ImGui frame is
 * open on any surface so the offscreen capture surface may be switched in. The windows and
 * tabs come from the dispatch table itself; the request only narrows and routes them.
 */
struct ScreenshotRequest {
    std::string              dir;                   ///< Output folder; empty selects the run's `screenshots` export folder.
    std::vector<std::string> windows;               ///< Window-name filter; empty captures every window.
    bool                     full        = false;   ///< Also write the staged main-window image as `workspace.png`.
    bool                     exit_after  = false;   ///< Close the GUI once the batch is written.
};

struct RenderWindow;
class SolverControl;
class ColormapStore;
class MatrixRegistry;
class EnvelopeRegistry;
class DockLayout;
class PanelManager;
class EnvelopeEditorManager;
class TrackedPointSeries;
class TrackedCutSeries;
class TrackedTopologySeries;
class EnvelopeHistorySet;
class MatrixStatsSeries;
class SnapshotManager;
struct WindowRegistry;
class PopoutManager;
struct Popout;
struct SetupModel;

/**
 * @brief What the application is doing right now.
 *
 * Setup  - no solver: the Setup workspace configures the next run.
 * Running - a solver exists (or has just been stopped and its results retained);
 *           the Control window drives it.
 */
enum class AppMode { Setup, Running };

/**
 * @brief Which set of parameters is editable right now.
 *
 * Pre-launch, `requires_restart` is vacuous — there is nothing to restart — so the
 * only question is whether the registry can write the value at all. Mid-run the
 * stricter rule applies.
 */
enum class ParamEditContext {
    Setup,   ///< pre-launch: any parameter the registry can write.
    Running, ///< mid-run: only runtime-updatable parameters.
};

/**
 * @brief Per-frame solver readouts, set once by GuiApp so every window's render()
 * keeps the uniform render(GuiContext&) signature the dispatch table needs.
 */
struct FrameStats {
    double simulation_time = 0; ///< current simulation time.
    double elapsed_time    = 0; ///< wall-clock time since the run started.
    size_t iterations      = 0; ///< completed solver iterations.
    size_t mirror_serial   = 0; ///< Serial of the host display mirrors (bumped once per refresh). Panel textures are rebuilt only when this changes, so a 144 Hz GUI does not re-colorize and re-upload an unchanged N×N matrix on every frame.
};

/**
 * @brief Keyboard shortcuts that need an active ImGui frame or a solver pause. They
 * are raised from any window's event loop (main or popout) and executed only
 * in the main frame, where both preconditions hold.
 */
struct PendingShortcuts {
    bool snapshot   = false; ///< queue a snapshot capture.
    bool tile       = false; ///< re-tile the open panels.
    bool new_panel  = false; ///< open a new matrix panel.
    bool env_editor = false; ///< open a new envelope editor.
};

/**
 * @brief Shared services and models handed to every window's render()/sample().
 *
 * All objects are owned by GuiApp; the context only aggregates references so
 * windows stay decoupled from each other (cross-window interaction happens
 * through these models and through WindowRegistry open-flags).
 */
struct GuiContext {
    SimulationSession* session = nullptr; ///< The run being displayed. Never null: GuiApp is constructed from a session that outlives it. The session's *solver* is optional — it may not exist yet, or already be destroyed — which is what the accessors below express.

    /**
     * @brief The run's parameter set, valid with or without a live solver.
     *
     * Prefer this over reaching through `solver()` for anything under `.system`.
     * Defined here rather than inline so the header, which every window includes,
     * only needs forward declarations of SimulationSession, Solver and
     * SystemParameters.
     * @return [SystemParameters&] Mutable parameter set of the run or of the staged setup.
     */
    SystemParameters&       system();
    /**
     * @brief Const overload of system().
     * @return [const SystemParameters&] Read-only parameter set of the run or of the staged setup.
     */
    const SystemParameters& system() const;

    /**
     * @brief Whether a solver is currently alive in this session.
     *
     * False in Setup mode, which is where the GUI boots unless -start was given and
     * where a Stop returns to, so every device-backed call site must check it.
     * @return [bool] True when a solver exists (Running mode).
     */
    bool hasSolver() const;

    /**
     * @brief Precondition: hasSolver(). Dereferencing otherwise is a null
     * dereference.
     * @return [Solver&] The live solver.
     */
    Solver& solver();

    /**
     * @brief Null-tolerant variant for code that wants to branch on presence itself.
     * @return [Solver*] The live solver, or nullptr in Setup mode.
     */
    Solver* solverOrNull();

    /**
     * @brief The session's shared measurement store (point, cut and stats series),
     * or nullptr without a solver.
     *
     * The solver thread samples it at each channel cadence; readers must hold
     * solver_ctl.displayLock().
     * @return [PHOENIX::Analysis::AnalysisEngine*] The analysis engine, or nullptr without a solver.
     */
    PHOENIX::Analysis::AnalysisEngine* analysisEngine();

    /**
     * @brief Brings the system's analysis specs up to date with the trackers defined in the GUI,
     * so toRunstring() and project saves emit them.
     */
    void syncAnalysisSpecs();

    RenderWindow&          window;            ///< the main render surface.
    SolverControl&         solver_ctl;        ///< pause/resume coordination.
    ColormapStore&         colormaps;         ///< palette registry.
    MatrixRegistry&        matrices;          ///< displayable device matrices.
    EnvelopeRegistry&      envelopes;         ///< envelope-editor targets.
    DockLayout&            dock;              ///< dockspace host and tiling.
    PanelManager&          panels;            ///< matrix viewer panels.
    EnvelopeEditorManager& env_editors;       ///< envelope editor panels.
    TrackedPointSeries&    tracked_points;    ///< tracked-point time series.
    TrackedCutSeries&      tracked_cuts;      ///< tracked line-cut time series.
    TrackedTopologySeries& tracked_topologies; ///< tracked topological series.
    EnvelopeHistorySet&    env_histories;     ///< envelope value histories.
    MatrixStatsSeries&     matrix_stats;      ///< per-matrix min/max histories.
    SnapshotManager&       snapshots;         ///< saved matrix snapshots.
    TimelineRecorder&      timeline_recorder; ///< GUI change-event recorder.
    NotificationCenter&    notifications;     ///< toast/modal queue.
    WindowRegistry&        windows;           ///< subwindow open flags.
    PopoutManager&         popouts;           ///< popped-out OS windows.

    System::SystemCatalog& catalog; ///< The available system definitions, built-ins plus loaded external files. Owned by GuiApp and shared with the Setup window's system picker, so it outlives a session relaunch and a system loaded from disk stays listed.

    SetupModel&            setup; ///< Staged structural edits and launch options for the next run. Shared by the Setup window and the Developer window's structural tab, so the two can never show different staging.

    FrameStats       frame; ///< Solver readouts for the frame being rendered.
    PendingShortcuts shortcuts; ///< queued shortcut actions executed in the main frame.

    AppMode mode = AppMode::Setup; ///< What the application is doing. Set by GuiApp; read by buildWindowTable() (which windows exist at all) and by paramEditContext().

    /**
     * @brief The parameter-edit context implied by the current mode.
     * @return [ParamEditContext] Running when a solver is live, otherwise Setup.
     */
    ParamEditContext paramEditContext() const {
        return mode == AppMode::Running ? ParamEditContext::Running : ParamEditContext::Setup;
    }

    Popout* current_popout = nullptr; ///< Non-null while a popped-out OS window is being rendered; names the one window that surface hosts. beginWindow() uses it to decide whether to draw the popout button or fill the popout viewport.

    std::optional<std::string> pending_save_layout; ///< Pending layout operations, consumed by GuiApp at the safe frame boundaries. Saves are captured after ImGui::Render(), for accurate geometry; loads are applied before the next ImGui::NewFrame(), which is where imgui.ini is read.
    std::optional<std::string> pending_load_layout; ///< Pending "load layout" request holding the layout file path; applied by GuiApp before the next ImGui::NewFrame() and then cleared.

    UiScaleState ui_scale; ///< UI scale setting, persisted value and Auto pick. Windows raise UiScaleState::pending; GuiApp applies it before the next ImGui::NewFrame(), because the font atlas of every surface is rebuilt and the atlas is locked during a frame.

    bool pending_stop = false; ///< Pending "stop this run" request, raised by the Control window's Stop button and by GuiApp itself once the solver thread has finished. It must NOT be honoured inline: the teardown freezes panels, detaches the matrix registry and destroys the solver, none of which may happen while windows still render against them.

    std::optional<std::string> pending_launch; ///< Pending "launch this runstring" request, raised by the Setup window's Launch button and by a project import. Consumed at the same frame boundary as pending_stop; running it inline would replace the session, and with it the SystemParameters every window holds a reference into, while those windows are mid-render.

    bool launch_busy = false; ///< Whether a launch is currently being built on the launch thread. initializeSolver() runs on a worker rather than inline in the render thread, which would freeze the window for its whole duration; the Setup window keeps painting and disables its Launch button while this is true.

    const char* launch_stage = ""; ///< Human-readable stage of the in-flight launch, e.g. "Building solver…". Purely informative; the worker never writes GUI state.

    std::optional<ProjectSaveRequest> pending_save_project; ///< Pending "save .phoenix project" request from the Project dialog, consumed by GuiApp after ImGui::Render(). Project loading goes through pending_setup_import and pending_launch instead.
    std::optional<SetupImportRequest> pending_setup_import; ///< Pending request to import a project's setup into the Setup model, raised by the Setup Project tab and consumed by GuiApp at the frame boundary.
    std::optional<ScreenshotRequest>  pending_screenshot; ///< Pending request to capture screenshots of the windows, raised by the Developer window or the `--screenshot` directive and consumed by GuiApp after rendering.
    std::vector<std::string>          pending_window_pngs; ///< Paths awaiting a main-window PNG. Raised by saveWindowPng() from inside a window's render and written by GuiApp between ImGui::SFML::Render and display(), the only point where the back buffer holds the finished frame.

    int screenshot_force_tab = -1; ///< Transient, capture-only override read by tabBar(). When >= 0 the next offscreen screenshot renders that tab index. Set and restored around each per-tab capture in GuiApp::runPendingScreenshot(), and -1 the rest of the time. Kept off the windows themselves so forcing a tab never mutates their state.

    std::vector<EditorRequest> editor_requests; ///< Editors queued by the header and menus; executed by processEditorRequests() before the window table is built, so no panel vector grows while a window renders.
    bool show_matrix_placeholder = true; ///< Whether the "Matrix" placeholder window stands in while no matrix view is open. processEditorRequests() clears it when the last matrix view is replaced by another editor type (so the placeholder does not reappear as a tab beside it) and sets it again when a matrix view is requested; a workbench switch sets it too.
    bool open_type_menu = false; ///< Transient, capture-only: the next editor header that is drawn opens its type-switcher popup and clears the flag. Set by `--screenshot open "Editor Type Menu"`.
    bool capturing     = false; ///< Transient: true while PanelExporter::captureWindow() renders a window offscreen. Windows with an inner scrolling child skip it then, so the capture can grow the window to its whole content.
    bool capture_busy  = false; ///< Transient: a window sets it during a capture frame while it waits for asynchronous data (see notifyCaptureBusy()); the capture keeps drawing until a frame passes without it. Cleared by the capture before every frame.

    /**
     * @brief Reports that the window being drawn still waits for asynchronous data.
     * Only meaningful during a capture; outside one it is harmless and cleared by the next capture frame.
     */
    void notifyCaptureBusy() { capture_busy = true; }

    bool goto_setup_project_tab = false; ///< Set by the menu's "Load Project...": the Setup window opens on its Project tab and reveals the import, then clears the flag.

    bool        request_mode_build   = false; ///< Mode-reference build handoff between the Mode window and the envelope editor. The Mode window's "Build matrix…" sets @c request_mode_build and calls EnvelopeEditorManager::add(), which opens a panel in reference mode and clears the flag. When such a panel saves its grid it writes the path into @c saved_mode_reference, which the Mode window consumes and clears on its next frame. This avoids windows holding references to each other.
    std::string saved_mode_reference;         ///< path of the last reference-mode save
};

}

#endif
