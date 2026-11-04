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
} // namespace Analysis
} // namespace PHOENIX

namespace PHOENIX::System {
class SystemCatalog;
}

#include <optional>
#include <string>
#include <vector>

#include "gui/core/timeline_recorder.hpp"
#include "gui/core/notifications.hpp"
#include "system/phoenix_cli.hpp"
#include "system/phoenix_project.hpp"

namespace PHOENIX::Gui {

/**
 * @brief A deferred "Save Project..." request. The dialog collects path + profile, then
 * the GUI consumes it at the post-Render frame boundary (captureLayout needs the
 * finished frame's geometry, and the device->host matrix gather needs a paused
 * solver). `staged_content` non-empty = write this runstring instead of the live
 * system's (the Setup/Developer "Save as Config" flow).
 */
struct ProjectSaveRequest {
    std::string            path;                                  ///< destination .phoenix path.
    PhoenixProfile         profile = PhoenixProfile::ConfigState; ///< how much to embed.
    std::string            staged_content;                        ///< non-empty = write this runstring instead of the live system's.
};

/**
 * @brief A deferred "import this project into the Setup" request. The Setup Project
 * tab's Import button raises it; the GUI consumes it at the frame boundary.
 * `run_now` stages AND launches (the import is consumed by the run); otherwise
 * it only populates the Setup's staged state + diff panel.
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
 * @brief A deferred "capture every window and tab to PNG" request (Developer ->
 * Screenshot). Set by the Screenshot tab's Capture button; consumed by GuiApp at
 * the post-frame boundary, where no ImGui frame is open on any surface so the
 * offscreen capture surface may be switched in. The set of windows and tabs is
 * the dispatch table itself (buildWindowTable) — there is no per-request list.
 */
struct ScreenshotRequest {};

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
 * @brief Which set of parameters is editable right now. Pre-launch, `requires_restart`
 * is vacuous — there is nothing to restart — so the only question is whether the
 * registry can write the value at all. Mid-run the stricter rule applies.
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
    /**
     * @brief Serial of the host display mirrors (bumped once per refresh).
     *
     * Panel textures are rebuilt only when this changes, so a 144 Hz GUI does
     * not re-colorize and re-upload an unchanged N×N matrix on every frame.
     */
    size_t mirror_serial   = 0;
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
    /**
     * @brief The run being displayed. Never null: GuiApp is constructed from a session
     * and the session object outlives it. Its *solver*, however, is optional —
     * a session may exist with no solver yet (or with one already destroyed),
     * which is what the accessors below exist to express.
     */
    SimulationSession* session = nullptr;

    /**
     * @brief The run's parameter set. Always valid, with or without a live solver — which is why
     * parameter-only windows need no null handling when the GUI later gains a solver-less
     * setup mode. Prefer this over reaching through `solver()` for anything under `.system`.
     */
    SystemParameters&       system();
    /** @brief Const overload of system(). */
    const SystemParameters& system() const;

    /**
     * @brief Is a solver currently alive in this session? FALSE in Setup mode — which
     * is the state the GUI boots into unless -start was given, and the state a
     * Stop returns to — so every device-backed call site must check it.
     */
    bool hasSolver() const;

    /**
     * @brief Precondition: hasSolver(). Dereferencing without that check is a null
     * dereference once the solver is absent.
     */
    Solver& solver();

    /** @brief Null-tolerant variant for code that wants to branch on presence itself. */
    Solver* solverOrNull();

    /**
     * @brief The session's shared measurement store (point/cut/stats series), or
     * nullptr without a solver. The solver thread samples it at each channel
     * cadence; readers must hold solver_ctl.displayLock().
     */
    PHOENIX::Analysis::AnalysisEngine* analysisEngine();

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

    /**
     * @brief The available system definitions (built-ins + loaded external files),
     * owned by GuiApp and shared with the Setup window's system picker. It
     * outlives a session relaunch, so a system loaded from disk stays listed.
     */
    System::SystemCatalog& catalog;

    /**
     * @brief Staged structural edits + launch options for the NEXT run. Shared by the
     * Setup window and the Developer window's structural tab so the two can
     * never show different staging.
     */
    SetupModel&            setup;

    /** @brief Solver readouts for the frame being rendered. */
    FrameStats       frame;
    PendingShortcuts shortcuts; ///< queued shortcut actions executed in the main frame.

    /**
     * @brief What the application is doing. Set by GuiApp; read by buildWindowTable()
     * (which windows exist at all) and by paramEditContext().
     */
    AppMode mode = AppMode::Setup;

    /** @brief The parameter-edit context implied by the current mode. */
    ParamEditContext paramEditContext() const {
        return mode == AppMode::Running ? ParamEditContext::Running : ParamEditContext::Setup;
    }

    /**
     * @brief Non-null while a popped-out OS window is being rendered; names the one
     * window that surface hosts. beginWindow() uses it to decide whether to
     * draw the popout button or fill the popout viewport.
     */
    Popout* current_popout = nullptr;

    /**
     * @brief Pending layout operations, set by the menu bar and consumed by GuiApp at
     * the safe frame boundaries: saves are captured after ImGui::Render()
     * (accurate geometry), loads are applied before the next ImGui::NewFrame()
     * (imgui.ini is consumed there).
     */
    std::optional<std::string> pending_save_layout;
    std::optional<std::string> pending_load_layout;

    /**
     * @brief Pending "stop this run" request, raised by the Control window's Stop
     * button and consumed by GuiApp at the same frame boundary as the layout
     * requests above. It must NOT be honoured inline: the teardown freezes
     * panels, detaches the matrix registry and destroys the solver, none of
     * which may happen while windows are still rendering against them.
     */
    bool pending_stop = false;

    /**
     * @brief Pending "launch this runstring" request, raised by the Setup window's
     * Launch button and consumed at the SAME frame boundary as pending_stop.
     * Honouring it inline would be worse than a stop: it replaces the session
     * (and therefore the SystemParameters every window is holding a reference
     * into) while those windows are mid-render.
     */
    std::optional<std::string> pending_launch;

    /**
     * @brief Whether a launch is currently being built on the launch thread.
     *
     * initializeSolver() (device init + JIT warm-up + the initial matrix dump)
     * used to run inline in the render thread, freezing the whole window for
     * however long it took. It now runs on a worker: the Setup window keeps
     * painting and disables its Launch button while this is true.
     */
    bool launch_busy = false;

    /**
     * @brief Human-readable stage of the in-flight launch ("Building solver…").
     * Purely informative; the worker never writes GUI state.
     */
    const char* launch_stage = "";

    /**
     * @brief Pending "save this .phoenix project" / "load this .phoenix project"
     * requests, raised by the Project dialogs and consumed at the same frame
     * boundaries as the launch/layout requests: saves after ImGui::Render()
     * (accurate layout geometry), loads at the session-replacing boundary. A
     * load, like a launch, must never run while windows render.
     */
    std::optional<ProjectSaveRequest> pending_save_project;
    std::optional<SetupImportRequest> pending_setup_import;
    std::optional<ScreenshotRequest>  pending_screenshot;

    /**
     * @brief Transient, capture-only override read by tabBar(): when >= 0 the
     * next offscreen screenshot renders that tab index. Set/restored around each
     * per-tab capture in GuiApp::runPendingScreenshot(); -1 the rest of the time.
     * Kept off the windows themselves so forcing a tab never mutates their state.
     */
    int screenshot_force_tab = -1;

    /**
     * @brief Set by the menu's "Load Project..." (folded into the Setup): the Setup
     * window opens on its Project tab and reveals the import. Consumed by
     * SetupWindow, which clears it.
     */
    bool goto_setup_project_tab = false;

    /**
     * @brief Mode-reference build handoff (Mode window <-> envelope editor).
     *
     * The Mode window's "Build matrix…" sets @c request_mode_build and calls
     * EnvelopeEditorManager::add(), which opens a panel in reference mode and
     * clears the flag. When such a panel saves its grid, it writes the path into
     * @c saved_mode_reference; the Mode window consumes it (and clears it) on its
     * next frame. Avoids windows holding references to each other.
     */
    bool        request_mode_build   = false; ///< open a reference-mode editor panel
    std::string saved_mode_reference;         ///< path of the last reference-mode save
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
