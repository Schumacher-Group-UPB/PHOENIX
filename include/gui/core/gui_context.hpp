#pragma once

#ifdef SFML_RENDER

namespace PHOENIX {
class Solver;
class SystemParameters;
class SimulationSession;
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

// A deferred "Save Project..." request. The dialog collects path + profile, then
// the GUI consumes it at the post-Render frame boundary (captureLayout needs the
// finished frame's geometry, and the device->host matrix gather needs a paused
// solver). `staged_content` non-empty = write this runstring instead of the live
// system's (the Setup/Developer "Save as Config" flow).
struct ProjectSaveRequest {
    std::string            path;
    PhoenixProfile         profile = PhoenixProfile::ConfigState;
    std::string            staged_content;
};

// A deferred "import this project into the Setup" request (A2 subplan 03). The
// Setup Project tab's Import button raises it; the GUI consumes it at the frame
// boundary. `run_now` stages AND launches (the import is consumed by the run);
// otherwise it only populates the Setup's staged state + diff panel.
struct SetupImportRequest {
    ProjectDirective directive;    // file / replay / exclude
    bool             run_now = false;
    bool             restore_matrices = true;
    bool             restore_state    = true;
    bool             restore_layout   = true;
    bool             restore_snapshots = true;
    bool             restore_timeline  = true;
};

// A deferred "capture these windows to PNG" request (Developer -> Screenshot).
// Set by the Screenshot window's Capture button; consumed by GuiApp at the
// post-frame boundary, where no ImGui frame is open on any surface so the
// offscreen capture surface may be switched in.
struct ScreenshotRequest {
    std::vector<std::string> window_ids;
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
class EnvelopeHistorySet;
class MatrixStatsSeries;
class SnapshotManager;
struct WindowRegistry;
class PopoutManager;
struct Popout;
struct SetupModel;

// What the application is doing right now.
//
// Setup  - no solver: the Setup workspace configures the next run.
// Running - a solver exists (or has just been stopped and its results retained);
//           the Control window drives it.
//
// A `Launcher` value (a home page with recents) is planned for a later stage and
// is deliberately NOT here yet.
enum class AppMode { Setup, Running };

// Which set of parameters is editable right now. Pre-launch, `requires_restart`
// is vacuous — there is nothing to restart — so the only question is whether the
// registry can write the value at all. Mid-run the stricter rule applies.
enum class ParamEditContext { Setup, Running };

// Per-frame solver readouts, set once by GuiApp so every window's render()
// keeps the uniform render(GuiContext&) signature the dispatch table needs.
struct FrameStats {
    double simulation_time = 0;
    double elapsed_time    = 0;
    size_t iterations      = 0;
};

// Keyboard shortcuts that need an active ImGui frame or a solver pause. They
// are raised from any window's event loop (main or popout) and executed only
// in the main frame, where both preconditions hold.
struct PendingShortcuts {
    bool snapshot   = false;
    bool tile       = false;
    bool new_panel  = false;
    bool env_editor = false;
};

// Shared services and models handed to every window's render()/sample().
// All objects are owned by GuiApp; the context only aggregates references so
// windows stay decoupled from each other (cross-window interaction happens
// through these models and through WindowRegistry open-flags).
struct GuiContext {
    // The run being displayed. Never null: GuiApp is constructed from a session
    // and the session object outlives it. Its *solver*, however, is optional —
    // a session may exist with no solver yet (or with one already destroyed),
    // which is what the accessors below exist to express.
    SimulationSession* session = nullptr;

    // The run's parameter set. Always valid, with or without a live solver — which is why
    // parameter-only windows need no null handling when the GUI later gains a solver-less
    // setup mode. Prefer this over reaching through `solver()` for anything under `.system`.
    SystemParameters&       system();
    const SystemParameters& system() const;

    // Is a solver currently alive in this session? FALSE in Setup mode — which
    // is the state the GUI boots into unless -start was given, and the state a
    // Stop returns to — so every device-backed call site must check it.
    bool hasSolver() const;

    // Precondition: hasSolver(). Dereferencing without that check is a null
    // dereference once the solver becomes optional.
    Solver& solver();

    // Null-tolerant variant for code that wants to branch on presence itself.
    Solver* solverOrNull();

    RenderWindow&          window;
    SolverControl&         solver_ctl;
    ColormapStore&         colormaps;
    MatrixRegistry&        matrices;
    EnvelopeRegistry&      envelopes;
    DockLayout&            dock;
    PanelManager&          panels;
    EnvelopeEditorManager& env_editors;
    TrackedPointSeries&    tracked_points;
    TrackedCutSeries&      tracked_cuts;
    EnvelopeHistorySet&    env_histories;
    MatrixStatsSeries&     matrix_stats;
    SnapshotManager&       snapshots;
    TimelineRecorder&      timeline_recorder;
    NotificationCenter&    notifications;
    WindowRegistry&        windows;
    PopoutManager&         popouts;

    // The available system definitions (built-ins + loaded external files),
    // owned by GuiApp and shared with the Setup window's system picker. It
    // outlives a session relaunch, so a system loaded from disk stays listed.
    System::SystemCatalog& catalog;

    // Staged structural edits + launch options for the NEXT run. Shared by the
    // Setup window and the Developer window's structural tab so the two can
    // never show different staging.
    SetupModel&            setup;

    // Solver readouts for the frame being rendered.
    FrameStats       frame;
    PendingShortcuts shortcuts;

    // What the application is doing. Set by GuiApp; read by buildWindowTable()
    // (which windows exist at all) and by paramEditContext().
    AppMode mode = AppMode::Setup;

    ParamEditContext paramEditContext() const {
        return mode == AppMode::Running ? ParamEditContext::Running : ParamEditContext::Setup;
    }

    // Non-null while a popped-out OS window is being rendered; names the one
    // window that surface hosts. beginWindow() uses it to decide whether to
    // draw the popout button or fill the popout viewport.
    Popout* current_popout = nullptr;

    // Pending layout operations, set by the menu bar and consumed by GuiApp at
    // the safe frame boundaries: saves are captured after ImGui::Render()
    // (accurate geometry), loads are applied before the next ImGui::NewFrame()
    // (imgui.ini is consumed there).
    std::optional<std::string> pending_save_layout;
    std::optional<std::string> pending_load_layout;

    // Pending "stop this run" request, raised by the Control window's Stop
    // button and consumed by GuiApp at the same frame boundary as the layout
    // requests above. It must NOT be honoured inline: the teardown freezes
    // panels, detaches the matrix registry and destroys the solver, none of
    // which may happen while windows are still rendering against them.
    bool pending_stop = false;

    // Pending "launch this runstring" request, raised by the Setup window's
    // Launch button and consumed at the SAME frame boundary as pending_stop.
    // Honouring it inline would be worse than a stop: it replaces the session
    // (and therefore the SystemParameters every window is holding a reference
    // into) while those windows are mid-render.
    std::optional<std::string> pending_launch;

    // Pending "save this .phoenix project" / "load this .phoenix project"
    // requests (A2 subplan 03), raised by the Project dialogs and consumed at
    // the same frame boundaries as the launch/layout requests: saves after
    // ImGui::Render() (accurate layout geometry), loads at the session-replacing
    // boundary. A load, like a launch, must never run while windows render.
    std::optional<ProjectSaveRequest> pending_save_project;
    std::optional<SetupImportRequest> pending_setup_import;
    std::optional<ScreenshotRequest>  pending_screenshot;

    // Set by the menu's "Load Project..." (folded into the Setup): the Setup
    // window opens on its Project tab and reveals the import. Consumed by
    // SetupWindow, which clears it.
    bool goto_setup_project_tab = false;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
