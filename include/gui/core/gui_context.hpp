#pragma once

#ifdef SFML_RENDER

namespace PHOENIX {
class Solver;
class SystemParameters;
class SimulationSession;
}

#include <optional>
#include <string>

#include "gui/core/timeline_recorder.hpp"
#include "gui/core/notifications.hpp"

namespace PHOENIX::Gui {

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
class SnapshotManager;
struct WindowRegistry;
class PopoutManager;
struct Popout;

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

    // Is a solver currently alive in this session? Today this is always true —
    // GuiMode::run initializes the solver before constructing the GUI — but the
    // next stage introduces a setup mode in which it is false, so every
    // device-backed call site is already written to tolerate that.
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
    SnapshotManager&       snapshots;
    TimelineRecorder&      timeline_recorder;
    NotificationCenter&    notifications;
    WindowRegistry&        windows;
    PopoutManager&         popouts;

    // Solver readouts for the frame being rendered.
    FrameStats       frame;
    PendingShortcuts shortcuts;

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
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
