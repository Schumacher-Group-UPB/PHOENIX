#pragma once

#ifdef SFML_RENDER

namespace PHOENIX {
class Solver;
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
    Solver&                solver;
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
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
