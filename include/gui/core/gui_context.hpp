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

    // Pending layout operations, set by the menu bar and consumed by GuiApp at
    // the safe frame boundaries: saves are captured after ImGui::Render()
    // (accurate geometry), loads are applied before the next ImGui::NewFrame()
    // (imgui.ini is consumed there).
    std::optional<std::string> pending_save_layout;
    std::optional<std::string> pending_load_layout;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
