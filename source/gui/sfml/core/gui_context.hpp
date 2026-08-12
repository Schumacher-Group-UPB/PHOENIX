#pragma once

#ifdef SFML_RENDER

namespace PHOENIX {
class Solver;
}

#include "source/gui/sfml/core/timeline_recorder.hpp"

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
    WindowRegistry&        windows;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
