#pragma once

#ifdef SFML_RENDER

#include "source/gui/sfml/windows/benchmark_window.hpp"
#include "source/gui/sfml/windows/config_dialogs.hpp"
#include "source/gui/sfml/windows/control_window.hpp"
#include "source/gui/sfml/windows/envelope_plot_window.hpp"
#include "source/gui/sfml/windows/menu_bar.hpp"
#include "source/gui/sfml/windows/parameters_window.hpp"
#include "source/gui/sfml/windows/plots_window.hpp"
#include "source/gui/sfml/windows/runstring_window.hpp"
#include "source/gui/sfml/windows/snapshot_preview_window.hpp"
#include "source/gui/sfml/windows/timeline_window.hpp"
#include "source/gui/sfml/windows/tracked_cuts_window.hpp"
#include "source/gui/sfml/windows/tracked_points_window.hpp"

namespace PHOENIX::Gui {

// The singleton GUI windows, owned by GuiApp and reachable from any window
// through GuiContext (e.g. the menu bar toggling open flags, or a matrix
// panel opening the Time Evolution window after a right-click).
struct WindowRegistry {
    MenuBar             menu_bar;
    ControlWindow       control;
    ParametersWindow    parameters;
    PlotsWindow         plots;
    EnvelopePlotWindow  envelope_plots;
    TrackedPointsWindow tracked_points;
    TrackedCutsWindow   tracked_cuts;
    BenchmarkWindow     benchmark;
    RunstringWindow     runstring;
    ConfigDialogs       config;
    TimelineWindow      timeline;
    SnapshotPreviewWindow snapshot_preview;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
