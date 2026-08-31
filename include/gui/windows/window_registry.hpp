#pragma once

#ifdef SFML_RENDER

#include "gui/windows/benchmark_window.hpp"
#include "gui/windows/control_window.hpp"
#include "gui/windows/developer_window.hpp"
#include "gui/windows/history_matrix_window.hpp"
#include "gui/windows/menu_bar.hpp"
#include "gui/windows/overview_window.hpp"
#include "gui/windows/parameters_window.hpp"
#include "gui/windows/project_dialog.hpp"
#include "gui/windows/runstring_window.hpp"
#include "gui/windows/snapshots_window.hpp"
#include "gui/windows/snapshot_compare_window.hpp"
#include "gui/windows/setup_window.hpp"
#include "gui/windows/snapshot_preview_window.hpp"
#include "gui/windows/timeline_window.hpp"
#include "gui/windows/tracked_cuts_window.hpp"
#include "gui/windows/tracked_points_window.hpp"

namespace PHOENIX::Gui {

// The singleton GUI windows, owned by GuiApp and reachable from any window
// through GuiContext (e.g. the menu bar toggling open flags, or a matrix
// panel opening the Time Evolution window after a right-click).
struct WindowRegistry {
    MenuBar             menu_bar;
    // Control and Setup are mode-exclusive: buildWindowTable() submits exactly
    // one of them per frame (see source/gui/core/window_dispatch.cpp).
    ControlWindow       control;
    SetupWindow         setup;
    // The two concerns split out of the flat Control window. Unlike Control
    // they are ordinary closable windows and exist in BOTH modes.
    SnapshotsWindow     snapshots;
    ParametersWindow    parameters;
    OverviewWindow      overview;
    TrackedPointsWindow tracked_points;
    TrackedCutsWindow   tracked_cuts;
    BenchmarkWindow     benchmark;
    DeveloperWindow     developer;
    RunstringWindow     runstring;
    ProjectDialogs      projects;
    TimelineWindow      timeline;
    SnapshotPreviewWindow snapshot_preview;
    SnapshotCompareWindow snapshot_compare;
    // History is one window (subplan 06): HistoryMatrixWindow is the tabbed
    // container; it owns the HistoryViewerWindow (Browse tab) itself.
    HistoryMatrixWindow   history_matrix;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
