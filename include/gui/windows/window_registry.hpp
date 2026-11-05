#pragma once

/**
 * @file window_registry.hpp
 * @brief Aggregate of the singleton GUI windows owned by GuiApp.
 */

#ifdef SFML_RENDER

#include "gui/windows/benchmark_window.hpp"
#include "gui/windows/control_window.hpp"
#include "gui/windows/developer_window.hpp"
#include "gui/windows/dt_schedule_window.hpp"
#include "gui/windows/history_matrix_window.hpp"
#include "gui/windows/menu_bar.hpp"
#include "gui/windows/mode_window.hpp"
#include "gui/windows/observables_window.hpp"
#include "gui/windows/overview_window.hpp"
#include "gui/windows/parameters_window.hpp"
#include "gui/windows/project_dialog.hpp"
#include "gui/windows/run_summary_window.hpp"
#include "gui/windows/runstring_window.hpp"
#include "gui/windows/snapshots_window.hpp"
#include "gui/windows/snapshot_compare_window.hpp"
#include "gui/windows/setup_window.hpp"
#include "gui/windows/snapshot_preview_window.hpp"
#include "gui/windows/timeline_window.hpp"
#include "gui/windows/topology_window.hpp"
#include "gui/windows/tracked_cuts_window.hpp"
#include "gui/windows/tracked_points_window.hpp"

namespace PHOENIX::Gui {

/**
 * @brief The singleton GUI windows.
 *
 * Owned by GuiApp for the whole program lifetime and reachable from any window
 * through GuiContext (e.g. the menu bar toggling open flags, or a matrix panel
 * opening the Time Evolution window after a right-click).
 */
struct WindowRegistry {
    MenuBar             menu_bar;             ///< Top application menu bar.
    /**
     * @brief Control and Setup are mode-exclusive: buildWindowTable() submits exactly
     *        one of them per frame (see source/gui/core/window_dispatch.cpp).
     */
    ControlWindow       control;
    SetupWindow         setup;                ///< Shown instead of Control while no run is active.
    /** @brief Ordinary closable windows that exist in BOTH modes, unlike Control. */
    SnapshotsWindow     snapshots;
    ParametersWindow    parameters;           ///< Live editing of runtime parameters.
    DtScheduleWindow    dt_schedule;          ///< Interactive timeline editor for the dt schedule.
    OverviewWindow      overview;             ///< Envelope histories and per-matrix statistics.
    RunSummaryWindow    run_summary;          ///< Final statistics of the last finished run.
    ObservablesWindow   observables;          ///< User-defined figures of merit.
    TopologyWindow      topology;             ///< Topological-charge / vortex tracker.
    ModeWindow          mode;                 ///< Mode-projection tracks.
    TrackedPointsWindow tracked_points;       ///< Time series of tracked points.
    TrackedCutsWindow   tracked_cuts;         ///< Kymographs of tracked line cuts.
    BenchmarkWindow     benchmark;            ///< Runtime and isolated kernel benchmarks.
    DeveloperWindow     developer;            ///< JIT / autotune / debug configuration.
    RunstringWindow     runstring;            ///< Read-only CLI reproduction of the system state.
    ProjectDialogs      projects;             ///< `.phoenix` and config save modals.
    TimelineWindow      timeline;             ///< View and export parameter-change events.
    SnapshotPreviewWindow snapshot_preview;   ///< Popup preview of a stored snapshot.
    SnapshotCompareWindow snapshot_compare;   ///< Side-by-side snapshot comparison.
    /** @brief Tabbed container that owns the HistoryViewerWindow (Browse tab) itself. */
    HistoryMatrixWindow   history_matrix;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
