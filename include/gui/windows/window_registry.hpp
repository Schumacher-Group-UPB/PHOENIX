#pragma once

/**
 * @file window_registry.hpp
 * @brief Aggregate of the singleton GUI windows owned by GuiApp.
 */

#ifdef SFML_RENDER

#include "gui/core/parameter_editor.hpp"
#include "gui/windows/benchmark_window.hpp"
#include "gui/windows/control_window.hpp"
#include "gui/windows/developer_window.hpp"
#include "gui/windows/dt_schedule_window.hpp"
#include "gui/windows/history_matrix_window.hpp"
#include "gui/windows/mode_window.hpp"
#include "gui/windows/observables_window.hpp"
#include "gui/windows/overview_window.hpp"
#include "gui/windows/preferences_window.hpp"
#include "gui/windows/project_dialog.hpp"
#include "gui/windows/properties_window.hpp"
#include "gui/windows/run_summary_window.hpp"
#include "gui/windows/runstring_window.hpp"
#include "gui/windows/snapshots_window.hpp"
#include "gui/windows/snapshot_compare_window.hpp"
#include "gui/windows/setup_window.hpp"
#include "gui/windows/shell_bars.hpp"
#include "gui/windows/shortcuts_window.hpp"
#include "gui/windows/snapshot_preview_window.hpp"
#include "gui/windows/timeline_window.hpp"
#include "gui/windows/topology_window.hpp"
#include "gui/windows/tracked_cuts_window.hpp"
#include "gui/windows/tracked_points_window.hpp"

namespace PHOENIX::Gui {

/**
 * @brief The singleton GUI windows.
 *
 * Owned by GuiApp for the whole program lifetime and reachable from any window through
 * GuiContext (the top bar toggling open flags, a matrix panel opening the Time
 * Evolution window after a right-click).
 */
struct WindowRegistry {
    ShellBars           shell;                ///< Top bar, rail and status bar.
    PropertiesWindow    properties;           ///< The Properties window hosting the rail tabs.
    ControlWindow       control;              ///< Run-state rows of the Properties Run and Output tabs (not a window).
    SetupWindow         setup;                ///< Staged-launch content of the Properties tabs (not a window).
    SnapshotsWindow     snapshots;            ///< Snapshot list content of the Properties Data tab (not a window).
    ParameterEditor     parameters;           ///< The apply path of Properties edits (direct, live or staged).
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
    ShortcutsWindow       shortcuts;      ///< Keyboard Shortcuts cheat-sheet opened from Help.
    PreferencesWindow     preferences;    ///< Per-user GUI settings (UI scale) opened from File.
    HistoryMatrixWindow   history_matrix; ///< Tabbed container that owns the HistoryViewerWindow (Browse tab) itself.
};

}

#endif
