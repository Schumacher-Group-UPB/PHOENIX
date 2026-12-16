---
type: Architecture
title: GUI shell and Properties
description: The top bar, left rail, status bar and notifications, the workbenches, and the Properties column with its edit modes and rail tabs.
resource: source/gui/windows/shell_bars.cpp
tags: [gui, imgui, shell, properties, workbench]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-12-05T00:00:00Z }
---

# What

The GUI is a shell around two dockspaces. `ShellBars` draws the slim top bar, the left icon rail and the status
bar; the **Properties** window (`Properties##props`) is the column the rail drives and the only place a run is
configured, launched and tuned; everything else is an editor in the editor area (see
[GUI windows](/architecture/gui-windows.md)). There are no separate Setup, Control or Parameters windows and no
text menu bar: `SetupWindow`, `ControlWindow`, `SnapshotsWindow` and `DeveloperWindow` remain as content providers
whose rows the Properties tabs call, and `GuiContext::mode` (Setup or Running) decides how a row behaves. Nothing
here computes a number; every row reads or writes `SystemParameters` through the
[parameter registry](/architecture/parameter-registry.md).

# How

## Top bar, rail, status bar

* **Top bar** (`ShellBars::topBar()`, `kTopBarH` 52 px): the banner logo, the menus **File** (Save Project, Load
  Project, Save Config as .txt, Layout: reset, save, load, default, Preferences: the UI scale, see
  [UI scale](/architecture/gui-design-system.md#ui-scale)), **Window** (Pause/Resume, Stop Run, Take
  Snapshot, New View, New Envelope Editor, Tile Views, the editor windows as checkable items, Properties, Snapshots
  and Developer, a Workbench list and a Pop out list) and **Help** (Keyboard Shortcuts); then the workbench tabs; then
  at the right the run state and the transport buttons Launch, Pause/Resume and Stop. Launch is enabled only without a
  solver, the other two only with one. Load Project selects the Data tab and stops a live run. Accelerators come from
  `kShortcuts` (`shortcuts.hpp`), the one table of global keys that `handleShortcut()` dispatches and the Keyboard
  Shortcuts window lists. When the bar is too narrow (large UI scale, small window, many workbenches), `fitTopBar()`
  (`bar_fit.hpp`) drops parts in this order: the run state (the status bar still shows it), half of the tab padding,
  the transport labels, and last the tabs collapse into the active one, whose click lists all workbenches.
* **Rail** (`ShellBars::rail()`, `kRailW` 56 px): one icon button per `RailTab` (`include/gui/core/rail_tabs.hpp`:
  Run, System, Grid, Initial state, Sources, Time & solver, Output, Hardware, Analysis, Data, Developer). One table
  (`railTabInfo()`: label, icon, tooltip) drives the rail, the Properties tab titles and the screenshot aliases.
  Separators sit before System and Analysis, Developer is pinned to the bottom, and a click calls
  `PropertiesWindow::show()`, which also reopens the window.
* **Status bar** (`kStatusH` 32 px): the run state, then `t / t_end` in one auto-scaled unit (for example `17.39 / 51.04 ns`, `timeScaleFor()` picks the unit from the larger value), ms per iteration and ETA with a solver, or
  `system  ·  N  ·  backend` without one; at the right the last notification.
* **Notifications.** `NotificationCenter` is a thread-safe queue; the frame drains it. Warning and Error render as
  top-right toasts, Modal as a message box, and Info only as the status bar line (`NotificationCenter::last`). A run
  stopped by the non-finite guard shows an error banner with a button that opens Run Summary.

## Workbenches

A workbench is a named editor arrangement: which matrix views and singleton editors are open and the dock tree of the
editor dockspace. `WorkbenchSet` (`source/gui/core/workbench.cpp`) is built on `captureLayout()` / `applyLayoutState()`
(`layout_io.hpp`, `dock_layout.hpp`); there is no second layout system. The built-ins are **Setup**, **Run** (active
at start) and **Analysis**. The top bar raises requests (switch, add, duplicate, delete, reset) that `process()`
executes at the frame boundary, before `ImGui::NewFrame`, where an ini snapshot may be loaded. A workbench tab opens a
context menu with Rename, Duplicate, Reset to default arrangement and Delete (not the last one); the **+** button adds
a copy of the current arrangement or an empty one with a single matrix view. Names are made unique. The Properties
window and its dockspace (`PropsDock##host`, 520 design px, resized by a splitter) are sticky: `stripSticky()` removes
them from every workbench's ini snapshot and they are re-attached from the live state on a switch. Workbenches are
persisted in layout files and projects (`WorkbenchSet::snapshot()` / `adopt()`).

**Moving an editor between workbenches.** Dragging the type chip of an editor header (payload `kEditorDragPayload`,
the window id) and dropping it on a workbench tab moves the editor into that workbench; dropping it on **+** creates a
new empty workbench that contains it. Both raise `WorkbenchSet::requestMoveEditor()`, executed at the frame boundary
like the other requests. A stored arrangement is an ini text, so a non-active target is not edited in place: the
editor is removed from the active arrangement (matrix views from its stored panels, a singleton from its persisted
open flag, `openWindowKeysOf()`) and added to the target's panels or flag, the target is applied, and the editor is
docked into its centre node (`DockLayout::dockWhenReady()`, applied after a rebuild of the default tree too, so the
window lands in the centre node rather than the analysis dock). Result panels (run-summary data of one run, stored in
no layout) are not draggable: their type chip shows a tooltip that they stay in the workbench. A matrix view gets a fresh panel id in the target. Editors that belong to no workbench
(envelope editors, per-cut FFT windows, windows without a persisted key) are only carried along: the target is
applied and the window is docked into its centre node. Dropping on the active tab does nothing. Normal ImGui dock
dragging (the free header area) is unchanged.

## Properties

`PropertiesWindow::render()` draws a filter field, the staged-edit bar, the active tab's title (with "launch-only
fields locked" while a run exists) and the tab body in a scrolling child (skipped while `GuiContext::capturing`, so a
capture grows the window). The registry-driven tabs are data: `property_spec.hpp` declares tab, section,
sub-section and row, where a row is a registry key or a `CustomRow` widget, with `RowWhen` (always, setup only,
running only), `requires_system` greying and `hiddenKeys()`. `properties_spec_view.cpp` renders the spec through kit
rows, `properties_rows.cpp` draws registry rows (`paramRow()`), and `PHOENIX_property_spec_test` fails on a
GUI-editable key that is in no row or in two. The filter matches row labels, CLI keys and section titles of every tab
and switches to the first tab with a match.

**Edit modes.** `ParameterEditor` (`parameter_editor.hpp`, `GuiContext::windows.parameters`) is the one apply path:

* **Before a launch** `propose()` writes the staged configuration through the descriptor setter.
* **Live** (running, `ParameterEditor::live`): a runtime-updatable edit is committed to the solver at once, with the
  solver paused around the write, debounced dirty marking, and a timeline event (a drag coalesces into one).
* **Staged**: the edit is held (amber dot, warning ring) until Apply or Discard in the bar at the top of the column.
* **Locked**: while running, a row that is not runtime-updatable or requires a restart is dimmed with a lock and
  "Applies at next launch"; a row that does not apply (for example `--tol` without adaptive stepping, or a missing
  system parameter) is Disabled with the reason.

The Run tab's Parameter edits section switches Live and Staged and has "Save as default" (`captureDefaults()`).
Clicking the decorator of a changed row, or its context menu, reverts it to the baseline kept in `SavedDefaults`
(`saved_defaults.hpp`, every parameter with getter and setter), or drops its staged edit. Typed units: a click on a
real row's unit opens a field that accepts a value with its own unit.

## Tabs

* **Run.** Setup only: Launch (previous-run notice, Validate and report, Start paused, the "Launches: ..." preview
  that the library parses, with warnings). Running only: Parameter edits, Results (retained memory). Always: State &
  progress, Speed (`SimulationSession::setMaxSimPsPerSecond()`), Statistics, Processing (collapsed; Save matrices
  now, channel table, FFT filter), and in Setup the Runstring section. A hand-edited runstring is pinned until a
  launch discards it (`SetupWindow::discardRunstringEdits()`).
* **System.** System cards and workspace, physical parameters grouped into Rates, Interactions and Masses &
  constants, and the TE-TM splitting section, greyed for systems other than `gptetm`.
* **Grid.** Points (N), Spacing (dx, dy; `L = (N - 1) dx`) and Size (L) as paired fields, then Boundaries, then Refinement zones (the zone editor, see [GUI windows](gui-windows.md#editing-refinement-zones)). Time & solver > Solver shows the read-only row "Substeps per base step" while zones are staged.
  `--solver` and `--boundary` stay staged text that the rows read and write through the CLI clause parsers, so
  keywords such as `hamilton` or `absorber <c>` survive an edit of any other row.
* **Initial state.** Random noise (`--initRandom`) and a pointer to the envelope tools.
* **Sources.** `EnvelopeEditorManager::renderSources()` (`envelope_sources.cpp`) edits one target panel, like a
  Blender Properties editor showing the active object. The target is an `EnvelopeEditorPanel` selected by
  `sources_target_id`: the panel of an envelope slot (the same object an Envelope Editor viewport of that slot shows,
  parked in `slot_panels` while no viewport is open) or an open Mode Reference panel, which is listed in the
  Envelopes list with the badge "reference". Sections: Envelopes (slots with a summary and a "staged" mark, the
  "why inactive" tooltip on the inactive badge, Link TE/TM), Selected envelope (Edits matrix, a component list whose
  rows summarise amp, position and size and carry the enabled switch, add / remove / duplicate under that list, then
  the shape, formula or noise editor, Compute mode and Cache after; the Temporal sub-section starts with a "Terms" row
  (count and add button), a component's temporal terms add up, and each term block gets a "Term n" header with its
  remove button only when there are several), Presets, and Apply (mode Apply or Live, Apply,
  Revisions with Preview and Restore and apply). Live is off by default; switching it on opens a modal that says Live
  bypasses the revision history. With a solver an edit is applied to the running matrices and recorded; without one it
  is staged into the slot envelopes, so it reaches the launch runstring and its preview. Noise layers apply to the
  live matrix only and warn that the runstring cannot carry them; the last used noise seed is shown. Edits set
  `EnvelopeEditorPanel::pending_edit` (`markEdited()`); `flushEdit()` then commits (Live) or marks the panel staged.
* **Time & solver.** Time (`--tmax`, `--tstep`, timeline offset), Solver (scheme row at setup only, `--rkvdt` and
  `--tol` while running, the Δt schedule summary with a button for its window, imaginary time) and Stochastic noise.
* **Output.** Files (output phases and history matrices), Processing channels (the shared `channelTableRow()` table:
  every, unit, at, exactly, never per channel; edits go through the registry commit path, so they apply live and are
  timeline-recorded) and the FFT filter.
* **Hardware.** Device (backend cards, device) and Launch shape (setup only, collapsed).
* **Analysis.** One kit list per kind of tracked entity: points, cuts, topology tracks, observables, mode tracks,
  each with open-view and remove actions and an empty callout, plus Benchmarking.
* **Data.** Runs of the workspace (list, rename), Snapshots, Timeline recording and the project import/export card.
* **Developer.** One section per page of the developer window, the first open, plus the **Widgets** gallery of the
  kit in every state (`developer_tab` jumps to it).

# Why

One Properties column replaces three windows because a value should exist once: the same row serves setup and a
running solver, and only its state changes. The spec is data so a test can prove every registry key is reachable
exactly once. Workbenches reuse the layout capture instead of a second layout store, and keeping Properties sticky
means a workbench change never moves the controls.

# Related

- [GUI windows](/architecture/gui-windows.md) - the editors in the editor area.
- [Widget kit](/architecture/gui-widget-kit.md) - the rows, sections and buttons used here.
- [GUI](/architecture/gui.md) - the application and windows registry.
- [GUI capture](/architecture/gui-capture.md) - screenshot names of the tabs and workbenches.
- [Parameter registry](/architecture/parameter-registry.md) - the descriptors behind every row.
