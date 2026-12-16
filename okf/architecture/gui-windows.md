---
type: Architecture
title: GUI windows
description: The editor windows of the redesigned GUI: the editor frame and settings sidebar, the matrix view, the Overview hub, Runstring, Run Summary, Timeline and Δt Schedule, the window-table contract and the overlay coordinate convention.
resource: source/gui/windows
tags: [gui, imgui, editors, sidebar]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-12-05T00:00:00Z }
---

# What

The editors live in the editor dockspace next to the sticky Properties column (see
[GUI shell and Properties](/architecture/gui-shell.md)). Every editor shares one frame: a header, an optional
settings sidebar and a rounded card body. They are rows of `buildWindowTable()` and use the
[widget kit](/architecture/gui-widget-kit.md); none computes a number.

# How

## Editor frame and settings sidebar

`beginWindow()` / `endWindow()` (`include/gui/core/window_frame.hpp`) wrap every subwindow. Windows for which
`editorTypeOf()` answers (`editor_types.hpp`: matrix views, Time Evolution, Spectrum, Kymograph, Topology,
Observables, Mode, Overview, Run Summary, Timeline, History, Snapshot Compare/Preview, Benchmarking, Runstring,
Envelope editors, Δt Schedule, Shortcuts) get the uniform header; Properties and the dialogs do not.

* **Header.** The type chip (its popup, the **Editor Type Menu**, lists `editorTypes()`),
  the data-selector slot, the editor's header actions (`HeaderAction`: icon, optional label, tooltip, toggled state,
  click callback), the settings gear, a split button, pop-out (dock back when hosted) and close. The split button
  opens a new editor of the type: matrix views and envelope editors get a new instance, singleton editors are
  focused. Choosing another type in the switcher **replaces** the editor in place: the new editor docks into the
  node of the old one and the old one closes, but only when the new editor was actually opened (an envelope editor
  that already exists is just focused and the source stays). Both only queue an `EditorRequest` (`requestEditor()`); the frame runs
  `processEditorRequests()` after it has begun and before `buildWindowTable()`, because opening an editor grows the
  panel vectors that a matrix or envelope window holds a reference into while it renders (a push inside the render
  reallocated the vector and left the window on a dangling panel). The same holds for the Run Summary **View** button
  (`PanelManager::queueResult()` reserves the id and keeps the data, `flushResults()` creates the panel in
  `processEditorRequests()`) and the Mode window's **Build matrix...** (queues an Envelope request). A docked editor is a rounded card without an ImGui
  tab bar (the bar appears only while several editors share a dock node); its free header area drags and undocks it,
  and dragging the type chip carries the editor to a workbench (see
  [GUI shell](/architecture/gui-shell.md), Workbenches).
* **Narrow headers.** `drawEditorHeader()` measures its parts and draws the first layout of `fitEditorHeader()`
  (`bar_fit.hpp`) that fits: action labels go first (icon and tooltip stay), then the type name on the chip, then the
  data slot moves into rows below the header, and last the actions, split, pop-out and close move into a **More**
  menu next to the gear. The data items are measured while they are drawn, so a width change shows one frame later.
* **Chrome.** A window fills the slot, actions and sidebar through `setEditorChrome( EditorChrome )` just before
  `beginWindow()`: `data` (a list of items, so that they can wrap), `actions`, `sidebar` and `sidebar_default_open`. The callbacks run inside `beginWindow()`
  (data) and `endWindow()` (sidebar), so they may capture locals by reference.
* **Sidebar.** The gear toggles a right-hand sidebar (`kSidebarW` 320 design px, resizable) that `endWindow()` draws
  with compact kit rows. Besides `chrome.sidebar`, a body adds sections with `addSidebarSection( id, icon, title,
  body )`; the bodies run in `endWindow()`, so they capture state by reference, never body locals.
  `toolbarPopover()` does this itself inside an editor: its content becomes a sidebar section with the button's icon
  and title, and a toolbar row left empty draws nothing. Time Evolution (View, Points, Buffer, Export), Spectrum,
  Kymograph, Topology, History, Benchmarking, Δt Schedule, Timeline, Run Summary and Snapshot windows therefore
  keep their popover controls in the gear sidebar, closed by default. `sidebar_rows.hpp` has the one-line row helpers.
* **Header actions from the body.** `headerAction( id, icon, label, tooltip, active )` draws a button in the header
  of the innermost editor and returns true on the frame it was clicked, so a body keeps its `if ( click ) ...` code.
  The header is drawn before the body, so the button appears one frame after the first call and a click is handed to
  the call of the same frame; inside a `ScopedDisabled` block it is drawn disabled. It replaced the plain toolbar
  buttons: Snapshot (Overview), Copy summary and Dismiss run, Timeline Record / Import / Export / Reset replay / Reset
  view / Clear, the Δt schedule buttons, the Topology overlay toggle and Benchmark Run / Export. Outside an editor it
  falls back to an in-body `toolbarButton()`. Only Record, Snapshot and Run carry a text label; the rest are icon
  buttons whose tooltip names them.
* **Empty states.** An editor without data draws the kit `emptyState()` (centred icon tile, sentence and, where a GUI
  action exists, a button such as Launch, which calls `SetupWindow::requestLaunch()`).
* **Size classes.** `WindowSize` (Small 440x600, Medium 720x520, Large 900x700 design px, each with a minimum) sets
  the first-use size; a popout host always fills its OS window.

## Matrix view

Header: type, matrix picker, Image / Line cut / 3D segmented switch, Save. Sidebar (open by default): Source (matrix,
component), Scale & colormap (log, range, colormap, read-only data range), View, Tools (track tools in the image view,
line-cut components in the line-cut view), Envelope preview (device-computed envelopes) and Advanced (link, freeze,
redraw rate, stride, minimap, history region). The image fills the card (aspect kept with Square pixels, stretched
without) with a colour bar (max and min printed beside the bar ends, mid tick), axes in micrometres at round values
(1, 2 or 5 times a power of ten inside the visible region) and a time stamp chip; the Tools chips wrap at the sidebar
edge (`sameLineOrWrap()`). While a capture runs the available height is capped at the available width, so the
fill-height image does not make the window grow without bound; result views use the same editor. Display-change detection
compares `MatrixPanel::colorize_key` with the previous frame, because edits happen in the sidebar.

## Refinement zones in the matrix view

For a live 2D panel of a run with `--zone` the View section has two switches (disabled with the reason on a run without zones, on a result panel and with FFT shift; both persisted per panel in layouts):

* **Zones** outlines every zone block (core, pieces of a block that wraps over a periodic edge drawn separately) in the level colour `Theme::zoneLevelColor()` (cyan x2, magenta x4, green x8, orange x16) over a black edge, with the label `x2`, `x4`, ... in the top-left corner of the visible part.
* **Fine levels** (default on) draws the block cores of every refined level at native resolution over the base image, coarse to fine, on the colour scale of the base: the auto range (and the colorbar labels, `hist_min/max`) is widened by the core range of the levels (`BlitOptions::extra_raw_min/max`), a fixed range and phase mode apply as they are. The hover tooltip shows the value, the cell-centre coordinates and `level = xN` of the finest level under the pointer.

Geometry is `zone_view.hpp`: level cell `g` of `N 2^l` spans the image fractions `g / (N 2^l)` .. `(g + 1) / (N 2^l)`, the same convention as `imageFrac()`, so blocks follow pan and zoom exactly like the base pixels. Each level's atlas is one texture (`MatrixPanel::level_images`, nearest sampling, colorized with `pixelColorize()` outside the display lock); every core piece is one quad sampling its sub-rectangle, so no alpha mask, rings or unused cells are drawn. Data comes from `Solver::syncLevelDisplay()` (see [zones runtime](refinement-zones-runtime.md#display-in-the-gui)). Cuts, tracked points and kymographs still read the base composite. The Run Summary shows the zone summary the CLI prints (`SystemParameters::zoneSummary()`) in a Refinement zones block.

## Editing refinement zones

Zones are edited in two places that act on **one** list, the staged `--zone` value of `SetupModel::staged` (one `x<2^l> cells x0 y0 x1 y1` clause per line). `--zone` is a structural registry key again: its `default_fn` seeds the staged text from the run's zones, `structuralLine()` writes a multi-line value as one `--zone` line per line, and `composeLaunchRunstring()` replaces the base's `--zone` lines by it, so before a launch the staged zones go straight into the runstring. `composeSystemSwitchRunstring()` drops the staged zones, so while a system switch is staged (`SetupModel::systemSwitchStaged()`) every zone editor is unavailable with the same reason (`kZonesDroppedOnSwitch`): the Grid section shows it as a callout, the Zone tool is disabled with it, and the restart bar, the staged outlines and the "Substeps per base step" row are hidden. While a run exists a zone edit is applied to the running simulation without a restart (see below); the staged list then differs from the running one (`SystemParameters::zones`) only when the simulation refused the list, and `SetupWindow::renderZoneRestart()` shows an amber bar with the reason, the change count, **Restart with new zones** (sets `GuiContext::pending_launch` to the composed staged runstring, i.e. the ordinary launch path: the old session is stopped and its panels kept as results; the run restarts from its initial state) and **Discard**.

**Live apply.** One path, `SetupWindow::commitZones( ctx, list )`: while a run exists it parks the solver (`ScopedSolverPause`), holds the display mutex and calls `Solver::setZones( list )` (see [changing zones during a run](refinement-zones-runtime.md#changing-zones-during-a-run)), which keeps the state. On success the staged text is rewritten to the running zones (so nothing stays staged and no restart bar appears) and a `--zone` event is recorded in the timeline recorder (`EventCategory::Parameter`, the zone lines as value), so a recorded session replays through the `--zone` timeline event. Zones that lie completely inside a zone of the same factor are merged into it first (`Zones::mergeContainedZones()`, one info line; see [zone rules](refinement-zones.md)), so drawing a large x2 around an x2 leaves one x2 and the staged text is the merged list; in Setup the Properties rows stay as typed until the commit or the launch. A list equal to the running one changes nothing. A `ZoneError` (a rule is violated) is shown as a warning notification and nothing changes. Any other refusal (a feature the levels do not support, or a base grid with several subgrids, which the autotuner picks for large grids, so zones cannot be added to a run that started without them) is shown as a notification too, and the list stays staged so that the restart bar can launch with it. Before the run starts (Setup) `commitZones()` only stages the list, as before.

`ZoneStaging` (`include/gui/core/zone_staging.hpp`, reached through `SetupWindow::zoneStaging()`) parses the staged text and validates it with the library: the staged runstring without its `--zone` lines is parsed into a `SystemParameters` (staged grid, boundaries, scheme, noise, envelopes), then `SystemParameters::applyZones()` runs `Zones::validateZones()`, the check the command line runs. `ZoneError::zone` names the offending zone, so the section prints the error under its row. Validation (a hierarchy build) runs after the text has been unchanged for 0.3 s and not while a zone is dragged; the summary is `SystemParameters::zoneSummary()`. The re-parse of the staged configuration is throttled to 0.5 s.

**Properties > Grid > Refinement zones.** A unit switch (base cells, end exclusive, or micrometres as centre and size, snapped outward to base cells by the same code as `--zone ... pos`), one block per zone (factor x2..x64, From / To or Centre / Size rows, delete; the row tooltip gives cells, block memory with ring and substeps), an Add row (adds a zone of the chosen factor at the allowed cell closest to the middle), the **Auto generator** (finest factor, core, margin, min, max; Generate resolves `auto` against the staged envelopes with `SystemParameters::resolveZoneRequests()` and **replaces** the list, notes and warnings of the resolution are shown; the result is ordinary editable zones), the verdict and the summary (cells, memory, substeps, transfer tables). Rows of zones that do not run yet carry the Staged marker while a run exists. While a run exists an edit made here (a number, the factor, Add, Delete, Generate) is staged at once and applied with `commitZones()` as soon as no field is being edited (a typed or dragged number applies when the field is released), so a half-typed number never reaches the solver; a list the library rejects stays staged with its error under the row.

**Zone tool** (2D panel > Tools > Zone, live panels only; disabled with the reason on a result panel, with FFT shift, when a system switch is staged, when the staged configuration does not parse or when the staged grid differs from the running one). The level picker (x2, x4, x8) chooses which level the tool draws, selects and edits; a level is disabled until a zone of the next coarser level is staged. Drag draws a rectangle snapped to base cells, press on a zone of the level selects it and drag moves it, the edges and corners of the selection resize it, `Del` and the Delete button remove it. The region the level allows (`Zones::AllowedRegion`: inside the parent zones minus the nesting distance, away from non-periodic walls) is tinted while the tool is armed and strongly while dragging, and the rectangle is clamped to it (`AllowedRegion::fit()` / `shift()`); a drag only draws a dashed preview outline and an edit is applied on the mouse release through `commitZones()`. A moved zone takes the zones of finer levels that lie completely inside it along (`planZoneMove()`, i.e. `Zones::moveZone()`, with the running grid and rules; the preview outlines every zone that moves and is computed once per base-cell displacement): a move the rules reject (a wall, a nesting distance) shows the zone in red with the reason as tooltip while dragging, and on the release the reason is shown as a notification, the zones stay as they are and the preview disappears. Delete removes the zone from the running simulation at once. The selection remembers its zone and follows it when the list is edited in Properties (cleared when the zone is gone); a drag in progress is abandoned, and validation resumes, when the tool is disarmed or becomes unavailable. Zones that wrap a periodic edge are edited in the list. Zones that the running simulation did not take (staged) are outlined dashed with a `staged` label, running zones keep the solid outlines of the Zones overlay. The sidebar shows the cost of the selection and the restart bar. Before a launch there is no live panel, so the section is the Setup editor (a run started with Start paused offers the tool before the first step).

`AllowedRegion` is a geometric reading of the nesting and wall rules; `PHOENIX_zone_test` checks it against `validateZones()` on sweeps of rectangles (walls, nested levels, touching parents, periodic), and `validateZones()` stays the authority for the staged list.

## Envelope editor

The Envelope editor is the canvas only: the header carries a Spatial / Temporal switch (no toolbar strip above the canvas)
and the view options sit in the gear sidebar (`previewSidebar()`: Spatial view with component, colormap, log scale, range,
"Weight by time" with time and "Follow run", and Reset view; Temporal view with auto range, from / to, curves, "Per component" and samples). Target,
components, apply and revisions are in the Properties Sources tab, which edits the same panel object the viewport
shows (`EnvelopeEditorManager::findPanel()` / `panelForSlot()`); closing a viewport parks its panel in `slot_panels`,
so staged edits and revisions survive. The header shows "Editing <slot>" (plus "(staged)"), the Spatial / Temporal switch (which plot this editor draws),
the action "Open Envelope view" (image icon: the separate window showing both plots) and the action "Edit components"
(wave icon, the Sources rail icon), which makes the panel the Sources target and switches the rail to Sources. Clicking or focusing a viewport
makes its panel the Sources target without changing the rail tab. The spatial canvas is letterboxed to the physical
aspect ratio L_x : L_y, so a round pulse draws round. A
mode-reference viewport has the header action "Save as reference". It carries `load <file>`, `time load <file>` and `cache_after`; Apply keeps loaded terms because
`appendComponentToEnvelope()` writes them back and `loadEnvelopeFiles()` fills the host caches for the preview.

## Envelope view

The header action "Envelope view" of an envelope editor (and the editor type of the same name, `kEnvelopeViewWindowId`)
opens the read-only Envelope View window: the spatial image above the temporal plot of the envelope the Sources tab has
selected (`sources_target_id`), so it follows the selection and redraws live while the envelope is edited. It draws
the panel's CPU preview through the same `renderSpatialCanvas()` / `renderTemporalPlot()` as the editor with
`interactive` false (no handles, drags or add-component click) and rebuilds the preview itself when dirty, so it works for
a slot that has no editor viewport. Zoom, pan, colormap and temporal axis options are the panel's, shared with its editor;
the gear sidebar holds both view sections. The temporal plot picks its time unit with `timeScaleFor()` from the visible
range (axis label `t (ns)`, curves, drag handles and the now marker are drawn in that unit; stored values stay in ps). Per-component curves
are drawn only with several components, or when "Per component" is on, or when the sum is hidden; with one component
they would duplicate the sum curves. The Envelope view header carries the same "Edit components" action. Without a selectable envelope it shows an empty state.

## Overview, Runstring, Run Summary, Timeline, Δt Schedule

* **Overview.** Tabs Run, Envelopes, Panels and Matrices. Run is the hub: quick actions (snapshot, an Open popover of
  analysis and data windows), a per-matrix max and mean |z| table fed by the stats series, and the tracker inventory
  with open/hide buttons. The run state and progress are in the top and status bars and the Properties Run tab, not
  repeated here. Without a solver it shows an empty state.
* **Runstring.** The read-only, wrapped, canonical view with Copy to Clipboard and Save as Config. A Running / Next
  launch switch picks `SystemParameters::toRunstring()` or the staged composition, which carries the startup-only
  settings; `RunstringWindow::openStaged()` opens it on the second view. Reals print as shortest round-trip text
  (`useShortestReals()`), so `1e-07` is never written `9.9999999999999995e-08`.
* **Run Summary.** An outcome card tinted by how the run ended (a divergence shows the solver message, which names a
  smaller step), Clock, Memory and Configuration key-value tables and a matrix table that fills the window.
* **Preferences** (File > Preferences, `Small`). An Interface section with the UI scale: Auto switch with the
  display's pick, factor field and 100 / 125 / 150 / 200 % presets; see [UI scale](/architecture/gui-design-system.md#ui-scale).
* **Timeline.** A toolbar, the lane strip, a full-width event table and an edit card for the selected event, with an
  empty state. **Δt Schedule:** a toolbar, the plot and a trigger table with an empty state. Screenshot names write
  `Δ` as `d` (`dt_Schedule.png`).

## The window table

`buildWindowTable( ctx )` (`window_dispatch.hpp`) is rebuilt every frame and is the single registration point. A
`WindowEntry` holds the exact ImGui id (with a stable `###` suffix, because dock layouts reference it), a menu label,
the render call, the `open` flag (null for windows that cannot close) and a lazy tab-label provider. Properties is the
first entry and exposes the rail tabs; matrix views and envelope editors are appended per panel; solver-backed
windows (Benchmarking while it holds timings, Snapshot Preview) are dropped rather than shown empty; the FFT windows
are listed only while their toggle is on. The contract:

* **Render.** Each entry is invoked exactly once per frame, on exactly one surface, because windows do work before
  their `beginWindow()` (GPU applies, queued `SetNextWindow*` state).
* **Pop-out.** `PopoutManager::pumpAll()` renders an entry on its own OS window (`PHOENIX | <title>`) instead of the
  main surface, filling it; closing the OS window docks it back. A hosted window never gets a pop-out button, and a
  popout whose entry disappears is docked back.
* **Screenshot capture.** The Developer Capture button and `--screenshot` iterate the same table and its tab labels, so
  a window or tab cannot exist in one list and not the others.
  Files are `<window>.png` and `<window>_<tab>.png`; the rail tabs are tabs of Properties, so they come out as
  `Properties_<Tab>.png` (for example `Properties_Grid.png`, `Properties_Time___solver.png`). The old window names are
  aliases in `windows` and `open` (`bin/PHOENIX_GUI.exe --help gui`): `Setup` the System, Grid, Initial state, Time &
  solver, Output and Hardware tabs, `Control` the Run tab, `Parameters` the System and Time & solver tabs,
  `Snapshots` the Data tab, `Developer` and `Widgets` the Developer tab. `open "Workbench: <name>"` switches
  workbench, `open "Editor Type Menu"` opens the type popup of the next editor header drawn. See
  [GUI capture](/architecture/gui-capture.md).

## Coordinates

All GUI positions use the solver's node-centred grid convention `x_i = -L/2 + i L/(N-1)` (`Analysis::GridAxis`):
`nodeCoord()` is the node coordinate, `imageCoord()` / `imageFrac()` map between the displayed image (N pixels around
the N nodes) and physical coordinates (`include/gui/render/grid_sampling.hpp`). Axis ticks, tooltips, tracked points,
topology overlays, line cuts, the cut minimap and the 3D surface use them.

# Why

One header and one sidebar mean a new editor needs only its data slot and its settings, and every editor behaves the
same when docked, split or popped out. The single window table keeps rendering, the pop-out list and screenshots
from drifting apart, and one coordinate convention keeps overlays aligned with what the solver and the analysis
files report.

# Related

- [GUI shell and Properties](/architecture/gui-shell.md) - top bar, rail, workbenches and Properties.
- [Widget kit](/architecture/gui-widget-kit.md) - the rows and sections of the sidebars.
- [The GUI](/architecture/gui.md) - application structure and the window registry.
- [GUI capture](/architecture/gui-capture.md) - screenshots.
- [Analysis](/architecture/analysis.md) - `GridAxis` and the coordinate convention of the outputs.
