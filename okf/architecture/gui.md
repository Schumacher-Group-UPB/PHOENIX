---
type: Architecture
title: GUI
description: The SFML/ImGui application shell, its window and panel model, docking and layout I/O, theme and colormap stores, projects and snapshots, the timeline recorder, and the solver-pause contract.
resource: include/gui/phoenix_gui.hpp
tags: [gui, imgui, sfml, docking, snapshots, projects, threading]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

`PHOENIX::PhoenixGUI` (`include/gui/phoenix_gui.hpp`) is the pimpl facade the
main loop drives; behind it sits `GuiApp` (declared in the private header
`include/gui/sfml/detail/gui_app.hpp`, defined across `source/gui/sfml/gui_app*.cpp`), which
owns every window, panel and model and runs the per-frame event / sample / render
sequence. The GUI is a *client* of a running simulation: it never steps the
solver, it samples host mirrors the solver publishes and mutates parameters only
while the solver thread is parked.

The whole tree compiles to nothing unless `SFML_RENDER` is defined
(`-DSFML=ON`); without it `PhoenixGUI::update()` returns true immediately and the
run is headless. Every header in `include/gui/` carries that guard.

The run itself, its thread and its files are [sessions and output](/architecture/session-and-output.md);
the pause handshake's solver side is [the solver](/architecture/solver.md); the
parameter table the windows edit is
[the parameter registry](/architecture/parameter-registry.md).

# How

## The frame

`GuiApp::update()` runs `doFrame()` once, then — while paused — keeps calling it
at ~16 ms so the UI still repaints while the solver blocks on `pause_cv`.
`doFrame()` is a fixed sequence, and the order is load-bearing:

1. poll SFML events; feed them to `ImGui::SFML::ProcessEvent`; route key presses
   through `handleShortcut()` unless `ImGui::GetIO().WantTextInput`;
2. apply a pending layout load **before** `ImGui::SFML::Update`, because
   `imgui.ini` is consumed there;
3. run the shortcuts the event loops queued (`PendingShortcuts`: snapshot, tile,
   new panel, envelope editor) — they need a live ImGui frame and/or a pause;
4. read `FrameStats` off `SolverThreadState`'s atomics
   (`display_t`, `display_elapsed`, `display_iteration`, `display_mirror_serial`);
5. refresh `SolverControl::setThreadRunning()`;
6. sample the models — `panels_.updateAll()`, `env_histories_.sample()`,
   `tracked_points_/cuts_/topologies_`, `matrix_stats_.sample()` — but only when
   not paused and a solver exists; otherwise `panels_.updateDirty()` so a
   colorize change at a standstill still shows;
7. drop closed panels and editors, render the dockspace host, update the title;
8. render the menu bar and every entry of `buildWindowTable()` that is not
   popped out, then the project dialogs and the notification toasts;
9. service `structural_reconcile_requested` under a pause (see below);
10. `ImGui::SFML::Render()`, then grab the main window if a workspace or
    `saveWindowPng()` capture is pending (the only point where the back buffer
    holds the finished frame), then a pending layout save / project save;
11. `display()`, then `popouts_.pumpAll()` and `popouts_.processRequests()`, then
    `armCliScreenshot()` and `runPendingScreenshot()`; a finished capture with
    `exit` closes the window here;
12. consume `pending_stop`, poll the launch worker, consume `pending_launch`, then
    `pending_setup_import`.

Steps 11–12 exist because a stop or a launch destroys or replaces the
`SimulationSession` — and therefore the `SystemParameters` every window holds a
reference into — which may only happen with no ImGui frame open on any surface.

## Windows, panels and tabs

Two disjoint sets of things are drawn:

- **Singleton windows**, one instance each, aggregated in `WindowRegistry`
  (`include/gui/windows/window_registry.hpp`): `menu_bar`, `control`, `setup`,
  `snapshots`, `parameters`, `dt_schedule`, `overview`, `run_summary`,
  `observables`, `topology`, `mode`, `tracked_points`, `tracked_cuts`,
  `benchmark`, `developer`, `runstring`, `projects`, `timeline`,
  `snapshot_preview`, `snapshot_compare`, `history_matrix`. `Control` and `Setup`
  are mode-exclusive: exactly one is submitted per frame, selected by
  `GuiContext::mode` (`AppMode::Setup` / `Running`).
- **Dynamic panels**, owned by models: `PanelManager::panels` (matrix viewers,
  each a `MatrixPanel`) and the envelope-editor manager. They are created and
  destroyed at run time and saved/restored as part of the layout.

The registration point is `buildWindowTable()` (`include/gui/core/window_dispatch.hpp`),
rebuilt every frame so the dynamic sets stay in sync. Each `WindowEntry` carries
the exact ImGui id, a menu label, the render call, the window's `open` flag and
its tab labels. The table is what renders a frame, what the popout menu offers,
and what the Developer → Screenshot capture iterates — so a window or tab can
never exist in one of those lists and not the others. Each entry is invoked
**exactly once per frame**, on the main surface or on the popout that hosts it,
because several windows do work before their `beginWindow` (GPU applies, history
sampling, queued `SetNextWindow*` state).

Windows never call `ImGui::Begin` directly. `beginWindow()` / `endWindow()`
(`include/gui/core/window_frame.hpp`) are the shared frame: they add the
pop-out affordance on the main surface, or expand the window to fill its own OS
window and offer "dock back". `tabBar()` draws a window's `TabPage` list, and the
same `tabs()` method supplies the labels to `buildWindowTable()`. The only
exceptions are the dockspace host and the notification toasts, which are not
dockable subwindows.

`GuiContext` (`include/gui/core/gui_context.hpp`) is the sole coupling: a struct
of references to the services (`RenderWindow`, `SolverControl`, `ColormapStore`,
`MatrixRegistry`, `EnvelopeRegistry`, `DockLayout`, `PanelManager`,
`SnapshotManager`, `TimelineRecorder`, …), the session, and the per-frame
`FrameStats`, `PendingShortcuts` and the deferred request queue. Windows hold no
references to each other; cross-window interaction is a model call plus an open
flag.

`PopoutManager` hosts a popped-out window in its own OS window. It is not an
ImGui viewport: the window simply stops being submitted on the main surface and
starts being submitted, filling the viewport, on its own `ImGuiSurface`.

## Docking and layout I/O

`DockLayout` owns the transparent fullscreen dockspace host, the initial split
(Control on a left node at 22%, the first matrix view on the right) and
`tileViews()`, which re-tiles every open panel into a balanced split of the right
node (`default_dock_id`). New panels auto-dock there.

`LayoutState` (`include/gui/core/layout_io.hpp`) is everything a workspace has:

| Field | Contents |
| --- | --- |
| `imgui_ini_snapshot` | raw `imgui.ini` — window geometry and docking |
| `panels` | one `PanelLayoutState` per panel: matrix label, view/display mode, colormap, log scale, manual range, slice axis/index, curve visibility, zoom/pan, aspect, FFT shift, freeze, linked zoom, colorbar, ticks, download cadence, 3D stride |
| `windows_open` | singleton-window open flags |
| `history` | `HistoryBufferState`: the retained-buffer caps and the per-plot display windows |

`captureLayout()` runs after `ImGui::Render()` so the geometry is the finished
frame's; `applyLayoutState()` runs before the next `ImGui::NewFrame()`, because
`imgui.ini` is read there. `panelLayoutStateFrom` / `applyPanelLayoutState` are
the only field-by-field conversion, so adding a panel setting means touching one
pair of functions. A `.layout` file is JSON; inside a `.phoenix` project the same
data travels split: panel content and open flags as `panels.json`
(`serializePortableLayout` / `deserializePortableLayout`) and the ini as
`layout.ini`. File dialogs are NFD-backed helpers in the same header
(`pickLayoutSavePath`, `pickProjectOpenPath`, `pickMatrixSavePath`, …).

## Themes and colormaps

`applyGuiTheme()` (`include/gui/core/phoenix_theme.hpp`) is chosen at compile time
by the CMake option `THEME` (`PHOENIX` default, or the vendored `spectrum`). It
resets and rebuilds `ImGuiStyle` per ImGui context, so every surface applies it in
its own `create()`. No widget names a colour: `PHOENIX::Gui::Theme`
(`theme_palette.hpp`) reads the live `ImGuiStyle::Colors` and derives roles
(`accent()`, `surface()`, `cardBg()`, `trackOff()`, `contrastOn()`), so a control
follows whichever theme is active. Success / warning / danger are the only
constants, because ImGui has no semantic names for them.

`ColormapStore` owns the compiled-in palettes and registers them with ImPlot
(heatmaps) and ImPlot3D (surfaces); each popout re-registers them into its own
plot contexts. The index convention is uniform across the GUI: `-1` means auto
(`vik` for amplitude, `viko` for phase), `>= 0` an explicit palette.

## Matrices and panels

`MatrixRegistry` (`include/gui/core/matrix_registry.hpp`) holds one
`MatrixDescriptor` per displayable matrix, built from the active system
document's declared slots. A descriptor points **straight at** the solver's
`DeviceMatrix<Type::complex>` / `<Type::real>` objects. That is why `detach()` is
mandatory before the solver is destroyed: a dangling descriptor is a read of
freed memory, not a blank panel. `MatrixDescriptor::displayView()` returns a `DisplayView` (complex or real pointer plus size) over the host display mirror; callers hold the display lock while reading it. `PanelManager::updateAll()` refreshes textures
once per published frame, gated on `FrameStats::mirror_serial`, honours each
panel's freeze and `download_every`, and takes the display lock through
`SolverControl::lockDisplay()` — non-blocking, 1 ms budget, skip the frame on
failure. After a stop the panels keep working from buffers they own
(`addResult`, `refreshResultIfDirty`, `retainedResultBytes`).

## Projects

`PhoenixProject` (`include/system/phoenix_project.hpp`) is the `.phoenix`
reader/writer and is deliberately GUI-free so a headless build can consume it.
The archive is a zip of manifest, `config.runstring`, `state.json`, `matrices/`,
and the optional `layout.ini`, `panels.json`, `timeline.json`, `provenance.json`,
`snapshots/` and `system.definition`. `phoenix_project.cpp` holds `save()`,
`load()` and the single-member readers, `phoenix_manifest.cpp` the manifest and
provenance JSON codec, and `phoenix_matrix_members.cpp` the matrix and snapshot
member I/O; they share `include/system/detail/phoenix_project_internal.hpp` and
the zip wrapper `phoenix_archive.hpp`.

`PhoenixSaveData` is the whole input: the runstring (authoritative — the rest of
the manifest is provenance), version/git/host/backend/device/precision, iterator
and RNG engine, seed and step, grid and boundaries, the matrix container format,
optional resume state, and the embedded system definition with its FNV-1a hash.
`PhoenixProfile` chooses how much of it is written: `ConfigOnly`, `ConfigState`
or `Full`. On the GUI side a save or load is a *request*, not a call:
`ProjectSaveRequest` / `SetupImportRequest` are queued and consumed at the frame
boundary, saves after `Render()` (accurate geometry) and loads at the
session-replacing boundary.

## Snapshots

`SnapshotManager` (`include/gui/windows/snapshot_manager.hpp`) captures the full
simulation state, not just the wavefunction: per-component host vectors keyed by
declared state name (`states`, or `state_paths` for disk-backed), the grid it was
taken on, the envelope runstrings, the `KernelParameters`, and the declared system
values. `SnapshotStorage` is `RAM`, `Disk` (under `<outputPath>/snapshots/`, written
by a background task) or `Both`; `max_snapshots` bounds the RAM set and drops the oldest.
The files are written by `Output::writeMatrixFile()` (`include/misc/matrix_io.hpp`)
at full round-trip precision with the `LX LY DX DY TIME` header the solver's own
matrix output uses, and read back through `probeMatrixFile()` / `loadMatrixFromFile()`.
The write tasks are `std::future`s owned by the manager: it joins them before
deleting a snapshot's files and when it is destroyed. `HistoryIndex` reads the
same header through `probeMatrixFile()` (`MatrixProbe::has_geometry`, `Lx`, `Ly`,
`dx`, `dy`, `t`), so no GUI file parses a matrix header by hand.
`restoreSelected()` refuses a grid of a different shape rather than resizing.
`restoreInitial()` is the Reset path and touches exactly what its
`SystemParameters::ResetFlag` bitmask names (matrices / params / envelopes).

Snapshots are taken, restored and reset under a `ScopedSolverPause`; the `S`
shortcut, the Control window and `snapshot_compare` all go through the same
calls. `toPhoenixSnapshot` / `fromPhoenixSnapshot` convert to and from the
project representation, whose snapshots carry a generic matrix list instead.

## Setup: launch configuration

Setup builds the runstring the next launch runs; it adds no grammar of its own.

* **Structural clauses are parsed by the CLI.** `--solver` and `--boundary` stay staged as text
  (`SetupModel::staged`), but the Setup rows read them with `stagedClauseDraft()`, which feeds the
  text to `SystemParameters::parseSolverClause()` / `parseBoundaryClause()`, and write them back with
  `SystemParameters::toSolverClause()` / `formatBoundarySpec()`. A keyword the CLI knows (`hamilton`,
  `batch`, `absorber <c>`, `dirichlet <v>`, `neumann [<g>]`) therefore survives an edit of any
  other row. The choices are the parser's own tables (`DSL::hamiltonianStencilNames()`,
  `boundaryKindName()`, `SolverFactory`).
* **Grid rows.** Labels, units and tooltips of `--N` and `--L` come from their `ParameterDescriptor`;
  `--L` keeps fractional values (the seed is the descriptor's `default_fn`). The precision selector
  offers the descriptor's `choices`.
* **Output card.** The phase table (`initial`, `interval`, `final`, history `matrices` with `batch`, and
  `never`) edits `SystemParameters::output_plan` and the series cadence directly; toRunstring() writes
  them as `--process output` clauses; "At times" edits `OutputPlan::at_times`
  (`--process output at <t>...`, parsed by `cli::parseAtText()`).
* **Initial state card.** `--initRandom` (amplitude, seed through the `--seed` descriptor,
  `cli::kInitNoiseTypes`, perlin correlation length).
* **Load Config...** replaces the runstring with a config file and re-seeds the structural rows from
  it; the text is then what Launch runs.

The Control window's cadence rows are registry rows too (`--outputCadence*`, `--outputAt*`,
`--fftCadence*`, `--fftOnce`, `--fftEnabled`); a ps cadence carries an "exactly" toggle
and each channel row has an `at` text field (`5ps 12.3ps 50% [exactly]`) that edits the channel's
`OutputSchedule::at` list. They are committed through `ParametersWindow::commitParameter()`, so
they are timeline-recorded. The envelope editor carries `load <file>`, `time load <file>` and
`cache_after`; Apply keeps loaded terms because `appendComponentToEnvelope()` writes them back and
`loadEnvelopeFiles()` fills the host caches for the preview.

## Analysis in the GUI

The GUI computes no analysis numbers of its own. Every tracked point, cut, topology
and matrix-statistics series is an entity of the session's `AnalysisEngine`
(`GuiContext::analysisEngine()` is non-null whenever a solver exists, so no window has
a host-side fallback). The Time Evolution FFT popout mirrors the engine as follows:

* `TrackedPointsWindow::syncSpectral()` pushes the window's settings
  (`SpectralConfig`: window function, smoothing, threshold, peak count, tolerance,
  gap, auto-track, onset fraction, FFT depth; per-point component mask) to the
  engine with `setPointSpectral()`. The engine's spectrum is enabled only while the
  popout is open. Until the user edits a setting each point keeps the settings it
  was created with, so a CLI-seeded point shows exactly what the CLI computes.
* `refreshFftCache()` copies `PointSpectrum` and `PeakTracker` of a point whenever
  the point's engine version changed (gated by the popout's cadence) and derives
  the peaks (`detectPeaks`) and the drift spectra (`trackDriftSpectra`) outside the
  display lock.
* The Cursor tab calls `cursorReadout()` and `bandStats()` and caches the result by
  cursor, band and snapshot version; the Analysis tab calls `summarizeTrack()`,
  `growthFit()` and `trackSpacing()`; following or releasing a peak is
  `addPointPeak()` / `removePointPeak()`.
* Every export (series, spectrum, peaks, scatter, tracks, peak FFT) is
  `AnalysisEngine::writePointFile()` into `exportDir()`, the same writer the CLI
  uses.
* Trackers added in the windows are part of the run, not previews: before the Runstring
  window, `Save Config`, a project save or the end-of-run manifest reads
  `toRunstring()`, `GuiContext::syncAnalysisSpecs()` (`SimulationSession::syncAnalysisSpecs()`)
  copies the engine's specs into `SystemParameters`, so they come out as
  `--trackPoint`/`--trackCut`/`--trackTopology`/`--trackMode` clauses and replay
  headless. Only the Overview matrix readouts and a mode track with a snapshot,
  live-state or history reference stay transient (`runtime_only`).
* The Run Summary window shows the `RunSummary` that `captureRunSummary()` also writes as
  the `summary` object of `manifest.json`; the window adds only its matrix rows and result
  panels. "Save matrices now" is `Solver::outputMatrices( ..., "_manual" )`; headless the
  same dump is `--process output at <t>`. The Snapshot Compare metrics are `compareFields()` and
  `buildDeltaField()`, the functions `--compare` runs on files.

The time-series mirror of a point (`TrackedPoint::times`, `values_*`) is a display
copy: `mirrorSeries()` appends only the samples newer than its last one.

Other frame-loop costs: a matrix view that was not drawn last frame
(`MatrixPanel::visible`, set from `beginWindow()`) is not re-colourised, and
refreshes when shown again; `pixelBlit()` colourises its rows in parallel; while the
run is paused and no event arrived for `kIdleFrames` frames `GuiApp::update()` waits
for window events with a timeout instead of redrawing at 60 Hz (not while a
`--screenshot` directive is active).

## Timeline recorder

`TimelineRecorder` (`include/gui/core/timeline_recorder.hpp`) writes GUI-driven
changes into the backend-owned `ChangeTimeline` (`SystemParameters::timeline`), so
`--timeline` replay, the Timeline window and recording all share one instance.
`record()` appends a discrete event and marks it already applied, because a
live-recorded change *was* applied when it was made. `beginOrContinueGesture()` /
`endGesture()` coalesce a slider drag or a typed field into exactly one event by
overwriting the last entry while the gesture is held.

## The solver-pause contract

`SolverControl` (`include/gui/core/solver_control.hpp`) is the single seam to the
solver thread; the shared flags live in `SolverThreadState`
(`include/misc/solver_thread.hpp`): `paused`, `stop`, `solver_actually_paused`,
`pause_mutex` / `pause_cv`, `display_mutex`, the display atomics and
`display_mirror_serial`.

- **Pause**: `pauseForUpdate()` sets `paused`, then spins up to `kMaxWaitMs = 2000`
  waiting for `solver_actually_paused`, and reports idleness in
  `pauseConfirmed()`. `resumeAfterUpdate()` only resumes when this caller was the
  one that auto-paused.
- **Guard**: `ScopedSolverPause` is the RAII form. Anything about to mutate device
  storage must check `confirmed()` and abort otherwise. Every mutating window path
  is wrapped in one: parameter edits, envelope apply, snapshot take/restore, reset,
  structural reconcile.
- **Display lock**: `displayLock()` blocks and is for callers that must see a
  consistent frame (snapshot capture, project save, a mutation already parked);
  `lockDisplay()` is the non-blocking per-frame read the render thread uses,
  because the solver holds `display_mutex` across `syncDisplayMatrices()` and the
  analysis sampling, which on a large grid is far longer than a frame.
- **Dirty flags**: `markParametersDirty()` forces a plan re-record;
  `markParametersDirtyDebounced()` defers it by 250 ms while a baked parameter is
  being dragged, and `pollDebouncedDirty()` (called once per frame) fires it —
  otherwise a slider drag would be a recompile storm.
- **Structural deferral**: a timeline event can enable a matrix, which
  reallocates device storage. The solver thread only raises
  `structural_reconcile_requested`; `doFrame` consumes it under a pause and calls
  `Solver::refreshGuardsAndReconcile()`, after which `MatrixRegistry::build()` and
  `EnvelopeRegistry::build()` run in lockstep with the new storage.
- **No-thread case**: `setThreadRunning(false)` makes `pauseForUpdate()` report
  "safe to mutate, nothing to wait for", which covers the window between
  `initializeSolver()` and `startThread()` and the state after a stop.

## Launch and stop

`startLaunch()` kicks a worker that builds a `SimulationSession` and calls
`initializeSolver()` (device init, JIT warm-up, initial matrix dump) — formerly an
inline freeze of the whole window. `GuiContext::launch_busy` / `launch_stage`
let the Setup window paint a progress state and disable its button. `pollLaunchJob()`
adopts the finished session at the frame boundary, then `finishLaunch()` swaps,
rebuilds the registries and attaches the solver to `SolverControl`. A natural
end-of-run (`threadFinished()`) funnels into the same `pending_stop` request an
explicit Stop raises, so both leave the GUI in the same state: results retained,
window open. The frame joins the finished thread first, so a run stopped by the
non-finite guard (`SimulationSession::diverged()`) is already `Failed`: an Error
notification carries the message and the Run Summary window opens with its "Run
failed" banner and the same text, which stays until the next launch.

## Screenshots

`runPendingScreenshot()` renders every `WindowEntry` and each of its tabs
offscreen through `PanelExporter::captureWindow()` and writes `<dir>/<window>.png`
and `<dir>/<window>_<tab>.png` (names are unique), plus `screenshots.json`
(`t`, `iteration`, `dir`, `entries` with `id`, `title`, `tab`, `file`, `w`, `h`,
`content_w`, `content_h`, `truncated`, and `skipped` / `failed` lists). The
Developer Capture button and the CLI share it through `ScreenshotRequest`.

A capture never trusts a window's default size. The canvas is the GPU's maximum
texture size capped at 4096 px. Each window starts from the size it took on its
first capture, with scroll reset, and is drawn until its size and content size
are stable (3 to 12 frames); while `ScrollMax` is positive it is enlarged and
settled again (3 rounds). `truncated` is set when it still scrolls by more than
16 px afterwards: at the canvas limit, or because its content tracks the window
size (`overflow_w` / `overflow_h` in the manifest give the remainder). The mouse is parked off-canvas.

`--screenshot` (see [CLI](/usage/cli.md)) is parsed into `SystemParameters::screenshot`
and copied into `GuiApp` at `init()`. `armCliScreenshot()` waits until the
`after` condition has held for 8 frames. For `after <T> ps` / `steps <N>`
`init()` arms `SolverThreadState::hold_at_t` / `hold_at_iteration` before the
solver thread starts; the thread refreshes the display mirrors at that step and
parks (`hold`) until the batch has been written, so the capture shows exactly
that point. A run without a solver, i.e. without `-start`, qualifies at once, so
it captures Setup, grabs the docked main window
for `full`, then raises the request. With `exit` the batch sets
`exitCode()` (1 when nothing was captured or a file failed) and `doFrame()`
closes the window, so shutdown takes the normal path. `hidden` hides the main
window at `init()`.

Window titles are the text before `###`; the id after it is stable. Popout OS
windows are titled `PHOENIX | <title>`. Matrix views, Kymograph FFT windows,
envelope editors and Parameters follow this rule; duplicate matrix views are
numbered (`psi_plus (2)`).

## The SFML / ImGui boundary

`source/gui/sfml/` holds only the code that is *directly* SFML- or
ImGui-SFML-dependent and structural:

| File | Why it cannot be backend-agnostic |
| --- | --- |
| `gui_app.cpp` | The application shell: owns `ImGuiSurface`, polls `sf::Event`s, drives `ImGui::SFML::Update` / `Render` / `display` |
| `gui_app_{session,project,screenshot}.cpp` | The rest of `GuiApp`: launch/stop, project save/import, batch capture |
| `../phoenix_gui.cpp` | Implements `PhoenixGUI`, including the headless stub (guarded by `SFML_RENDER`) |
| `imgui_surface.cpp` | Creates one OS window plus its ImGui, ImPlot and ImPlot3D contexts; `makeCurrent()` is the only place all three are switched together |
| `popout_manager.cpp` | Creates and destroys extra `sf::RenderWindow`s and their contexts |
| `app_icon.cpp` | Applies the embedded logo to an `sf::Window` |
| `panels/matrix_panel_window.cpp` | The matrix view window; its PNG export reads the texture back through `sf::Texture::copyToImage()` |

Everything else — ImGui/ImPlot widgets, windows, panels, models — is written
against ImGui alone and lives in `source/gui/{core,envelope,history,panels,render,widgets,windows}`.
The boundary is a convention, not a compiler check, and three files cross it:
`include/gui/core/render_window.hpp`, `include/gui/render/pixel_image.hpp`
(an `sf::Texture` behind an `ImTextureID`) and `source/gui/render/panel_export.cpp`
(offscreen `sf::RenderTexture` capture), plus `source/gui/core/shortcuts.cpp`,
which names `sf::Keyboard::Key` directly. All of them, like every file in the
tree, are inside `#ifdef SFML_RENDER`.

`ImGuiSurface` (`include/gui/core/imgui_surface.hpp`) is the reason the boundary
matters: ImGui-SFML gives every `sf::RenderWindow` its own `ImGuiContext`, which is
what makes a popout possible at all. All three library contexts must be switched
together, and `makeCurrent()` is the only place in the codebase that does so. For
the same reason the no-argument `ImGui::SFML::Shutdown()` is never used — it would
destroy the popouts' contexts too.

# Why

The GUI never steps the solver because two independent clocks would otherwise have
to agree: the solver runs as fast as the device allows while the UI repaints at
60–144 Hz, and a per-frame `iterate()` would either throttle the run to the frame
rate or make every panel's data an arbitrary mix of steps. Sampling published
mirrors under a generation counter separates the two rates without a second copy
of the state.

The pause handshake exists because the alternative — locking every solver data
structure for the GUI — would either stall the render thread inside a long step or
let an edit land mid-iteration. A park-and-confirm protocol makes the unsafe
window explicit and bounded, and `confirmed()` makes each caller decide what to do
when the park did not happen instead of assuming it did.

Frame-boundary deferral is the same argument applied to the object graph: a
launch or a stop replaces the session, and every window is holding a reference
into it, so those transitions are queued and executed where nothing is rendering.

# Related

- [Sessions and output](/architecture/session-and-output.md) — the session the GUI drives.
- [Solver](/architecture/solver.md) — the pause handshake's other side.
- [Parameter registry](/architecture/parameter-registry.md) — the table the editor renders.
- [Analysis](/architecture/analysis.md) — the series the windows plot.
- [Output files](/usage/output-files.md) — where snapshots and exports land.
