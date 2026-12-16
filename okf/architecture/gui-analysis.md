---
type: Architecture
title: GUI analysis and data windows
description: How the GUI mirrors the analysis engine, and the layout of the tracker windows, the matrix view, snapshots, history, the envelope editor, Benchmarking and Developer.
resource: source/gui/windows
tags: [gui, analysis, kymograph, snapshots, envelope]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-25T00:00:00Z }
---

# What

The windows that show results and hold run data. None computes an analysis number: tracked
points, cuts, topologies and statistics are entities of the session's `AnalysisEngine`, and these
windows mirror it and call its functions. The data and tool windows (matrix view, Snapshots,
History Matrix, the Envelope editor, Benchmarking, Developer) share the compact toolbar of
[the design system](/architecture/gui-design-system.md).

# How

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

## Analysis windows

The tracker windows are laid out results first; none of them computes a number.

* **Kymograph** (`tracked_cuts_window.cpp`): a compact toolbar (History, FFT rate, Clear, Export) over one bordered card per cut. A card is a header (visibility switch, name, component bar `|z| |z|² Re Im arg`, a Display popover, k-FFT and f-FFT switches each with its label as one unit, remove) over its heatmap; header units that do not fit the card width wrap to a further row (`sameLineOrWrapWidth()`) and a collapsed card reserves the rows the header used the frame before, which fills the card; the window height is divided between the visible cards. The max-position track and its toggle exist only for `|z|` and `|z|²`. The k-FFT and f-FFT windows are a toolbar (Display, Recompute, Save PNG) over one heatmap that fills the window; on first appearance they dock into the node of the Kymograph window (the analysis dock in the default layout).
* **Time Evolution**: toolbar (Spectrum toggle, View, Points, Buffer, Export), the point list and the plots. A point row is caret, enable switch, colour swatch, name, the compact Series bar (only while collapsed and wide enough), a Show-on-matrix icon button and remove; the expanded part holds the Series and FFT bars (tight segments; FFT wraps below Series at narrow widths) and the sample summary. The frequency step, Nyquist limit and buffer size are in the Buffer popover. Legends name a point by matrix and position in µm.
* **Time Evolution FFT**: toolbar (Spectrum, Plot, Window, Buffer, Export) over the plots and the Peaks, Cursor and Analysis tabs. The enabled plots (Spectrum, Peak track, Peak FFT, FWHM, Rel. power, Mode spacing) are the tabs of one reorderable tab bar; a tab's context menu or the trailing pop-out button of the bar moves a plot into its own dockable window (`Spectrum plot###tevfft_float_*`), and closing that window returns it to the bar. Popped-out plots keep rendering (and the spectrum cache keeps refreshing) while the Spectrum window is hidden or collapsed; without tracked points they show an empty state. The Analysis tab lays its plot and overlay switches out in a grid that adapts to the width, with the spacing pair on kit choices. The window function lives in the Window popover with its weight preview; every CSV export (spectrum, detected peaks, peak tracks, per-plot) is in the Export popover, so the Cursor tab is only its readout table.
* **Topology**: toolbar (Track settings popover, vortex Overlay toggle, View, Export), a track list of at most three rows, the summary line, then the charge/count and winding plots, the optional trajectory plot and a scrollable latest-vortex table. The window height is divided between them by weight, so the window never grows with the vortex count. Each plot has a minimum height of 140 design px; a short dock scrolls instead of squashing them. The matrix-view vortex overlay is off by default, and draws charge labels only while a track has at most `TrackedTopologySeries::max_labels` (50) vortices.
* **Observables** and **Mode**: an empty state with the next action; the define/add form is a collapsible section that opens by itself while there is nothing to show; results (table, plot) follow. Forms use aligned label rows (`include/gui/windows/detail/analysis_form.hpp`).

## Data and tools windows

The windows that hold run data and developer tools share the compact toolbar; none of them computes a number.

* **Matrix view toolbar** (`source/gui/sfml/panels/matrix_panel_window.cpp`): one row of popovers over the image: Source (matrix, component, view as image, line cut or 3D; the button shows the matrix name), Envelope (device-computed envelope slots only), Scale (log, auto or fixed range, colormap), View (aspect, FFT shift, colorbar, axes, the Max history overlay, reset zoom), Track (the button names the armed tool) and More (link, freeze, redraw rate, detail stride, line-cut options, history region). Save sits at the right end next to the value range, which goes through `formatValue()` like the colorbar labels; where the row is too narrow Save moves to a second row. The mini plot of the running maximum in the image corner is off by default and is the View popover's Max history chip. The 2D image is drawn by `renderMatrixPanelImage2D()` over a `Canvas` (image geometry and pointer state) and one named helper per overlay or tool; the line cut is split the same way. The old icon-over-label bubble toolbar (`toolbarBubble*`, `toolbarCard*`) is no longer used by any window.
* **Snapshots**: a toolbar (Take, Restore, Preview, Compare; Storage and More on the right) over a table of the stored snapshots (name, time, where kept, grid). A double click previews. Rename, Delete, the restore scope and Reset to initial live in More. Without snapshots the window shows an empty state whose action takes the first one. **Snapshot Compare** has a labelled source row (A, B, field), a toolbar with the View, Difference and Live popovers, the three canvases and a metrics table; without sources it shows an empty state. **Snapshot Preview** has a Compare action and an empty state for disk-only snapshots.
* **History Matrix**: Record is the recording status, then a table of settings (enable, subsample, region, time window) with a unit column and a Browse action. Browse is the frame browser (`HistoryViewerWindow::renderBody()`, status line above the panel so the fill-height panel is last); without frames it shows an empty state with Rescan.
* **Envelope editor**: the left column is the target and compute strategy, a component table (enabled, index, amplitude, position, size) with Add and Remove, the selected component's sections, and a pinned apply bar (Apply to matrix, Live chip, Revisions, a sentence stating whether edits reach the matrix yet). The right column is a toolbar (Spatial, Temporal, and a View or Axis popover) over the canvas; the time-weighted preview has its own row.
* **Benchmarking**: Live sampling is a toolbar (Sampling and Export popovers), the Record switch, the step-time summary, a scrollable kernel table whose first column is as wide as the longest kernel name (the table scrolls sideways instead of squeezing it), and the detail plot (which leaves room for the Roofline header). Isolated kernels is a toolbar (Run, Protocol popover, Export), the per-step summary and the result tables.
* **Developer**: JIT, Autotune, Debug, Structural, File I/O and Screenshot tabs. Settings that only take effect at launch are explained once per tab instead of tagged per row. The Structural tab no longer draws a runstring of its own: Show runstring opens the Runstring window on its Next launch view, which composes the staged runstring.

# Why

The windows mirror instead of compute because the CLI and the GUI must print the same numbers: a
spectrum, a peak track or a vortex count has one implementation in the backend and the window only
chooses what to display. Results-first layouts with the settings in popovers follow from the same
rule: the window is a view, and its controls are a small set of calls into the engine.

# Related

- [The GUI](/architecture/gui.md) - the shell and the window table.
- [Analysis](/architecture/analysis.md) - the engine these windows mirror.
- [Output files](/usage/output-files.md) - the CSVs the Export popovers write.
