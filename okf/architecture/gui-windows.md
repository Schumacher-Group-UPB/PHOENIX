---
type: Architecture
title: GUI windows
description: The menu bar and shortcuts, the Overview hub, the Setup launch configuration, Parameters and Runstring, and the Control, Run Summary, Timeline and Δt Schedule windows.
resource: source/gui/windows
tags: [gui, imgui, setup, control, parameters]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-25T00:00:00Z }
---

# What

The singleton windows that configure and watch a run. Setup builds the runstring the next
launch runs; Control, the Overview hub, Run Summary, Timeline and Δt Schedule watch and steer a live
run; Parameters and Runstring show the same configuration as values and as text. They are
rows of `buildWindowTable()` (see [the GUI](/architecture/gui.md#windows-panels-and-tabs)) built from
the shared widgets in [the design system](/architecture/gui-design-system.md); none computes a number.

# How

## Menus, shortcuts and the Overview hub

The menu bar is organised by task: **Run** (pause/resume, stop, snapshot, then Parameters, Δt Schedule, Timeline, Run Summary), **View** (new/tile views, the view list, Overview, Layout: reset, save, load, defaults, pop out), **Analysis** (Time Evolution, Kymograph, Topology, Observables, Mode, then Benchmarking and Developer), **Data** (Snapshots, Snapshot Compare, History Matrix, New Envelope Editor), **Project** and **Help** (Keyboard Shortcuts). Menu labels equal the window titles. The right end of the bar shows the run state and `t / t_end`. Entries that need a live solver are disabled in Setup mode.

`kShortcuts` (`include/gui/core/shortcuts.hpp`) is the single table of global keys: `handleShortcut()` dispatches from it, menu accelerators come from `shortcutLabel()`, and the Keyboard Shortcuts window lists it with the mouse gestures.

The Overview's first tab, **Run**, is the hub: quick actions (snapshot, an Open popover of analysis and data windows), a per-matrix max and mean |z| table fed by the stats series, and the tracker inventory with open/hide buttons. It does not repeat the run state or progress: those are in the menu bar (`runState()`) and in Control, which also owns the rates, ETA and iteration count. Without a live run it shows an empty state pointing to Setup. The Envelopes, Panels and Matrices tabs follow; their readouts use `formatValue()`.

## Setup: launch configuration

Setup builds the runstring the next launch runs; it adds no grammar of its own.

* **Layout.** A sticky launch bar (`renderLaunchBar()`: Launch, Validate, Start paused, a one-line
  summary, the validation verdict and a bounded error list) sits above the tabs; the tab body scrolls in
  its own child, except during a per-tab screenshot capture, which needs the window to grow. The
  Configure tab is a stack of collapsible sections in workflow order: System & workspace, Grid, Initial
  state & envelopes, Time & solver (`--tmax`, `--tstep` through their registry setters, then scheme,
  execution, adaptive), Output & processing, Hardware (precision, backend, device, launch shape:
  block, subgrids, tile, batch, stencil) and Runstring. Only System & workspace and Grid start open, so the
  window stays a screen high; the other sections open on a click and remember their state. The runstring appears once, in
  that last section; `refreshRunstring()` recomposes it each frame and `effective_runstring_` is what
  Launch and Validate run. Selector cards share the row width (`cardRowLayout()`) and wrap their description over up to six
  lines, so it is not clipped.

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
  Below it the processing-channel table (`include/gui/widgets/channel_table.hpp`, shared with
  the Control window: Output, then GUI, Points, Cuts, Stats, History, Stability; columns every, unit,
  at, exactly, never) edits `SystemParameters::output_schedule` through `applyChannelEdit()`; the History
  row is the cadence of the history-matrices phase.
* **Initial state card.** `--initRandom` (amplitude, seed through the `--seed` descriptor,
  `cli::kInitNoiseTypes`, perlin correlation length).
* **Load Config...** replaces the runstring with a config file and re-seeds the structural rows from
  it; the text is then what Launch runs.

## Parameters and Runstring

The Parameters window lists each value once as label | field | unit
(a click on the unit opens a popup that accepts a value with its own unit), with a filter field and a
Staged/Live switch; staged fields are tinted and a bar shows the count with Apply and Discard. The
Runstring window is the read-only, wrapped, canonical view with Copy and Save as Config; it follows the
configuration (the staged Setup composition in Setup mode; with a run, a Running / Next launch switch
picks `SystemParameters::toRunstring()` or the staged composition, which carries the startup-only settings;
`RunstringWindow::openStaged()` opens it on the second view). `toRunstring()` and `Envelope::toRunstring()` print reals as shortest round-trip text
(`useShortestReals()` in `misc/shortest_real.hpp`), so `1e-07` is never written `9.9999999999999995e-08`.

## Control, Run Summary, Timeline and Δt Schedule

### Control

The Control window's processing table is the same `channelTableRow()` widget, one row per channel
(Output, GUI, Points, Cuts, Stats, History, Series, Stability) with the columns every, unit, at, exactly
and never. An inherited interval is dimmed, an own one outlined, a channel with only an `at` list
shows `off` (a click adds an interval). The rows are registry rows (`--outputCadence*`, `--outputAt*`
including Series and Stability, `--fftCadence*`, `--fftOnce`, `--fftEnabled`) committed through
`ParametersWindow::commitParameter()`, so they apply live and are timeline-recorded; the table only
reports a `ChannelRowEdit` and each caller applies it. Control is split into
`control_window.cpp` (run state, progress, rates) and `control_processing.cpp` (table, FFT filter).

### Run Summary

The Run Summary window has an outcome card tinted by how the run ended (a divergence shows the solver message,
which names a smaller step), Clock, Memory and Configuration key-value tables and a matrix table that fills the
window. 
### Timeline and Δt Schedule

The Timeline window is a toolbar, the lane strip, a full-width event table (stretch columns) and
an edit card for the selected event, with an empty state; the Δt Schedule window is a toolbar, the plot and
a trigger table with an empty state. Screenshot file names write `Δ` as `d` (`dt_Schedule.png`). 

The envelope editor carries `load <file>`, `time load <file>` and
`cache_after`; Apply keeps loaded terms because `appendComponentToEnvelope()` writes them back and
`loadEnvelopeFiles()` fills the host caches for the preview.

# Why

Setup adds no grammar of its own because a second configuration path would drift from the CLI:
every row reads and writes the same `SystemParameters` fields and clause parsers the command line
uses, so a runstring composed here replays headless. The processing table is one widget for the
same reason: Setup stages the channels and Control edits them live through one registry commit path.

# Related

- [The GUI](/architecture/gui.md) - the shell these windows run in.
- [Parameter registry](/architecture/parameter-registry.md) - the descriptors behind every row.
- [Sessions and output](/architecture/session-and-output.md) - the channels and cadences the table edits.
- [Command line](/usage/cli.md) - the grammar Setup composes.
