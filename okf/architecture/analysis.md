---
type: Architecture
title: Analysis
description: How observables, tracked points and cuts, spectra, kymographs, statistics, topology and mode projections are sampled and exported.
resource: include/analysis/analysis_engine.hpp
tags: [analysis, observables, spectra, kymograph, topology]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

`PHOENIX::Analysis::AnalysisEngine` (`include/analysis/analysis_engine.hpp`) is
the measurement layer between the solver's matrices and the CSVs a run writes.
It owns the specs parsed from the command line and from the system document, the
accumulated series, and the export. It is shared by the headless path and the GUI,
so a track defined in a window and a track defined with `--trackPoint` sample the
same way.

Two kinds of work happen at two different places: the device reads run on the
solver thread under the display lock, and the O(N²) host passes run on
`OutputAnalysisWorker`. The file names and the CSV layout are in
[output files](/usage/output-files.md); this concept is what is sampled and where
it runs.

# How

## Source layout

The track specs (`PointTrackSpec`, `CutTrackSpec`, `MatrixStatsSpec`,
`ObservableSpec`, `TopologyTrackSpec`, `ModeTrackSpec`) and the read-only
`*SeriesView` structs are in `include/analysis/analysis_specs.hpp`.
`analysis_engine.hpp` includes it and `matrix_source.hpp`, so a caller includes
one header. The engine implementation is split by concern:

| File | Owns |
| --- | --- |
| `source/analysis/analysis_engine.cpp` | `configure()`, runtime add/remove/update, the `*At` views, cadence (`collectDue`), `resolveSnapshot()`, `finish()` |
| `source/analysis/analysis_sampling.cpp` | `samplePoints()`, `sampleCuts()`, `sampleStats()` and the host fallbacks |
| `source/analysis/analysis_compute.cpp` | `compute()` (observable, topology and mode passes) and `commit()` |
| `source/analysis/analysis_writers.cpp` | The CSV writers called by `finish()` and by the GUI exports |

## The transport

Everything the engine reads from the solver goes through
`Analysis::MatrixSource` (`include/analysis/matrix_source.hpp`, with `MatrixSlice`
and `CutSamples`):

| Method | Use |
| --- | --- |
| `resolve(name, MatrixSlice&)` | Full host view of a matrix (complex or real, `n_c × n_r`) |
| `stats(name, MatrixStatsFrame&)` | Device-side min/max/mean reduction |
| `samplePoint(name, col, row, …)` | One decomposed element |
| `sampleCut(name, axis, index, len, …)` | One line, decomposed into abs/re/im/arg |
| `samplePointsBatch` / `sampleCutsBatch` | The same in one gather per matrix |
| `physLenX()` / `physLenY()` | Physical extent, for k-space axes |

`SolverMatrixSource` (defined in `source/session/simulation_session.cpp`) is the
implementation: it resolves a name through
`MatrixContainer::handleForOutput()`, so a declared matrix name and its on-disk
`file_name` both work and no name-shape heuristic exists. Its device ports are
`DeviceMatrix::extractPoint`, `extractPoints`, `extractLine` and the reduce maps —
a point track costs one element read, not a download.

## Solver thread versus worker

`SimulationSession::solverThreadFunc` owns the sequence:

```
stats channel due:
    under display_mutex:
        solver.cacheValues()              (scalar.txt columns)
        analysis_.sampleStats(t)          (per-matrix stats)
        if analysis_.hasOffThreadWork():
            worker_batch.t = t
            analysis_.collectDue(worker_batch)      -- advance `every` counters
            analysis_.resolveSnapshot(*source, worker_batch)  -- device reads
    outside the lock:
        worker_.submit(std::move(worker_batch))

worker thread, no lock:
    analysis_.compute(batch)              -- observables, topology, mode projection
    under display_mutex:
        analysis_.commit(batch, push_scalar_column)
```

`commit()` compares the batch's captured `structure_version` with the engine's
current one and drops the whole batch when a structural edit (a GUI track added
or removed) superseded it. A scalar-key observable's value is appended to
`solver_->cache_map_scalar` at commit, which is why the column stays row-aligned
with `cacheValues()`.

Points and cuts have their own channels and are sampled synchronously on the
solver thread (`samplePoints`, `sampleCuts`) because they are single reads or one
line gather. Their cadence is the `points` and `cuts` output channels, which
default to the global `--process output every` cadence and can be overridden
individually.

## What the engine owns

| Spec | Series | Written as |
| --- | --- | --- |
| `PointTrackSpec` | `PointSeries` — FIFO rings of abs, Re, Im, arg | `_series.csv` |
| `PointSpectrum` + `PeakTracker` | trailing-window spectrum, frequency-continuation peak tracks | `_spectrum.csv`, `_peaks.csv`, `_scatter.csv`, `_tracks.csv`, `_peakfft.csv` |
| `CutTrackSpec` | `CutSeries` — one four-component frame per sample | `_kymograph.csv` |
| `KymoSpatialFft`, `KymoTemporalFft`, `ArgmaxTrack` | spatial FFT per frame, temporal FFT per column, per-frame argmax | `_kfft.csv`, `_tfft.csv` |
| `MatrixStatsSpec` | `MatrixStatsSeries` — 512-sample ring of extrema and means | `_stats.csv` |
| `ObservableSpec` | `times` / `values`, or a `scalar.txt` column | `observable_<name>.csv` |
| `TopologyTrackSpec` | `Vortex` lists, `VortexTrack` trajectories, region winding | `_topology.csv`, `_vortices.csv` |
| `ModeTrackSpec` | overlap Re/Im/modulus/phase and population against a reference | `_mode.csv` |

Every one of these carries an `every` counter (or the stats `every`) so a track
can sample every Nth cadence hit rather than every hit; the counters advance in
`collectDue()` and `sampleStats()`.

## Observables and their expressions

An observable is a named reducer over a pointwise expression:

```
norm : sum cabs2(in(psi)) & unit 1 & key scalar & every 1
```

`ObservableExpr::parse()` accepts `in(<matrix>)`, bare matrix names, declared
parameters, the prelude helpers, `coord_x` / `coord_y`, `pi` / `e` and
`+ - * / ^` (right-associative), and records every identifier it saw so the
snapshot can pre-resolve them. Evaluation is host-side through an
`ObservableContext` that resolves matrices (as complex element access) and scalars.

Scalars resolve through `SystemParameters::resolveIdentifier()`, which is the same
order the formulas and guards use: built-in scalars first (`dx`, `dV`, `pi`,
`h_bar`, ...), then the declared `system_values`. `SimulationSession` installs that
lookup and turns a complex or string result into a hard error rather than a
truncated value.

The reducers are `sum`, `mean`, `max`, `min`, `absmax` and `field`. `key scalar` appends a
column to `scalar.txt`; `key analysis` accumulates its own series and is written as
`observable_<name>.csv`.

The expression grammar also has `arg`, `atan2` and the spatial derivatives `ddx`,
`ddy` and `lap`. A derivative call does not evaluate its argument once: the
evaluator re-evaluates the argument sub-tree at the two neighbours per axis (and
the centre for `lap`) with the coordinates shifted by one step, so nothing is
buffered and derivatives nest at a cost that multiplies per level (`lap` of an
expression is five evaluations of it). `ObservableGrid` carries the shape, the
solver spacing `L / (N - 1)` (the same grid-point convention as `coord_x`) and the
per-axis periodicity, which `MatrixSource::periodicX()` / `periodicY()` supply from
the system's boundary. A periodic axis wraps the neighbour index; any other axis
clamps it, giving a one-sided first difference and a zero-gradient second difference
at the edge cells. Without a grid, a derivative evaluates to zero.

The `field` reducer (alias `none`) runs `evaluateField()` instead of
`reduceExpression()` and keeps the real part of the expression for every cell. It
ignores `key` and `every` still applies. `coord_x` / `coord_y` and the derivative
step share one spacing, the solver's `L / (N - 1)` (`makeSweep()` in
`expression_reduce.cpp` is the single source). `commit()` stores only the latest field in
the observable's state (no series), under `field_mutex_`, and bumps the observable's
version. `AnalysisEngine::observableField()` copies it out from any thread into an
`ObservableField` (row-major data, shape, time, version) and skips the copy while the
caller's version is current, so a display polls it every frame and re-uploads only on
a change. `compute()` also writes every field sample to
`<output>/analysis/observable_<name>_field_<t>ps.txt` through
`Output::writeMatrixFile()` (`writeObservableField()`, directory from
`setFieldOutputDir()`, set by the session), on the worker thread outside the display lock. A tracker that fails to parse or whose mode reference
cannot be read is reported through `setTrackers(..., error)` and skipped, and the
session prints the collected warnings rather than failing the run.

None of the three built-in systems declares `-- Observables --`; the section is a
document feature that a custom system and the GUI use. A document's observables
are copied into `SystemParameters::analysis_observables` while the run string is
parsed, and their presence sets `analysis_requested` — so a system-declared
observable needs no CLI flag and still exports.

## Spectra

`computePointSpectrum()` windows the trailing `fft_window` samples of a
`PointSeries` (`SpectralConfig::fft_window`, 0 meaning the point's whole retained
`hist_window`) and computes a one-sided spectrum; `SpectralConfig` carries the peak
threshold, maximum peak count, tracking tolerance, `max_gap`, auto-activation, the
onset fraction and the window function. `detectPeaks()` runs
`analyzeSpectralPeaks()` on the primary component: it interpolates each peak to
sub-bin precision and reports `fwhm`, `q` and the relative band power.
`PeakTracker::update()` matches peaks to existing tracks by frequency continuity
(`matchPeakTracks()`), `follows()` / `removeNear()` ask and edit that set, and
`trackTolerance()` resolves the automatic 2.5 df window. The derived numbers are
backend functions too: `summarizeTrack()` (chirp, growth, onset, mean linewidth),
`growthFit()` (the `a0 * exp(gamma * (t - t0))` envelope), `trackSpacing()`,
`trackDriftSpectra()` (spectrum of each track's frequency drift), and the readouts
`cursorReadout()`, `bandStats()` and `modeSpacing()`. Transform-based work goes
through `Compute::Host::FFT`.

Every point owns one `PointSpectrum`, one `PeakTracker` and one `SpectralConfig`,
all advanced by the engine on each sample (`updatePointSpectrum()`), so the CLI
writers and the GUI read the same state. The GUI changes it only through the
engine: `setPointSpectral()` (spectrum on or off, component mask, settings; the
spectrum is recomputed at once and the point's version bumped),
`addPointPeak()` / `removePointPeak()`, `resetPointPeaks()` and
`clearPointHistory()`; it reads it through `pointAnalysis()`, a `PointAnalysisView`
of pointers valid under the display lock. A point added at runtime starts with the
spectrum off (`enable_fft = false`), so a run that never opens the FFT window does
not transform anything.

## Kymographs and topology

A cut is a space-time frame; the kymograph helpers turn it into a picture and two
spectrograms. `cutDisplay()` copies the trailing `hist_window` frames into a
frame-major buffer for the chosen `CutComp` (`Abs`, `Abs2`, `Re`, `Im`, `Arg`),
`computeKymoSpatialFft()` transforms each frame along the cut, and
`computeKymoTemporalFft()` transforms each column along time using the recorded
sample spacing. Both caches remember the frame window they cover, so a repeated
draw is free. `finish()` computes them once for the final window instead of per
sample.

Every position the analysis reports uses one convention, `GridAxis` (`include/analysis/grid_coords.hpp`):
node `i` sits at `-L/2 + i * L/(N - 1)`, the solver's grid and `Envelope::calculate()`. Observable
coordinates (`makeSweep()`), vortex cores, cut headers and kymograph argmax tracks all take it from there.

Topology operates on `TopologyField`, a row-major complex view with its own origin
and spacing, which lets the engine analyse a region of the grid rather than the
whole of it. `windingNumber()` integrates `∮dφ/2π` around a circle;
`findVortices()` collects candidates from the 2×2 plaquette circulation plus the
node-diamond loop, refines each cluster with `windingNumber()` so charges past
`|m| = 1` resolve, and applies `min_radius`, `threshold`, `min_dip`,
`require_local_min` and `min_size`. On the engine side, each sample stores the kept
vortices, their charges, the region's winding and the count; `VortexTrack` links
samples across time by continuity so a trajectory keeps one id.

A mode track projects the state onto a reference matrix read from a file (or, in
the GUI, an in-memory snapshot) after applying `comp`, and reports the complex
overlap, its modulus and phase, and the population of the transformed state, so
the ratio stays in `[0, 1]`.

## Snapshot comparison

`snapshot_compare.hpp` is what the GUI's snapshot compare window uses (it hands the
engine the full-resolution fields and downsamples only the result for display):
`compareFields(a, b, N_c, N_r, dx, dy, ...)` returns the L2
difference, both norms, the maximum deviation and the normalized overlap
`|⟨A|B⟩|² / (‖A‖²‖B‖²)`, plus an energy difference from `fieldEnergyApprox()`
when spacing is supplied. `buildDeltaField()` produces the difference field as
`Complex`, `|A|-|B|`, phase difference or `|A|²-|B|²`, always as a complex buffer
so one colour path serves all four. With `normalize` both fields are divided by the
square root of the largest `|z|^2` found in either before they are differenced.

`runCompare()` is the file-level entry point of `--compare`: it reads two matrix
files, calls `compareFields()` and `buildDeltaField()` (the functions above), and
writes `compare_<name>.csv` and the delta matrix; `CompareMode::run()` in
`source/compare_mode.cpp` is the run mode that calls it.

## Export

`AnalysisEngine::finish(out_dir)` creates `<out_dir>/analysis/` and writes one CSV
per accumulated entity: points first (series, spectrum, peaks, scatter, tracks and
peak-drift spectra), then cuts (kymograph, kfft, tfft), stats, observables,
topologies and modes. It returns the number of files written, which the session
prints. Only transient previews (the Overview matrix readouts and a mode track with
an in-memory reference) are marked `runtime_only` and skipped; trackers added in
the GUI are exported like CLI ones.

`exportSpecs()` returns the specs of every non-transient entity, and
`SimulationSession::syncAnalysisSpecs()` copies them into `SystemParameters`
(`analysis_point_tracks`, ...) before `finish()`, the manifest, a project save and
the Runstring window, so `toRunstring()` emits GUI-defined trackers as
`--trackPoint`/`--trackCut`/`--trackTopology`/`--trackMode` clauses. Point specs
carry the window function (`win`, `sigma`, `power`), `autotrack`, `band` and
`spacing`; `setPointSpectral()` writes edited GUI settings back into the spec.
`band` accumulates `bandStats()` and `cursorReadout()` per spectrum update into
`_band.csv`, `spacing` runs `trackSpacing()` over every track pair into
`_spacing.csv`, and a cut with `track` writes `_argmax.csv` from `argmaxTrack()`.
The `_kymograph.csv` header is the physical node positions of the cut, `-L/2 + k * L/(N - 1)`.

A mode track's reference is a file, the initial matrix state captured when the
engine is set up (`initial`) or an envelope slot evaluated by the session's
resolver (`envelope`); `reference_source` in `ModeTrackSpec` selects it.

A point's files are written by `writePointFile( index, PointFile, dir )`, which
`finish()` also calls; the GUI exports go through the same function with their own
target directory, so a file exported from the Time Evolution windows has the same
name pattern, columns and number formatting as the one a CLI run writes for the
same point (`PHOENIX_analysis_test` compares them byte for byte). One CSV
implementation serves both: `Analysis::writeCsvFile` in `analysis/csv.hpp`.

The call sits in `SimulationSession::finish()` after `solver_->finalize()` and
after `worker_.drain()`, so every queued batch has been committed before the
columns are flushed — and only when `analysis_requested` is true and output was
not disabled.

# Why

The split exists because the expensive passes are pure functions of a host
snapshot: a topology scan or a mode projection is O(N²) on the CPU and would
otherwise sit on the per-step critical path, stalling the device. Taking the
snapshot on the solver thread keeps the device reads where the device lives — the
worker never touches it — and committing under the display lock keeps the GUI's
readers consistent without holding the lock during the arithmetic.

Tracker positions are grid indices, not micrometres. `validateInputs()` rejects a
`--trackPoint` pixel or a `--trackCut` index outside `0..N-1` of its axis (columns
for an `x` cut, rows for a `y` cut) with a message naming the valid range, so a
run never starts with a tracker that would sample nothing.

# Examples

```bash
PHOENIX --system gpscalar --time 200 \
  --process stats every 1ps --process points every 1ps \
  --trackPoint psi 200 200 tagname center \
  --trackCut psi 1 200 tagname middle \
  --matrixStats psi tagname all --path out
```

```bash
PHOENIX --system gpscalar --time 200 --trackMode psi reference ref.npy \
  tagname ground --path out
```

The tracker options themselves are in [the command line](/usage/cli.md); the
directory they land in is [output files](/usage/output-files.md).
