---
type: Reference
title: Output files
description: The grid convention, the --process output phases, the matrices/<batch>/ layout, and every file a run writes.
resource: source/solver/solver_output_matrices.cpp
tags: [output, files, formats, manifest]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

Everything a run leaves on disk under `--path` (default `data`): matrix files,
the scalar series, the per-iteration timing table, the run manifest, analysis
CSVs, and the `matrices/<batch>/` folders that hold history and series frames.

# How

## The grid convention

`--N <Nx> <Ny>` is the number of grid **points**, not cells. The points span
`-L/2 .. +L/2` **inclusively**, so

```
dx = L_x / (N_c - 1)        dy = L_y / (N_r - 1)
```

A `400`-point, `40 µm` axis therefore has `dx = 0.10025 µm`, not `0.1 µm`. The
envelope `local` coordinate uses the same convention: `-1 + 2*col/(N_c-1)`.

A matrix is stored **row-major, y first**: shape `(N_r, N_c)`, index
`r * N_c + c`. Every consumer — the ASCII header, `.npy`/`.ash`, pyphoenix — uses
that order.

The wall sits `halo` rings outside the nominal domain on each side, so the
effective cavity of a `zero` boundary is `L + 2*halo*dx`. Expect zero-boundary
energies to differ slightly from a naive `L`-box estimate.

## Output phases

Every `--output` clause is WHAT-first. The default selection is `mat,scalar`. At
runtime `mat` means the matrices marked `& output`; in the start-up `initial` dump
it means every grid matrix, so the initial files also include the envelope inputs
(`pump`, `potential`, ...).

| Clause | Writes |
| --- | --- |
| `--process output initial [keys] [type T] [precision N]` | One dump at `t = 0`: state components as `initial_<name>.<ext>`, allocated envelope inputs under their own name. On by default. |
| `--process output final [keys] [type T] [precision N]` | One dump at the end, named `<name>.<ext>`. On by default. |
| `--process output interval [every <X>] [keys]` | A full-matrix movie into `matrices/<batch>/series/<name>_<t>.<ext>`. Off unless named. |
| `--process output matrices [every <X>] [zone ...] [downsample nx [ny]] [time <t>] [end <t>] [batch <name>] [keys]` | History frames into `matrices/<batch>/<name>_<t>.<ext>`. Off unless named. |
| `--process output <selection>` | Which matrices the phases write, plus the global measurement cadence. |
| `--process output type <npy\|ash\|txt>`, `--process output precision <n>` | Run-wide format and text precision. |
| `--process output [<selection>] at <t>... [exactly] [type T] [precision N]` | Full-matrix dumps `<name>_at_<t>.<ext>` at explicit times (see below). |
| `--process gui\|points\|cuts\|stats\|history\|series\|stability every <X> \| at <t>... \| never` | Processing channels, not file output (see [the CLI](/usage/cli.md#output)). `history` clocks `matrices`, `series` clocks `interval`, `stability` clocks the divergence guard (no file; default `at 5% 10% 50% 100%`, unlike the others it does not inherit the global cadence). |

Rules that are easy to get wrong:

- An explicit key list **replaces** the default, so `--process output final psi` writes
  only `psi`, and `--process output mat` drops `scalar.txt`.
- A list starting with `not` subtracts from the inherited selection:
  `--process output not fft*`, `--process output final not pump`.
- A cadence on a bare selection (`--process output psi,fft every 5ps`) sets the global
  measurement cadence and the initial/final selection; it does **not** write a
  movie. Use `--process output interval every 5ps psi,fft` for that.
- A `type`/`precision` after a WHAT overrides the global setting for that clause:
  `--process output final psi,fft type npy precision 10`.
- `--process output every 5ps all` is a syntax error; the WHAT must come first.
- `never` switches off whatever precedes it and must be the last token of its
  clause. `--process output never` writes no files at all — no matrices, no scalar series,
  no `times.txt`, no `manifest.json` — and cannot be undone by a later clause.
  `mat never` leaves only the scalar series, `scalar never` leaves only the
  matrices, `<phase> never` removes that phase. A processing channel is silenced
  with `--process <channel> never`; a channel keyword inside `--process output`
  (`--output stats never`) is an error that names the `--process` form.
- A cadence is a magnitude plus unit in one token (`5ps`, `10it`,
  `0.5walltime`). Time units mean simulation time; `walltime` means
  seconds of wall clock. Without `exactly` a tick is written at the first step
  at or past its time; `exactly` takes one shorter step to land on it. A phase
  without `every` uses `t_max/50 ps` with `exactly`.

## `matrices/<batch>/`

History and series frames are grouped per solver invocation:

```
<path>/
  matrices/
    batch_000/
      psi_1.500000.npy        history frame (--process output matrices)
      n_1.500000.npy
      series/
        psi_0.500000.npy      movie frame (--process output interval)
        psi_1.000000.npy
    batch_001/
```

The folder is the next free `batch_000`, `batch_001`, ... resolved by scanning
`<path>/matrices/`, or the name given by `batch <name>`. Frames are **never**
deleted automatically: rerunning into the same `--path` appends a new batch
unless you pass a batch name, a fresh `--path`, or pyphoenix's `clean=True`.

`zone <sx> <ex> <sy> <ey>` is end-exclusive on both axes; `downsample nx [ny]`
subsamples the two axes independently (`interval n` is an alias for
`downsample n n`); `time`/`end` gate the window in simulation time.

## Formats

| `type` | Extension | Content |
| --- | --- | --- |
| `txt` | `.txt` | `# SIZE <cols> <rows>[ <header>] :: PHOENIX_ MATRIX`, then a real block, then — for a complex matrix — an imaginary block, one row per line, `%g` values. Precision is significant digits, or full round-trip precision when unset. |
| `npy` | `.npy` | NumPy v1.0 array, `f8` or `c16`, C order. |
| `ash` | `.ash` | Byte-identical to `.npy` except for the magic `\x93PHOENIX`, so it is never mistaken for a `.npy`. |

The `LX`/`LY` of a text header are the extent of the written grid, `(samples - 1) * spacing`, the same
`L = (N - 1) dx` as the run's `--L` (`DX`/`DY` is the spacing between written samples). A windowed or subsampled
frame therefore carries the extent of its own window (`zone`, `downsample`), and a full-grid frame the run's `L`. Before this
convention was applied everywhere, history, interval and `at` frames wrote `samples * spacing` (one spacing too much, e.g. `LX 40.1` for `--L 40`).

MATLAB `.mat` is deliberately not supported. `--process output type` selects the matrix
format; `.txt` also carries the geometry in its header (`LX ... LY ... DX ... DY
... TIME ...`). Without an explicit `--process output type`, the default is `txt` for a
one-shot run and `ash` when the run writes history frames (`--process output matrices`) or sets a global `--process output ... every` cadence
(`FileHandler::resolveDefaultFiletype`). The `--process output interval` phase on its own
does not change the default.

Per-frame suffixes use the simulation time with six decimals
(`std::to_string` on the double), so a frame at `t = 1.5` is `psi_1.500000.npy`.

An FFT spectrum written to disk is **shifted**: DC is at the centre of the array,
matching the FFT-space header (`LX -1 ...`) and every display. The in-memory
buffer stays in native FFT order. The FFT child slot (`psi_fft`, ...) is written
only while a transform is scheduled.

## Refinement-zone patch files

A run with `--zone` writes the cores of its zones next to every state matrix it writes **in full** (whole grid, no `zone` window,
no `downsample`): the initial state (`initial_<name>`), interval, history and `at` frames and the final state. The matrix file itself is the
composite on the base grid as before; the patch file adds the zones at their own resolution. A windowed or subsampled output writes no patch file.
Runs without zones write none.

| Matrix format | Patch file |
| --- | --- |
| `npy`, `ash` | `<matrix>.patches.npz`, an uncompressed NumPy archive |
| `txt` | `<matrix>.patches.txt` |

`<matrix>` is the matrix file's name without extension (`psi`, `initial_psi`, `matrices/batch_000/psi_1.500000`). A text file honours `precision`.
Each zone of each refined level contributes its whole core (not the ring); two zones of one level that overlap each hold the cells of the overlap
twice, with the values the exchange between them keeps equal. Cell `(r, c)` of a core at level `l` (resolution factor `2^l`, `dx_l = dx / 2^l`) lies at
`x = x_origin + c * dx_l`, `y = y_origin + r * dy_l`, where `x_origin = -L_x/2 + ((gx0 + 0.5) / 2^l - 0.5) * dx` and `gx0` is the level cell of the core's first column
(negative for a zone that wraps a periodic edge; the coordinates are then outside `[-L/2, L/2]`).

NPZ members (`.npy` arrays, the matrices in the run's complex type):

| Member | Content |
| --- | --- |
| `meta` | `float64`, shape `[zones, 14]`, one row per zone in zone-list order; columns `level, zone, bx0, by0, bx1, by1, gx0, gy0, w, h, x_origin, y_origin, dx, dy` (`bx0..by1`: the zone's base-cell rectangle, end exclusive) |
| `t` | `float64`, shape `[1, 1]`: simulation time [ps] |
| `level<l>_zone<k>` | the core of zone `k` (index in the zone list) at level `l`, shape `[h, w]` (row, column) |

The text file is one PHOENIX text matrix per zone, concatenated, with the header
`# SIZE <w> <h> LX .. LY .. DX .. DY .. TIME .. LEVEL .. ZONE .. BX0 .. BY0 .. BX1 .. BY1 .. GX0 .. GY0 .. XORIGIN .. YORIGIN .. :: PHOENIX_ MATRIX`
(`LX`/`LY` per the convention above, geometry at full precision) followed by the real and the imaginary block. `pyphoenix.load_patches()`
reads both. `.phoenix` projects store the same cores as `patches/<name>.patches.npz` ([zones runtime](/architecture/refinement-zones-runtime.md#capturing-and-restoring-the-level-state)). The `manifest.json` of a zoned run lists the zones and the patch files. `level<l>_<name>.npy` and `level<l>_blocks.txt` (the whole atlases, rings included, written once at the end)
remain a debug dump.

## Tables

`scalar.txt` is a whitespace-separated table whose header names every column:

```
index n_max n_min psi_max psi_min pump_time_0_imag pump_time_0_real t
```

The first column is the sample index. `t` is the simulation time. There is one
`<name>_min` / `<name>_max` pair per active state component (the modulus extrema)
and one `<slot>_time_<g>_real` / `_imag` pair per non-constant temporal envelope
layer; the remaining columns follow in name order. A column that only appears
mid-run (a live guard flipping a state into existence) is backfilled with `NaN`
so every series stays the same length.

`times.txt` is the per-iteration timing table: an `iteration` column and one
column per kernel that was sampled.

## Tracker CSVs

The analysis trackers write into `<path>/analysis/`, named
`<matrix>_<tag>_<kind>.csv` where `<tag>` is the `tagname` you passed:

| Tracker | Files |
| --- | --- |
| `--trackPoint <m> <col> <row> tagname <label>` | `_series.csv`; with `fft` also `_spectrum.csv`, `_peaks.csv`, `_scatter.csv`, `_tracks.csv` and `_peakfft.csv`; with `band` `_band.csv`; with `spacing` `_spacing.csv` (a file is written only when it has rows) |
| `--trackCut <m> <axis> <index> tagname <label>` | `_kymograph.csv`; with `sfft` `_kfft.csv`; with `tfft` `_tfft.csv`; with `track` `_argmax.csv` |
| `--matrixStats <m> tagname <label>` | `_stats.csv` |
| `--trackTopology <m> tagname <label>` | `_topology.csv` and `_vortices.csv` |
| `--trackMode <m> reference <file>\|initial\|envelope <slot> tagname <label>` | `_mode.csv` |
| `--compare <A> <B> [out <name>]` | `compare_<name>.csv` and `compare_<name>_delta.<ext>` in `--path` (no `analysis/` folder) |
| Observable with `& key analysis` | `observable_<name>.csv` |

The point files have these columns (the GUI's Time Evolution exports write the same
files through the same writer):

| File | Columns |
| --- | --- |
| `_series.csv` | `time_ps, abs, re, im, arg` |
| `_spectrum.csv` | `freq_1ps, mag, phase` (magnitude divided by the window length) |
| `_peaks.csv` | `track, t, freq_1ps, amplitude, fwhm_1ps, q, rel_power`, one row per sample of each mapped track |
| `_scatter.csv` | `t, freq_1ps, amplitude, fwhm_1ps, q, rel_power`, every detected peak without association |
| `_tracks.csv` | `track, samples, dropped, chirp_1ps2, growth_1ps, onset_ps, mean_fwhm_1ps, rel_power`, one row per track |
| `_peakfft.csv` | `track, freq_1ps, mag`, spectrum of each track's mean-subtracted frequency drift |
| `_band.csv` | `time_ps, band_power, total_power, fraction, centroid_1ps, mag_mid, phase_mid`, one row per spectrum update for the `band <f_lo> <f_hi>` window (`mag_mid`/`phase_mid` are read at the band centre) |
| `_spacing.csv` | `track_a, track_b, t, spacing_1ps`, \|f_a - f_b\| of every track pair over their common times |

The cut files are:

| File | Columns |
| --- | --- |
| `_kymograph.csv` | `time_ps` and one column per cut cell, headed by its physical position in micrometres (grid nodes, `-L/2 + k * L/(N-1)`) |
| `_kfft.csv` | `frame, k_1um, mag, phase` |
| `_tfft.csv` | `freq_1ps, x, mag, phase` |
| `_argmax.csv` | `time_ps, position_um`, position of the maximum of the recorded component per frame (`track`) |

The `out <suffix>` keyword of a tracker adds `_<suffix>` to its file names (`psi_p_pp_series.csv`); the default suffix adds nothing. Trackers defined in the GUI are exported like CLI trackers, and the Runstring
window emits them as clauses; only the Overview matrix readouts are transient and
never written.

Trackers are sampled on the output cadence, so they need `--output` to write
anything at all; `--process output never` also disables them.

## `manifest.json`

Written at start-up and refreshed at the end of the run (best-effort; a failure
never fails the run) unless output is disabled. It records:

| Key | Content |
| --- | --- |
| `schema` | `1` |
| `phoenix_version`, `git_commit`, `created` | Build identity and UTC timestamp. |
| `backend`, `device`, `precision` | What actually ran, not what was asked for. |
| `grid` | `N`, `L`, `boundary` per axis, `subgrids`. |
| `iterator`, `execution_mode`, `rng` | Integrator, `sequential`/`fused`, engine and seed. |
| `runstring` | The canonical run string of the resolved configuration. |
| `system` | Name and a hash of the system text. |
| `summary` | Final manifest only: `outcome` (`completed`/`stopped`/`failed`), `t_ps` (reached, end), `dt_ps`, `iterations`, `wall_s` (preparation, steady), `steady` (sim ps, iterations, ms per iteration, ps per s), `memory_mb` (peak device and host) and `matrices` (per matrix: peak, mean, Re and Im range). The GUI Run Summary window shows the same figures (`RunSummary` in `system/run_summary.hpp`). |
| `outputs` | `matrices` (names of the declared `& output` matrices), `scalars` (column names), `analysis` (file names), `history` flag, `matrices_dir`; with zones also `patches` (paths of the [patch files](#refinement-zone-patch-files) relative to the run folder, final manifest only). |
| `zones` | Only with `--zone`: the zone list, `{level, x0, y0, x1, y1}` in base cells. |

pyphoenix reads this file to match a finished run against the argument list it
was launched with. See [pyphoenix](/interfaces/pyphoenix.md).

## Matrices at a chosen time

`--process output [<selection>] at <t>... [exactly]` writes the selected matrices once per
time, named `<name>_at_<t>.<ext>` next to the final dump. Times are in `fs`/`ps`/`ns` or a
share of the run (`50%`). The selection is the words before `at` (`--output psi at 5ps`
writes only `psi`), else the global selection. Without `exactly` the dump is taken at the
first step at or past the time, so `<t>` in the file name is the time actually reached
(for example `12.320000` for a request of 12.3 ps); with `exactly` it is the requested time.
A dump at `0%` or `100%` is dropped when the initial or final dump already writes the same
selection. The GUI's "Save matrices now" calls the same writer with the suffix `_manual`, and
a GUI snapshot's state files are the same format, so either can be compared later with
`--compare` or fed back through an envelope `load`.

## Folder layout of a typical run

```
out/
  psi.npy                    final dump
  initial_psi.npy            t = 0 dump
  scalar.txt
  times.txt
  manifest.json
  analysis/
    psi_center_series.csv
  matrices/
    batch_000/
      psi_1.500000.npy
```

The GUI adds a per-launch subfolder (`run_001`, `run_002`, ...) under the
workspace so successive launches do not overwrite each other; headless runs write
straight into `--path`.

# Why

Frames go into one folder per invocation because a rerun with a different grid or
cadence would otherwise mix incompatible files in one directory, and the reader —
including pyphoenix's `history()` — would have no way to tell them apart. The
folder is chosen by scanning for the next free index rather than by timestamp so
the names stay predictable and sortable.

The ASCII header carries the geometry because a matrix file alone cannot say what
`dx` was, and a post-processing script that assumes `L/N` instead of `L/(N-1)`
gets a subtly wrong axis. Writing it also makes `initial_*` and history frames
self-describing when they are moved out of the run folder.

# Examples

A periodic movie plus a final dump, as NumPy:

```bash
./bin/PHOENIX --system gpscalar --N 256 256 --L 20 20 --time 100 \
  --process output interval every 2ps psi,n --process output final psi type npy --path out
```

A windowed history for a smaller on-disk footprint:

```bash
./bin/PHOENIX --system gptetm --N 512 512 --L 40 40 --time 500 \
  --process output matrices every 5ps zone 100 400 100 400 downsample 2 2 batch scan_a psi_plus \
  --path out
```

Text output at reduced precision, no scalar series:

```bash
./bin/PHOENIX --system gpscalar --time 20 --process output final all type txt precision 6 \
  --process output scalar never --path out
```
