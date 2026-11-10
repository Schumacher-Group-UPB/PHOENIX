---
type: Reference
title: Output files
description: The grid convention, the --output phases, the matrices/<batch>/ layout, and every file a run writes.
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
| `--output initial [keys] [type T] [precision N]` | One dump at `t = 0`: state components as `initial_<name>.<ext>`, allocated envelope inputs under their own name. On by default. |
| `--output final [keys] [type T] [precision N]` | One dump at the end, named `<name>.<ext>`. On by default. |
| `--output interval [every <X>] [keys]` | A full-matrix movie into `matrices/<batch>/series/<name>_<t>.<ext>`. Off unless named. |
| `--output matrices [every <X>] [zone ...] [downsample nx [ny]] [time <t>] [end <t>] [batch <name>] [keys]` | History frames into `matrices/<batch>/<name>_<t>.<ext>`. Off unless named. |
| `--output <selection>` | Which matrices the phases write, plus the global measurement cadence. |
| `--output type <npy\|ash\|txt>`, `--output precision <n>` | Run-wide format and text precision. |
| `--output gui\|points\|cuts\|stats\|history\|series [every <X>]` | Measurement cadences only. `history` clocks `matrices`, `series` clocks `interval`. |

Rules that are easy to get wrong:

- An explicit key list **replaces** the default, so `--output final psi` writes
  only `psi`, and `--output mat` drops `scalar.txt`.
- A list starting with `not` subtracts from the inherited selection:
  `--output not fft*`, `--output final not pump`.
- A cadence on a bare selection (`--output psi,fft every 5ps`) sets the global
  measurement cadence and the initial/final selection; it does **not** write a
  movie. Use `--output interval every 5ps psi,fft` for that.
- A `type`/`precision` after a WHAT overrides the global setting for that clause:
  `--output final psi,fft type npy precision 10`.
- `--output every 5ps all` is a syntax error; the WHAT must come first.
- `never` switches off whatever precedes it and must be the last token of its
  clause. `--output never` writes no files at all — no matrices, no scalar series,
  no `times.txt`, no `manifest.json` — and cannot be undone by a later clause.
  `mat never` leaves only the scalar series, `scalar never` leaves only the
  matrices, `<phase> never` removes that phase, `<channel> never` silences
  that channel.
- `--historyMatrix` is the deprecated spelling of `--output matrices`.
- A cadence without `exactly` is a magnitude plus unit in one token (`5ps`,
  `10it`, `0.5walltime`). Time units mean simulation time; `walltime` means
  seconds of wall clock. A phase without `every` uses `t_max/50 ps` with
  `exactly`.

## `matrices/<batch>/`

History and series frames are grouped per solver invocation:

```
<path>/
  matrices/
    batch_000/
      psi_1.500000.npy        history frame (--output matrices)
      n_1.500000.npy
      series/
        psi_0.500000.npy      movie frame (--output interval)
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

MATLAB `.mat` is deliberately not supported. `--output type` selects the matrix
format; `.txt` also carries the geometry in its header (`LX ... LY ... DX ... DY
... TIME ...`). Without an explicit `--output type`, the default is `txt` for a
one-shot run and `ash` when the run writes history frames (`--output matrices` /
`--historyMatrix`) or sets a global `--output ... every` cadence
(`FileHandler::resolveDefaultFiletype`). The `--output interval` phase on its own
does not change the default.

Per-frame suffixes use the simulation time with six decimals
(`std::to_string` on the double), so a frame at `t = 1.5` is `psi_1.500000.npy`.

An FFT spectrum written to disk is **shifted**: DC is at the centre of the array,
matching the FFT-space header (`LX -1 ...`) and every display. The in-memory
buffer stays in native FFT order. The FFT child slot (`psi_fft`, ...) is written
only while a transform is scheduled.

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
| `--trackPoint <m> <col> <row> tagname <label>` | `_series.csv`; with `fft` also `_spectrum.csv` and `_peaks.csv` |
| `--trackCut <m> <axis> <index> tagname <label>` | `_kymograph.csv`; with `sfft` `_kfft.csv`; with `tfft` `_tfft.csv` |
| `--matrixStats <m> tagname <label>` | `_stats.csv` |
| `--trackTopology <m> tagname <label>` | `_topology.csv` and `_vortices.csv` |
| `--trackMode <m> reference <file> tagname <label>` | `_mode.csv` |
| Observable with `& key analysis` | `observable_<name>.csv` |

Trackers are sampled on the output cadence, so they need `--output` to write
anything at all; `--output never` also disables them.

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
| `outputs` | `matrices` (names of the declared `& output` matrices), `scalars` (column names), `analysis` (file names), `history` flag, `matrices_dir`. |

pyphoenix reads this file to match a finished run against the argument list it
was launched with. See [pyphoenix](/interfaces/pyphoenix.md).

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
  --output interval every 2ps psi,n --output final psi type npy --path out
```

A windowed history for a smaller on-disk footprint:

```bash
./bin/PHOENIX --system gptetm --N 512 512 --L 40 40 --time 500 \
  --output matrices every 5ps zone 100 400 100 400 downsample 2 2 batch scan_a psi_plus \
  --path out
```

Text output at reduced precision, no scalar series:

```bash
./bin/PHOENIX --system gpscalar --time 20 --output final all type txt precision 6 \
  --output scalar never --path out
```
