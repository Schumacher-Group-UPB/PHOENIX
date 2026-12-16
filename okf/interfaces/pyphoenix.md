---
type: Reference
title: pyphoenix
description: The Python wrapper that launches PHOENIX and reads its results.
resource: pyphoenix/README.md
tags: [python, api, interface]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

`pyphoenix` is a thin launcher. It does not build run strings from a
configuration object: you pass the argument list you would type in a terminal. It
adds three things — it finds the executable, it forces NumPy matrix output (and
can inject `--path`), and it reads the resulting matrices, tables and tracker
CSVs back as NumPy arrays.

Launching and reading are deliberately separate calls, so a notebook can be
re-executed after a kernel restart and read the existing results instead of
simulating again.

# How

## Install

```bash
pip install .
```

from the repository root. Package metadata: `pyphoenix` 0.8.1, Python ≥ 3.9,
`numpy ≥ 1.23`; extras `examples` (matplotlib, scipy), `notebook` (jupyterlab,
ipykernel) and `dev` (pytest, ruff, build, twine). A built PHOENIX executable is
required separately — the package does not ship one.

Releases also publish the package on its own (`pyphoenix-<version>-src.zip`,
`.tar.gz`, `.whl`), so a clone is not required.

## Finding the executable

```python
import pyphoenix as px
binary = px.find_binary(directory="D:/PHOENIX/bin")
```

Search order: an explicit `path=`/`binary=`, then the current directory and
`./bin`, then `directory=` and its `bin` subdirectory, then `PHOENIX_PATH` (a file
or a directory). `BinaryNotFoundError` is raised when nothing is found.

## Containers

When no executable is found - or when a container is asked for explicitly -
`px.run` runs the solver from an image instead of a process on this machine.

```python
run = px.run(["--system", "gpscalar", "--N", 256, 256, "--time", 10],
             path="results", runtime="docker", image="phoenix:vulkan")
```

`run(..., runtime="auto", image=None, pull=False)` extends the signature above:

| Argument | Meaning |
| --- | --- |
| `runtime` | `auto` (default): local executable if one is found, otherwise a container image; `native`: executable only; `docker`: container only |
| `image` | Image reference used verbatim, e.g. a locally built `phoenix:vulkan`; replaces the registry default |
| `pull` | Pull the image when it is missing instead of raising |

A local executable always wins under `runtime="auto"`, whatever image is present.
Batch mode (`px.run_batch`) is native only.

`PHOENIX_RUNTIME`, `PHOENIX_IMAGE`, `PHOENIX_IMAGE_REPOSITORY`,
`PHOENIX_IMAGE_TAG` and `PHOENIX_CUDA_LANE` override the same choices from the
environment. The default lanes are `ghcr.io/davidsteinmeyer/phoenix_new:latest-vulkan`
and `:latest-cuda13.3`; a version tag substitutes for `latest`.

| Call | Returns |
| --- | --- |
| `px.probe(reference, refresh=False)` | `Capabilities` for that image on this host: `devices`, `gpu_devices`, `software_only`, `describe()` |
| `px.image_reference(variant, tag=None, repository=None)` | The reference a lane resolves to |
| `px.pull(reference)` | Pulls and returns the digest |

`px.probe` runs the image's own `--list-devices json`, which starts the binary and
exits without compiling, and caches the answer per image digest under
`~/.cache/pyphoenix/containers/`. `px.probe("phoenix:vulkan").software_only` is
therefore `True` on a host whose only device is lavapipe.

The workspace is bind-mounted and becomes the container's working directory: on
POSIX hosts at its own absolute path, on Windows at `/work` with `--path`
rewritten. `pyphoenix.json` then records `runtime`, `image`, `image_digest` and
the rewritten argv. [Container](/build/container.md) documents the lanes,
`pyphoenix doctor`, `pyphoenix images` and which host can reach which device.

## Launching

```python
run = px.run([
    "-headless", "--system", "gpscalar", "--N", 256, 256, "--L", 20, 20,
    "--time", 500, "--process", "output", "psi,scalar", "every", "5ps",
], path="results")
```

`run(args, *, binary=None, directory=None, cwd=None, path=None, quiet=False,
check=True, env=None, record=True, clean=False, gui=False)` appends:

- `-headless` when it is missing (so a printed run string behaves like the
  notebook run);
- `--path <path>` when `path=` is given, after removing any `--path` in `args`;
- `--process output type npy` **always**, after removing any `--outputFileType` / `--of`.

`gui=True` is the opposite: every render-disabling switch is removed and `-start`
is added, so the run opens the GUI and starts stepping immediately.

Helpers, useful for logging or for handing a job to a scheduler:

| Call | Returns |
| --- | --- |
| `px.prepare(args, path=..., gui=False)` | The exact argument list `run` would launch, without launching. |
| `px.runstring(args, binary=..., path=...)` | A copy-pasteable shell command (Windows `list2cmdline`, POSIX `shlex`). |

`run()` returns a `Run` with `path`, `command`, `args`, `returncode`, `stdout`,
`ok` and `check()` (raises `PhoenixError` on a non-zero exit). With
`record=True` it also writes `results/pyphoenix.json` — the argv as typed, the
resolved command, the binary, the cwd, timestamps and the exit code. `clean=True`
removes the output directory before launching.

### Output is NumPy only

`px.run()` / `px.run_batch()` always append `--process output type npy` and delete every
legacy `--outputFileType`/`--of` token you pass. This is a hard rule, not a
default: to write `.txt` or `.ash` matrices, launch the binary directly. Reading
still understands `.txt` and `.ash`, so older results remain loadable.

## Batches

```python
batch = px.run_batch([args_a, args_b, args_c], root="runs", name="scan",
                     skip_existing=True)
for result in px.results(batch.root):
    psi = result.load("psi")
```

`run_batch(runs, *, binary, directory, root="runs", name="run",
continue_on_error=False, skip_existing=False, clean=False, cwd=None, quiet=False,
progress=True, check=True, env=None, record=True, gui=False)` drives PHOENIX's own
`--runs` mode: all runs execute sequentially in **one** process and share the JIT
cache. Each run gets `runs/scan_000`, `runs/scan_001`, ...; the generated spec is
kept as `runs/scan.spec.txt`, and PHOENIX writes a batch index
`runs/scan.manifest.json` with per-run status, return code, timing and run string.
`Batch` exposes `root`, `name`, `runs`, `executed`, `skipped`, `ok`, `check()`.

Spec lines are quote-aware, so an argument may contain spaces, `#`, quotes and
backslashes (a Windows path reads back unchanged); only a literal newline is
refused. `skip_existing=True` does not execute a line whose previous entry at the
same index is identical and already finished, so a resumed batch keeps the same
directory names. `progress=False` silences the per-run progress lines.

## Reading

```python
runs   = px.results("results")     # single run dir, a --runs root, or a tree
runs.summary()                     # table: identity + the arguments that differ
result = runs.latest()
psi    = result.load("psi")                 # (N_r, N_c) complex array
scalar = result.load_table("scalar.txt")    # {column: ndarray}
stats  = result.load_analysis("psi_center_series.csv")
frames = result.history("psi")              # frames from matrices/<batch>/
```

`Result` properties: `path`, `name`, `status`, `complete`, `skipped`, `system`,
`precision`, `backend`, `device`, `seed`, `created`, `duration`, `manifest`
(the raw `manifest.json`), `args` (what you typed) and `config` (the **effective**
configuration — the argv plus the canonical run string, which fills in the
resolved system defaults, geometry and boundary).

Loading: `load(name)` (a stem, a full name, or a glob), `load_all(pattern="*")`,
`load_table(name="scalar.txt")`, `load_analysis(name=None)` (one CSV, or every CSV
in `analysis/`), `matrices(pattern="*")` (matrix files, tables excluded),
`history(matrix)`, `history_times(matrix)`, `history_files(...)`,
`history_batches()` and `history(matrix, batch="batch_001")`.

`Results` is immutable: every filter returns a new `Results`, and an integer
index returns one `Result`.

```python
runs.get()                                 # everything
runs[3]                                    # one Result by position
runs.get(slice(10, 15))                    # Results
runs.get(r"scan_0(1|2)\d")                 # regex on directory name/path
runs.get(["g_c", "1.0"])                   # runs launched with g_c = 1.0
runs.get(g_c=1.0, precision="fp32")        # keyword sugar
runs.get(lambda r: r.complete and r.seed == 0)
runs.closest(g_c=1.03)                     # numeric nearest match
runs.tail(5)
runs.to_dicts()                            # list of flat dicts
runs.to_dataframe()                        # pandas, optional
```

Config matching compares numbers by value (`1`, `1.0` and `0.30000000000000004`
vs `0.3` match) and everything else case-insensitively; a scalar flag repeated on
the command line is last-wins, a structured flag such as `--envelope` matches any
of its values. Keys absent from both the argv and the run string fall back to the
run metadata: `system`, `precision`, `backend`, `device`, `seed`, `iterator`, `N`,
`L`, `boundary`, plus `name`, `path`, `status`, `skipped`.

`status` is inferred from what was written: `complete` (the manifest was
refreshed with outputs, or the outputs exist), `incomplete` (the run died before
its final manifest write), `failed` (a non-zero accepted exit code) or `unknown`
(only a launch sidecar exists).

## Matrices in and out

```python
px.save_matrix(potential, "potential.npy")   # array -> file PHOENIX can read
psi = px.load_matrix("results/psi.npy")      # .npy / .ash / legacy .txt
```

```python
patches = px.load_patches("results/psi.patches.npz")   # zones of a run with --zone
patches.t, patches.level(2)[0].data                    # time, core of the first x4 zone
field = patches.sample(x, y)                           # finest patch value on a plotting grid, NaN outside
```

`load_patches` reads the patch file of a zoned run (`.npz`, or `.patches.txt` from a direct text run) as a `Patches` object: `t` and a tuple of `Patch` entries
(`level`, `zone`, `factor`, `base_rect`, `cell_origin`, `x_origin`/`y_origin`, `dx`/`dy`, `data` of shape `(h, w)`, coordinates `x`, `y`). `sample( x, y )` composes the patches onto
the physical grid `x` (columns) by `y` (rows), taking the nearest cell of the finest patch that contains each point. The layout is in
[output files](/usage/output-files.md#refinement-zone-patch-files).

`save_matrix` writes `.npy` only. `load_matrix` accepts all three containers, and
`MATRIX_SUFFIXES` lists them. Files are row-major `float64` / `complex128` with
shape `(N_r, N_c)`; see [output files](/usage/output-files.md) for the format
definitions and the grid convention.

# Why

There is no configuration object, no sweep scheduler and no analysis library by
design. A run is an argument list, and the solver owns the physics and its native
`--trackPoint` / `--trackCut` / `--matrixStats` / `--trackTopology` /
`--trackMode` instrumentation. A wrapper that mirrored the option set would have
to be updated in lockstep with the binary and would still lag behind it.

Forcing `--process output type npy` has the same motivation: one reader, one format, no
per-run format matrix. Anything that needs another on-disk format is a rare case
and can call the binary directly.

# Examples

A restartable notebook cell pair:

```python
import pyphoenix as px

px.run([
    "--system", "gpscalar", "gamma_c", 0.15,
    "--envelope", "initial_state", 0.1, "add", "width", 70, 70, "type", "gauss",
    "--N", 400, 400, "--L", 40, 40, "--time", 1000,
    "--process", "output", "psi,scalar", "every", "5ps",
], path="results")
```

```python
runs = px.results("results")          # nothing is simulated here
run  = runs.latest()
print(run.summary())
psi  = run.load("psi")
t    = run.load_table("scalar.txt")["t"]
```

A parameter scan, filtered afterwards:

```python
configs = [
    ["--system", "gpscalar", "g_c", g, "--N", 128, 128, "--L", 20, 20, "--time", 200]
    for g in (1e-6, 2e-6, 3e-6)
]
batch = px.run_batch(configs, root="runs", name="gc")
strong = px.results(batch.root).get(g_c=3e-6).latest().load("psi")
```

## Source layout

The public API is `pyphoenix/__init__.py`; the rest of the package is split by concern, and every underscore module is private.

| Module | Holds |
|---|---|
| `runner.py` | `run()`, `run_batch()`, `prepare()`, `runstring()`; native/container planning and the shared launch path (`_plan_run`, `_launch_recorded`) |
| `_records.py` | `Run`, `Batch`, `PhoenixError` (re-exported by `runner`) |
| `_argv.py` | Argument preparation (`--process output type npy`, `-headless`, `--path`) and path resolution |
| `_batch.py` | Batch helpers: spec-line validation, skip detection, `gui=` normalisation, `[k/N]` banner parsing, console output |
| `_sidecar.py` | The `pyphoenix.json` launch sidecar |
| `_spec.py` | The spec-line format shared by writer and reader (`quote_token`/`join_tokens` mirror `CLIO::quoteArg`, `split_args` mirrors `CLIO::tokenizeConfigLine`) and the argv-to-config helpers |
| `_scan.py` | Run-directory discovery, `is_complete`, batch index and spec files |
| `_result.py` | `Result`: one run directory, its loaders and summary |
| `results.py` | `Results` (the immutable collection), query matching and `results()` |
