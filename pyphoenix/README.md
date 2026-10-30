# pyphoenix — a thin wrapper around PHOENIX

`pyphoenix` does **not** build runstrings from a configuration object.  You
pass the same list of arguments you would type in a terminal:

```python
import pyphoenix as px

run = px.run([
    "--system", "gpscalar", "gamma_c", 0.15, "R", 0.01,
    "--N", 128, 128, "--L", 20, 20,
    "--tmax", 500, "--tstep", 0.01,
    "--initRandom", 0.1, "random",
    "--output", "every", 5, "ps", "psi", "scalar",
], path="results")
```

The wrapper adds only three conveniences:

* it finds the PHOENIX executable,
* it forces `--output type npy` (and can inject `--path`),
* it reads the resulting matrices, tables and tracker CSVs.

> **NumPy output cannot be changed through pyphoenix.** `px.run()`/`px.run_batch()`
> always append `--output type npy` and delete every legacy `--outputFileType`/`--of`
> token you pass, so the matrices on disk are always `.npy`. This is a hard rule
> of the wrapper, not a default. To write legacy `.txt` or PHOENIX `.ash`
> matrices, launch the `PHOENIX` binary directly (e.g. `subprocess.run([...])`)
> instead of using pyphoenix.

Launching and reading are **separate**.  `px.run()` returns a launch record
(`Run`) that says what was started and where; it has no loader methods.  The
data is found again with `px.results()`:

```python
runs = px.results("results")      # scans what is on disk; nothing is simulated
psi = runs.latest().load("psi")
```

That split is what makes a notebook restartable: re-executing the analysis
cells after a kernel restart reads the existing run instead of launching it
again, and a launch that is already on disk can be inspected without knowing
how it was started.

## Install

```bash
pip install .
```

A built PHOENIX executable is required.  `pyphoenix` searches:

1. an explicit `path=` / `binary=`,
2. the current working directory and `./bin`,
3. `directory=...` and its `bin` subdirectory,
4. `PHOENIX_PATH` (a file or a directory).

```python
binary = px.find_binary(directory="D:/PHOENIX/bin")
```

## Single runs

```python
run = px.run(args, binary=binary, cwd=example_dir, path="results", quiet=False)
run.check()                 # raises PhoenixError on a non-zero exit code
run.path                    # absolute output directory
run.returncode, run.stdout
```

`run()` writes a small launch sidecar next to the outputs
(`results/pyphoenix.json`: the argv as typed, the resolved command, the binary,
cwd, timestamps and the exit code; disable it with `record=False`).  PHOENIX
itself writes `results/manifest.json` with the resolved identity, the outputs it
produced and a canonical `runstring`.

## Reading results

```python
runs = px.results("results")     # single run dir, a --runs root, or a whole tree
runs.summary()                   # table: identity + the arguments that differ
print(runs)                      # Results(45 run(s) in '.../runs', latest='scan_044')

result = runs.latest()           # Result (most recently finished)
result = runs.first()
result = runs.one()              # the only run; raises when ambiguous
result.summary()                 # one-run detail: grid, outputs, shapes, argv
```

A `Result` has the loading API:

```python
result.path                     # absolute run directory
result.name                     # directory name
result.status                   # complete | incomplete | failed | unknown
result.complete, result.skipped
result.system, result.precision, result.backend, result.device, result.seed
result.created, result.duration
result.manifest                 # PHOENIX manifest.json as a dict
result.args                     # what you typed (as recorded)
result.config                   # effective config: {key: [raw values]}

result.load("psi")              # numpy array (.npy / .ash / legacy .txt)
result.load("psi_fft")
result.load_all()               # {stem: array} for every top-level matrix
result.load_table("scalar.txt") # {column: ndarray}
result.load_analysis("psi_corner_spectrum.csv")
result.load_analysis()          # every CSV in analysis/
result.matrices()               # matrix files (scalar.txt/times.txt excluded)
result.history("psi")           # frames from --historyMatrix, time order
result.history_times("psi")
result.history_batches()        # batch names, e.g. ["batch_000", "batch_001"]
result.history("psi", batch="batch_001")
```

`args` is **what you typed**; `config` is the **effective** configuration.  The
argv is the base, and PHOENIX's canonical `runstring` fills in what it resolved
for keys the argv does not mention — the expanded system defaults and the
resolved `N`, `L`, `tmax` and `boundary`, even when you never typed them.  An
argv key is never overwritten by the runstring.

History frames are written to `<run>/matrices/<batch>/`, one batch per solver
invocation.  `history_files()`/`history()`/`history_times()` read every batch in
sorted order (within a batch, in time order), and `history_batches()` lists the
batch names; pass `batch="batch_001"` to read one invocation.  Runs written before the
move are still read from the legacy `<run>/timeoutput/` directory (reported as
the batch `timeoutput`) or an old `--outputName`-prefixed
`<run>/<name>_timeoutput/`.

### Selecting a run

`Results` is immutable: every filter returns a new `Results`, and an integer
index returns one `Result`.

```python
runs.get()                                 # everything
runs.get(3) / runs[3]                      # one Result by position (negative ok)
runs.get(slice(10, 15))                    # Results
runs.get(r"scan_0(1|2)\d")                 # regex on the directory name/path
runs.get(["g_c", "1.0"])                   # runs launched with g_c = 1.0
runs.get([("g_c", "1.0"), ("--N", "256")]) # all pairs must match (AND)
runs.get(g_c=1.0, precision="fp32")        # keyword sugar
runs.get(lambda r: r.complete and r.seed == 0)
runs.get(["g_c", "1.0"]).latest()
runs.closest(g_c=1.03)                     # numeric nearest match
runs.tail(5)                               # last five in scan order
runs.to_dicts()                            # list of flat dicts
runs.to_dataframe()                        # pandas (optional, clear error if absent)
```

How a config query is matched:

* `config` is not a schema: keys keep their spelling (`"--tmax"` or `"tmax"`
  both work) and values keep their text.  A bare `<name> <value>` pair after
  `--system` is matched like a flag.
* Numbers compare by value, so `1`, `1.0` and `0.30000000000000004` vs `0.3`
  match.  Everything else compares case-insensitively.
* A scalar flag repeated on the command line is last-wins (the solver's own
  precedence); a structured flag such as `--envelope` matches any of its values.
* Keys that are in neither the argv nor the expanded runstring fall back to the
  run metadata recorded by PHOENIX: `system`, `precision`, `backend`, `device`,
  `seed`, `iterator`, `N`, `L`, `boundary`, plus `name`, `path`, `status`,
  `skipped`.  Boundary specs are normalised per axis, so
  `["absorber 0.5", "zero"]` and `["absorber", "0.5", "zero"]` both match
  `boundary="zero"` and `boundary="absorber 0.5"`.
* The argv comes from the pyphoenix sidecar when present, then the batch spec,
  then the `runstring` in PHOENIX's manifest (so CLI- and GUI-launched runs are
  searchable too).  A run with no recorded argv can still be matched by metadata.

`status` is inferred from what was written: `complete` (the manifest was
refreshed with outputs, or the outputs exist), `incomplete` (the run died before
its final manifest write), `failed` (a non-zero accepted exit code) or
`unknown` (only a launch sidecar exists).

## Batches

Use PHOENIX's own `--runs` mode.  All runs execute sequentially in one process
and share the JIT cache:

```python
batch = px.run_batch(
    [args_a, args_b, args_c],
    root="runs", name="scan", binary=binary, cwd=example_dir,
    skip_existing=True,
)
batch.root, batch.name
batch.executed, batch.skipped

runs = px.results(batch.root)
for result in runs:
    psi = result.load("psi")
```

Each run is written to `runs/scan_000`, `runs/scan_001`, …  The generated spec
file is kept as `runs/scan.spec.txt`; PHOENIX writes a batch index
`runs/scan.manifest.json` (per-run status, return code, timing and runstring).
Spec lines are quoted exactly like PHOENIX's own runstrings: an argument may
contain spaces, `#`, single or double quotes, and `\` (a Windows path reads back
unchanged).  Only a literal newline is refused — a spec file is line-based, so
there is no way to represent it.

`run_batch` prints a progress line as PHOENIX starts each run, even with
`quiet=True` (which only silences PHOENIX's own output), followed by a summary:

```
pyphoenix: batch scan - 75 run(s) -> D:\...\runs
pyphoenix: [ 1/75] mc_000
pyphoenix: [ 2/75] mc_001  elapsed 31s, eta 38m14s
...
pyphoenix: batch finished in 39m02s - 73 executed, 2 skipped, exit 0
```

Pass `progress=False` to switch it off.

With `skip_existing=True` a line is not executed when the previous spec line at
the same index is identical and its directory already holds a finished run.
Indices stay aligned with the input list (PHOENIX is told to skip them), so a
resumed batch keeps the same directory names; `batch[0].skipped` says which
entries were reused.

Re-running into an existing directory overwrites the files PHOENIX writes, but
files from an older configuration (a different grid, time window or output
selection) can remain — history frames in particular are never deleted by the
solver. Pass `clean=True` to remove each *executed* run directory before
launching it; runs skipped by `skip_existing` are left untouched. The same
option exists on `run(..., clean=True)` for a single run.

History frames from successive runs land in separate directories
(`runs/scan_000/matrices/000/`, `.../001/`, …) instead of piling up in one
folder, so a stale `clean` is no longer needed just to tell two invocations
apart. `result.history_batches()` lists them.

## Matrices in and out

PHOENIX reads and writes row-major `float64` / `complex128` NumPy arrays with
shape `(N_r, N_c)` — height (y) first, width (x) second.

```python
px.save_matrix(potential, "potential.npy")   # array -> file PHOENIX can load
psi = px.load_matrix("results/psi.npy")      # .npy / .ash / legacy .txt
```

`save_matrix` only writes `.npy`; pyphoenix mode is NumPy-only (see the note at
the top — the launch flag cannot be overridden).  `load_matrix` still accepts
old `.txt` and `.ash` results.

## What is deliberately absent

No `RunConfig`, no dict configs, no sweep scheduler, no physics/analysis
library, and no reading of the old pyphoenix workspace manifests.  A run is
just argv, and the solver owns the physics and its native `--trackPoint` /
`--trackCut` / `--matrixStats` / `--fft` / `--historyMatrix` instrumentation.
`Results` only groups what is already on disk.
