# pyphoenix — drive and evaluate PHOENIX from Python

`pyphoenix` is the Python toolkit that wraps the PHOENIX solver. It does two jobs:

1. **Orchestration** — turn a typed `RunConfig` into a PHOENIX command line, launch it
   (blocking or asynchronously), and run many configs in parallel across GPUs.
2. **Evaluation** — load and physically analyse the solver's output: fields in real and
   k-space, profiles and vortices, spectra, correlations/TWA, linear response, chunked
   histories and ensembles.

The GUI stays interactive; Python owns reproducible batch analysis. Everything here is
derived from the solver's **native** output (its matrices, `analysis/*.csv`, `scalar.txt`
and `.phoenix` projects) rather than re-parsing raw I/O.

---

## 1. Install

From the repository root:

```bash
pip install -e .            # core: numpy, scipy, matplotlib, pandas, xarray, tqdm, rich
pip install -e ".[dev]"     # + pytest, pytest-cov, ruff, build, twine
pip install -e ".[dask]"    # + dask (out-of-core histories / ensembles)
pip install -e ".[notebook]"# + jupyterlab, ipykernel
```

**Prerequisites**

* A built PHOENIX executable (`PHOENIX`, `PHOENIX_GUI`) — build one per the repo
  `README.md`. `pyphoenix` discovers it automatically (`PHOENIX_PATH`, or pass
  `binary=`/`hint_path=` to `Simulation`).
* The Slang compiler (`slangc`) that the binary was built against. It is found beside
  the executable first, then from `PHOENIX_SLANGC`, then `PATH`.
* Python ≥ 3.9. `import pyphoenix` works **without** IPython and without any optional
  extra — rich rendering degrades to plain progress.

---

## 2. Quickstart

```python
import pyphoenix as px

sim = px.Simulation(system="gpscalar", precision="fp32", workspace="runs/demo")

res = sim.run({
    "N": [128, 128], "L": [20, 20], "tmax": 200,
    "system": ["gpscalar", "gamma_c", 0.15, "R", 0.01],
    "envelope": [
        ["initial_state", 1, "add", 5, 5, 0, 0, "both", 1, 0, "gauss+noDivide"],
        ["pump", 100, "add", 4.5, 4.5, 0, 0, "both", 1, "none", "gauss+noDivide+ring"],
    ],
    "output": {"keys": ["psi"], "every": 5, "unit": "ps"},
})

print(res.runstring)              # the exact argv
print(res.duration, "s", res.path)
psi = res.load("wavefunction")    # numpy array (uses the on-disk stem)
```

`dict` configs are accepted everywhere a `RunConfig` is (D-PY-2); every call returns
typed objects. The flow is:

```
Simulation ──run()/start()──▶ RunHandle ──wait()──▶ RunResult
                                                    ├─ .load()/.load_all()  matrices + tables
                                                    ├─ .field()             analysis.Field
                                                    ├─ .history()           analysis.History
                                                    ├─ .analysis            analysis/*.csv view
                                                    ├─ .scalar()            scalar.txt (xarray/dict)
                                                    └─ .project             .phoenix (lazy)
```

`Simulation` holds machine defaults (`system`, `precision`, `backend`, `device`,
`workspace`, `threads`, `jit_cache`, `cli`); `RunConfig` holds the physics and I/O for
one run. `sim.start(...)` returns a `RunHandle` with `.poll()`, `.progress`, `.cancel()`
and `.wait()`. `res.raise_for_status()` raises with the tail of stderr on a non-zero rc.

**Console verbosity.** `Simulation(cli=...)` accepts the toolkit shorthands
(`"auto"` default, `"off"`, `"live"`, `"milestones"`, `"json"`, `"plain"`, `"rich"`,
`"verbose"`, `"debug"`, `"less"`, `"mute"`) and also a raw `--cli` body, e.g.
`cli="loglevel debug"` or `cli="loglevel trace logs 5"` to print per-iteration detail.
The same goes for `RunConfig(cli=...)`; `extra=["--cli", "loglevel", "trace"]` works too.
The bare shorthands are folded to valid binary keywords (`"off"` → `--cli progress off`,
`"verbose"` → `--cli loglevel debug`).

---

## 3. Native PHOENIX features cheat-sheet

Prefer these over re-implementing in NumPy — they run in the solver and land as files
`pyphoenix` can read.

| Feature | CLI (via `RunConfig`) | Produces / how to read |
|---|---|---|
| Output selection & cadence | `output={"keys": ["psi"], "every": 5, "unit": "ps"}`; per-channel `{"history": {"every": 1, "unit": "ps"}}` | controls which matrices/analysis run and how often |
| History frames | `output={"history": {"every": 1, "unit": "ps"}}` + `--historyMatrix zone …` | `<name>_timeoutput/` → `res.history()` |
| Scheduled FFT | `fft={"every": 5, "unit": "ps"}` | the state's synthesized spectrum, e.g. `psi_fft` (gpscalar) or `psi_plus_fft`/`psi_minus_fft` (gptetm) |
| Point tracker | `points=[{"matrix": "psi", "col": 40, "row": 40, "tag": "corner", "fft": True}]` | `analysis/<stem>_{series,spectrum,peaks}.csv` → `res.analysis.point("psi", "corner")` |
| Cut tracker | `cuts=[{"matrix": "psi", "axis": "y", "index": 128, "tag": "wave", "tfft": True, "sfft": True}]` | `_kymograph/_kfft/_tfft.csv` → `res.analysis.cut("psi", "wave")` |
| Matrix stats | `stats=[{"matrix": "psi", "tag": "norm", "component": "abs"}]` | `_stats.csv` → `res.analysis.stats("psi", "norm")` |
| Save a project | `project="full"` / `"config+state"` / `"config-only"`; `project=(path, "full")` | `.phoenix` archive → `res.project` / `px.load_phoenix` |
| Import / resume | `import_project="run.phoenix", resume=True` (or `False` to replay) | `--project import <path> resume|replay` |
| Provenance / benchmark | `benchmark=[...]`, `autotune=True`, `jit=[...]`, `cli="..."` | benchmark + JIT output under `path` |
| Lean sweep output | `px.RunConfig.lean(["psi"])` (default for sweeps) | only requested matrices + `scalar.txt` |

> **Project policy.** By default `pyphoenix` emits **no** `--project` token. A headless run
> on today's binary still auto-writes a full `.phoenix` at the end — pass
> `project=False` to request `--project none` (requires a binary that supports
> it). Until then, sweeps delete the per-run archive
> (`cleanup_project=True`, the default).

---

## 4. Sweeps & parallelism

```python
base = px.RunConfig(system="gpscalar", N=[64, 64], L=[20, 20], tmax=100)

sweep = px.parameter_sweep(
    base,
    {"system.gamma_c": [0.1, 0.15, 0.2], "envelope.pump": [50, 100]},
    workspace="runs/scan",
    resume=True,          # skip configs already in the workspace manifest
    workers=2,
)
result = sweep.result
df     = result.to_dataframe()                 # swept params as columns
ds     = result.ds                             # xarray, swept params as coords
ens    = result.ensemble(name="wavefunction")  # analysis.Ensemble
```

* Grid keys are dotted paths: `system.<param>`, `envelope.<slot>`, or any `RunConfig`
  field (`tmax`, `output.every`, …). A value may be a scalar, list/array, 0-arg callable,
  or a dict applied as a group; `group=True` zips axes instead of taking their product.
* `run_many([cfg1, cfg2, ...])` is the explicit-list variant.
* Execution is a **multiprocessing subprocess pool** — one PHOENIX process per job
  (D-PY-4). Jobs are pinned to devices round-robin via `CUDA_VISIBLE_DEVICES` + `--gpu 0`,
  and share a JIT disk cache (`<workspace>/.jitcache`) so only the first worker compiles.
* `retries`, `max_failures`, `raise_on_error` control failure handling;
  `result.failures`/`result.failed`/`result.cancelled_jobs` report it.

> **Windows / notebooks.** `multiprocessing` uses `spawn`. Run sweeps from a `.py` script
> guarded by `if __name__ == "__main__":`, or keep `WORKERS = 1` in a notebook. Multi-GPU
> scheduling is implemented but has only been exercised on a single GPU.

---

## 5. Analysis cookbook

```python
from pyphoenix.analysis import (Field, radial_profile, winding_number, find_vortices,
                                spatial_psd, radial_psd, temporal_psd, dominant_k,
                                condensate_fraction, mode_decomposition, fit_peaks,
                                g2_zero, twa_moments, quantum_coherence_zeta, g1,
                                linear_response, Ensemble, History)

f = res.field("psi")     # Field: .data, .x, .y, .kx, .ky, .density, .phase
f.k_space().density                    # |ψ(k)|²
r, prof = radial_profile(f)            # area-weighted radial density
m  = winding_number(f, center=(32, 32), radius=6)
vortices = find_vortices(f)            # [(x, y, charge, |ψ|), ...]
kx, ky, P = spatial_psd(f)
f0, P0 = temporal_psd(times, signal)   # PSD of a tracked point/scalar series
```

| Concern | Functions |
|---|---|
| Field / axes | `Field.from_file/from_run/from_matrix`, `.density/.amplitude/.phase`, `.k_space()`, `.crop()`, `.window()`, `.to_xarray()` |
| Profiles | `radial_profile`, `angular_profile`, `phase_unwrap`, `winding_number`, `find_vortices` |
| Spectra | `spatial_psd`, `radial_psd`, `temporal_psd`, `condensate_fraction`, `dominant_k`, `mode_decomposition`, `mode_populations`, `fit_peaks` |
| Correlations / TWA | `g1`, `g2_zero`, `center_disk`, `twa_moments`, `quantum_coherence_zeta` |
| Linear response | `linear_response` (Wiener), `nonhermitian_2x2_eigenvalues` |
| Containers | `History` (chunked/memmap frame series), `Ensemble` (mean/variance/g2/ζ, save/load) |

Only `numpy`/`scipy` are needed to import `pyphoenix.analysis`; `xarray`, `dask` and
`matplotlib` are imported lazily by the helpers that need them.

---

## 6. Output-file reference

**Matrices** (`.txt`, `.npy`, `.ash`). The text form is:

```
# SIZE <cols> <rows> LX <lx> LY <ly> DX <dx> DY <dy> TIME <t> [OSC T0 <t0> FREQ <f> SIGMA <s>] :: PHOENIX_ MATRIX
<real block, row-major>
<imaginary block, row-major — only for complex matrices>
```

`px.read_matrix_meta(path)` returns `(array, MatrixMeta)`; the canonical writer
`px.save_matrix(array, path, dx=…, dy=…, lx=…, ly=…, time=…)` emits this header. The
legacy positional example header (`# SIZE c r xmax xmax dx dx …`) is also accepted.

**`scalar.txt`** — whitespace table with a header row: `index` followed by the tracked
scalar keys (lexicographic, e.g. `t`, `max_plus`, `min_plus`, …). Read with
`res.scalar()` (xarray `Dataset`, or a dict without xarray).

**`times.txt`** — whitespace table of per-iteration timers; read with `px.read_table`.

**`analysis/*.csv`** — one CSV per tracker (comma-delimited). `px.read_analysis(file_or_dir)`
auto-detects the kind from the suffix; a directory returns `{stem: parsed}`:

| Suffix | Columns |
|---|---|
| `_series.csv` | `time_ps, abs, re, im, arg` |
| `_spectrum.csv` | `freq_1ps, mag, phase` |
| `_peaks.csv` | `track, t, freq_1ps, amplitude, fwhm_1ps, q, rel_power` |
| `_kymograph.csv` | `time_ps, x_0 … x_{n-1}` (2-D → `data`) |
| `_kfft.csv` | `frame, k_1um, mag, phase` (reshaped to `(n_frames, n_k)`) |
| `_tfft.csv` | `freq_1ps, x, mag, phase` (reshaped to `(n_freq, n_x)`) |
| `_stats.csv` | `time_ps, max_abs, max_abs2, min_re, max_re, min_im, max_im, mean_abs` |

**Workspace manifest** — `<workspace>/manifest.json` records every finished run
(`config_hash`, runstring, status, duration, tags). `px.Workspace(path)` exposes
`.runs`, `.completed()`, `.find(config)`, `.to_dataframe()`; sweeps use it for `resume`.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `BinaryNotFoundError` | Build PHOENIX, set `PHOENIX_PATH`, or pass `binary=`/`hint_path=` to `Simulation`. |
| Slang / `slangc` not found | Keep `slangc` beside the executable, or set `PHOENIX_SLANGC`. |
| Slow first run | The first invocation JIT-compiles kernels. Clear/point the cache with `PHOENIX_CACHE_DIR` or `Simulation(jit_cache="shared" | "local" | None)`. |
| Unexpected `.phoenix` in each run dir | Today's binary auto-exports a full project at end-of-run; pass `project=False` (needs `--project none` support) or let sweeps delete it (`cleanup_project=True`). |
| Want a specific GPU | `Simulation(device=0)` / `--gpu`, or pin with `CUDA_VISIBLE_DEVICES`. |
| Notebook live output missing | Install `IPython`/`rich`; otherwise progress falls back to plain lines. |
| Need more console detail | `Simulation(cli="debug")` (or `cli="loglevel trace logs 5"`) — full solver logs to stdout; `res.stdout`/`res.stderr` capture it. |
| Example 5 runs long | The reference is 1000², `tmax` 250, `dt` 0.001 (≈250k steps) with a spectral FFT filter every step; use `precision="fp32"`, or shrink `cfg.N`/`cfg.L`/`cfg.tmax` for a quick smoke. |
| `ImportError` for `xarray`/`dask` | Install the base package, or `pip install "pyphoenix[dask]"` for out-of-core paths. |

See `examples/` for complete notebooks.
