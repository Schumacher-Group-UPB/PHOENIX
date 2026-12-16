![banner.png](../../resources/banner.png)

# Unit examples

One small notebook per feature. Each one takes a single flag (or a single,
tightly related group of flags) from `PHOENIX --helpVerbose`, runs it on a grid
small enough to finish in seconds, and plots **everything the solver wrote**:
the matrices, `scalar.txt`, `times.txt`, every CSV in `analysis/`, the
`matrices/<batch>/` history frames and the recorded `manifest.json` identity.

They are the reference for *what a flag does and what it looks like*, not for
research results - for those see [`../reproductions/`](../reproductions/README.md),
and for performance figures [`../benchmark/`](../benchmark/README.md).

```bash
# the authoritative description of every flag used below
./bin/PHOENIX -hv              # all sections, full text
./bin/PHOENIX -hv envelope     # one section
./bin/PHOENIX -hv tmax jit     # flags by name
./bin/PHOENIX -hv gpscalar     # one system's own System section
./bin/PHOENIX -hv --markdown   # the same as a Markdown table
```

## How the notebooks are built

* Every notebook is **restartable**: PHOENIX is launched only if the run
  directory does not already hold a completed run, so re-executing the analysis
  cells never simulates again. Delete `<group>/runs/` (git-ignored) to force a
  fresh run.
* The runs land in `examples/unit/runs/<notebook>/`, never in the notebook's own
  folder.
* A notebook works from its own directory or from the repository root; the
  first cell walks up to the checkout and imports
  [`../shared.py`](../shared.py), the plot-only helper shared with the
  reproduction notebooks (binary discovery, run-once, density/phase/k-space/
  waterfall panels, metadata card).
* Notebooks are committed **with their executed outputs**, so the plots are
  readable on GitHub without running anything. Re-executing one rewrites them.

## Index

The groups follow the sections of `-hv`, so a notebook can be found from the
help text you were reading.

### 01 - System

| Notebook | Flags | What it shows |
|---|---|---|
| [`systems_overview`](01_system/systems_overview.ipynb) | `--system`, `-- Units --` suffixes | the three built-in systems (`nlse2d`, `gpscalar`, `gptetm`) side by side: components, reservoir, and unit-suffixed values such as `--L 1mm` |
| [`custom_system_and_observables`](01_system/custom_system_and_observables.ipynb) | `--system ./file.system`, `-- Observables --` | author your own system file, declare observables, read `analysis/observable_*.csv` (and a `scalar.txt` column) |

### 02 - Grid & geometry

| Notebook | Flags | What it shows |
|---|---|---|
| [`grid_and_boundary`](02_grid/grid_and_boundary.ipynb) | `--N`, `--L`, `--boundary` | resolution and box size at fixed physics; periodic wrapping vs a reflecting `zero` wall vs an `absorber <c>` impedance wall, and what each does to the norm |

### 03 - Time integration

| Notebook | Flags | What it shows |
|---|---|---|
| [`timestep_and_adaptive`](03_time/timestep_and_adaptive.ipynb) | `--time ... [step] [at ... step ...]`, `--solver ... adaptive tol/min/max` | the magic timestep, what a too-large step does, and the adaptive step size chosen over time |
| [`imaginary_time`](03_time/imaginary_time.ipynb) | `--imagTime` | relaxation to the ground state, the convergence of `max|psi|`, and the same state evolving in real time afterwards |

### 04 - Solver & execution

| Notebook | Flags | What it shows |
|---|---|---|
| [`schemes`](04_solver/schemes.ipynb) | `--solver <scheme>` | the fixed and adaptive integrators against a reference solution: accuracy and cost per step |
| [`execution_shapes`](04_solver/execution_shapes.ipynb) | `--solver ... sequential/fused, subgrid, blocksize, tile, batch` | that the launch shape changes speed but not physics, plus the rate of each shape |
| [`autotune`](04_solver/autotune.ipynb) | `--autotune` | the block-size sweep, `autotune.txt`, and pinned vs tuned block size |

### 05 - Hardware & precision

| Notebook | Flags | What it shows |
|---|---|---|
| [`precision`](05_hardware/precision.ipynb) | `--precision` | fp16/fp32/fp64 against an fp64 reference: the error each one makes and what it buys |
| [`backends_and_devices`](05_hardware/backends_and_devices.ipynb) | `--backend`, `--list-devices`, `--capabilities-json`, `--threads`, `--gpu` | the same run on CUDA and Vulkan, the device/capability tables, and how to enumerate them without a run |

### 06 - Randomness & initial state

| Notebook | Flags | What it shows |
|---|---|---|
| [`initial_random`](06_random/initial_random.ipynb) | `--initRandom <amp> [<seed>\|random] [gauss\|uniform\|perlin] [corr <len>]`, `--seed` | uniform vs Gaussian vs correlated initial states, amplitude dependence, correlation length, and seed reproducibility |
| [`stochastic_noise`](06_random/stochastic_noise.ipynb) | `stochastic_amplitude`, `--noise <type> [corr <len>] [engine <name>]` | gaussian vs uniform vs Perlin noise, the correlation length, and Philox vs cuRAND streams |

### 07 - Envelopes

| Notebook | Flags | What it shows |
|---|---|---|
| [`spatial_envelopes`](07_envelopes/spatial_envelopes.ipynb) | `--envelope ... width/pos/exponent/type/charge/momenta`, `load`, `fft_mask`, `--fft` | all nine shapes (gauss/sech/lorentz/disk/parabola/sinc/exp/lattice/cross) and the ring/outerExponent/normalize/local modifiers, charge, momenta, a loaded matrix, and the k-space mask |
| [`temporal_and_behaviors`](07_envelopes/temporal_and_behaviors.ipynb) | `--envelope ... time/behavior/load` | `iexp`/`cos`/`gauss` drives, a loaded `t real imag` table, and every operator (`add`/`subtract`/`multiply`/`divide`/`replace`/`max`/`min`/`average`) plus the `adaptive`/`complex`/`conjugate`/`real`/`imag` modifiers |
| [`moving_and_compute`](07_envelopes/moving_and_compute.ipynb) | `--envelope ... move/compute/cache_after` | linear/orbit/oscillate/rotate/custom movement with the tracked centroid, and cached vs device-computed slots |

### 08 - Output & I/O

| Notebook | Flags | What it shows |
|---|---|---|
| [`output_selection`](08_output/output_selection.ipynb) | `--output`, `every ... exactly`, `never` | what each token writes, globs and `not`, turning an output off with `never`, the independent `gui/points/cuts/stats/history/series` channels, and `exactly` vs landing around the interval |
| [`history_and_formats`](08_output/history_and_formats.ipynb) | `--process output matrices`, `--process output type`, `--process output precision`, `--config` | history zones and subsampling, npy/txt/ash output, text precision, and layered config files |

### 09 - Analysis

| Notebook | Flags | What it shows |
|---|---|---|
| [`trackers_spacetime`](09_analysis/trackers_spacetime.ipynb) | `--trackPoint`, `--trackCut`, `--matrixStats` | a pixel's series, spectrum and tracked peaks; a line cut as a kymograph with `sfft`/`tfft`; the stats table |
| [`topology_and_mode`](09_analysis/topology_and_mode.ipynb) | `--trackTopology`, `--trackMode` | vortex cores, their charges, the winding number, and the projection of a state onto a reference mode |

### 10 - Runtime & modes

| Notebook | Flags | What it shows |
|---|---|---|
| [`cli_and_jit`](10_runtime/cli_and_jit.ipynb) | `--cli`, `-headless`, `--jit` | the console policies, a log file, and `--jit debug kernels` dumping the generated Slang source |
| [`projects`](10_runtime/projects.ipynb) | `--project` | export a finished run, then `resume` and `replay` it: what is restored, what is recomputed, what `none` suppresses |

### 11 - Benchmarking

| Notebook | Flags | What it shows |
|---|---|---|
| [`benchmarking`](11_benchmark/benchmarking.ipynb) | `--runs`, `--harness`, `--benchmark`, `--benchmark kernels` | the four run modes and what each one is allowed to claim: a batch scan, step timing, live per-kernel sampling (and its observer overhead), isolated per-kernel timing |

## Adding a unit example

1. Pick the `-hv` section the flag lives in and add the notebook there.
2. Copy the first cell of an existing notebook (it walks up to the checkout and
   imports `shared.py`) and keep the five-cell shape: *what the flag is* ->
   *run* -> *what landed on disk* -> *plots* -> *what to look for / gotchas*.
3. Keep it small: 48x48 to 128x128, `--time` under ~100 ps, one run (or a
   handful through `U.batch`). If it needs a bespoke initial state, generate it
   with `px.save_matrix` and `load` it - that is itself a feature worth showing.
4. Make every figure read from a file PHOENIX wrote; if you recompute something
   in NumPy for comparison, say so in the title.
