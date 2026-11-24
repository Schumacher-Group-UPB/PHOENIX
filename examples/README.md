![banner.png](../resources/banner.png)


# Examples

This folder holds three kinds of examples. They share one setup (a built
`PHOENIX` executable plus `pyphoenix`) but answer different questions:

| Track | Question it answers | Start here |
|---|---|---|
| [`unit/`](unit/README.md) | *What does this feature do, and what does it look like?* One small notebook per feature, driving the flag from the reference and plotting everything it produced. | [`unit/README.md`](unit/README.md) |
| [`reproductions/`](reproductions/README.md) | *How do I reproduce the figures of a published result?* The full research notebooks (corner states, exceptional points, vortices, Monte Carlo, linear response, imprinted orbits, spinor exciton vortices). | [`reproductions/README.md`](reproductions/README.md) |
| [`benchmark/`](benchmark/README.md) | *How fast is this machine, and what do the paper's performance figures look like here?* Figs. 4 and 5 of the PHOENIX paper via `--harness` and `--benchmark kernels`. | [`benchmark/README.md`](benchmark/README.md) |

## Running the notebooks

The notebooks drive PHOENIX through **`pyphoenix`**, which is only a thin
launcher around the solver:

```python
import pyphoenix as px

px.run([
    "--system", "gpscalar", ...,
    "--trackPoint", "psi", 100, 50, "tagname", "corner", "fft",
], path="results")

runs = px.results("results")     # scan the output directory, no re-run
runs.summary()
psi = runs.latest().load("psi")
```

* Install the wrapper from the repository root with `pip install .`.  The
  examples also add the repository root to `sys.path`, so they work from a
  checkout without installing.
* A built `PHOENIX` / `PHOENIX_GUI` executable is required.  The notebooks call
  `px.find_binary(directory="<repo>/bin")`; set `PHOENIX_PATH` if your binary
  lives elsewhere.
* Run a notebook from its own directory (e.g. `examples/unit/03_time/`) or from
  the repository root.
* Each run writes under `<example>/runs/` or `<example>/results*/` (git-ignored).
  Launching and reading are separate calls, so after a kernel restart the
  analysis cells load the existing results instead of simulating again.
  History frames are grouped per solver invocation in `matrices/<batch>/`
  (`batch_000`, `batch_001`, ...), and the periodic `--process output interval` matrix
  series lands in `matrices/<batch>/series/`.
* pyphoenix always requests NumPy output (`--process output type npy`), so matrices
  are loaded with `result.load("psi")` and generated input matrices are written
  with `px.save_matrix(array, "potential.npy")`.
* pyphoenix launches headless by default: `-headless` is appended when missing.
  Pass `gui=True` (`px.run(..., gui=True)`, `px.run_batch(..., gui=True)` or a
  list of indices) to watch runs in the SFML GUI; use `PHOENIX_GUI` for that.

The reproduction notebooks start with a **global settings cell** built from
[`shared.py`](shared.py): ipywidgets checkboxes for quick/full mode, GUI
visualization (`--runs ... gui`, or selected run indices), runstring printing
and export, and cache reuse.  The cell right after it re-applies the widgets
after a change.  Without `ipywidgets` the same cell prints the defaults instead.
Enabling "Export runstrings" writes a copy-pasteable `runstrings.txt` beside the
notebook (git-ignored).

The notebooks deliberately use PHOENIX's native instrumentation instead of
reimplementing it in NumPy. Per-notebook coverage:

| Track | Native features exercised |
|---|---|
| `unit/` | the whole command line, one feature per notebook - see the [index](unit/README.md) |
| `reproductions/example_1` | `--matrixStats`, `--trackMode`, `--runs` curvature/depth campaign |
| `reproductions/example_2` | `--trackCut ... tfft`, `--matrixStats`, `--runs` batch scan |
| `reproductions/example_3` | `--fft`, `--trackTopology`, `--matrixStats`, `--runs` batch scan |
| `reproductions/example_4` | `--fft`, `--matrixStats`, `--process output matrices`, `--runs` batch campaign |
| `reproductions/example_5` | `--fft` mask, `--process output matrices` central strip, `--runs` probes |
| `reproductions/example_6` | `--trackTopology` core tracks, `--process output matrices` orbit window, `--runs` scans and ensembles |
| `reproductions/example_7` | custom four-component `.system`, `--imagTime` + `mu_shift`, `--matrixStats`, `--trackTopology` winding |
| `benchmark/` | `--harness` step timing, `--benchmark kernels` isolated kernel timing |

## Reproductions

Full research notebooks, one per published result:

1. [Example 1: Topological Edge States in Curved Zigzag Superlattices](reproductions/example_1/README.md)  
   Band structures, edge states and curvature/depth existence maps of a two-sublattice
   zigzag polariton lattice, plus the nonlinear regime driven by a homogeneous pump.

2. [Example 2: Algorithm-Assisted Localization of Exceptional Points](reproductions/example_2/README.md)  
   Demonstrates the localization of exceptional points in reservoir-coupled polariton condensates using numerical optimization.

3. [Example 3: Localized Vortices in Spinor Polariton Condensates](reproductions/example_3/README.md)  
   Investigates the formation and classification of vortex states with spin-orbit coupling in spinor polariton condensates.

4. [Example 4: Phase-Space Sampling and Quantum-State Tomography](reproductions/example_4/README.md)  
   Analyzes quantum coherence and statistical properties of polariton condensates using Monte Carlo simulations.

Selected further applications:

5. [Exceptional rings in nonlinear non-Hermitian planar optical microcavities](reproductions/example_5/README.md) [![arXiv](https://img.shields.io/badge/arXiv-2507.07099-b31b1b.svg)](https://arxiv.org/abs/2507.07099)  
   Analyzes linear response of spin-orbit coupled microresonators with circular dichroism.
   The Python notebook is [`reproductions/example_5/example.ipynb`](reproductions/example_5/example.ipynb); the original
   MATLAB script is kept alongside it as `reproductions/example_5/example.m`.

6. [Dynamics of Phase Defects Trapped in Optically Imprinted Orbits in Dissipative Binary Polariton Condensates](reproductions/example_6/README.md) [![arXiv](https://img.shields.io/badge/arXiv-2112.09415-b31b1b.svg)](https://arxiv.org/abs/2112.09415)  
   Traces Magnus-force driven vortex circulation, frozen dark solutions and the snake
   instability in ring lattices imprinted by a radially modulated pump, including the
   collective motion of vortex constellations. The Python notebook is
   [`reproductions/example_6/example.ipynb`](reproductions/example_6/example.ipynb).

7. [Vortices in Spinor Cold Exciton Condensates with Spin-Orbit Interaction](reproductions/example_7/README.md) [![arXiv](https://img.shields.io/badge/arXiv-1310.0877-b31b1b.svg)](https://arxiv.org/abs/1310.0877)  
   Ground-state vortices in a four-component indirect-exciton condensate: half
   vortices, warped vortices, a half-depleted solution and the Rashba-Dresselhaus
   stripe phase. The Python notebook is
   [`reproductions/example_7/example.ipynb`](reproductions/example_7/example.ipynb).

## Benchmarking

[Benchmark: reproducing Figs. 4 and 5 of the PHOENIX paper](benchmark/README.md)  
Measures the grid point update rate of one device for both compute backends
(CUDA and Vulkan), fp32 and fp64, over the paper's subgrid layouts, and the
per-kernel rates from `--benchmark kernels`. Nothing is timed in Python: the
notebook drives `--harness` and `--benchmark kernels` and plots what they
report. [`benchmark/example_plain.ipynb`](benchmark/example_plain.ipynb)
reproduces the same Fig. 4 from plain headless runs and compares the two, so the
harness itself can be checked, and
[`benchmark/example_old.ipynb`](benchmark/example_old.ipynb) repeats the
measurement against the archived v0.3.2 baseline binary. See
[`benchmark/example.ipynb`](benchmark/example.ipynb).

## Unit examples

[Unit examples: one small notebook per feature](unit/README.md)  
Each notebook takes a single feature from `PHOENIX --helpVerbose` (a system, a
time-integration option, an envelope keyword, an output channel, an analysis
tracker, a run mode), runs it on a grid small enough to finish in seconds, and
plots everything the solver wrote - matrices, the scalar series, the analysis
CSVs, the history frames and the recorded metadata - so the flag and its effect
can be read side by side.
