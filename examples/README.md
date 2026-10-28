![banner.png](../resources/banner.png)


# Examples

This folder contains examples demonstrating the capabilities of PHOENIX for modeling and analyzing polariton condensate systems. Each example showcases a specific application with detailed explanations and results. Click on the links below to access the respective example's README.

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
* Run a notebook from its own directory (`examples/example_N/`) or from the
  repository root.
* Each run writes under `<example>/results*/` or `<example>/runs/` (git-ignored).
  Launching and reading are separate calls, so after a kernel restart the
  analysis cells load the existing results instead of simulating again.
* pyphoenix always requests NumPy output (`--outputFileType npy`), so matrices
  are loaded with `result.load("psi")` and generated input matrices are written
  with `px.save_matrix(array, "potential.npy")`.

The examples deliberately use PHOENIX's native instrumentation instead of
reimplementing it in NumPy:

| Example | Native features |
|---|---|
| 1 — corner states | `--matrixStats`, `--trackPoint ... fft`, `--fft`, `--historyMatrix` |
| 2 — exceptional points | `--trackCut ... tfft`, `--matrixStats`, `--runs` batch scan |
| 3 — vortices | `--fft`, `--trackTopology`, `--matrixStats`, `--runs` batch scan |
| 4 — Monte Carlo | `--fft`, `--matrixStats`, `--historyMatrix`, `--runs` batch campaign |
| 5 — linear response | `--fft` mask, `--historyMatrix` central strip, `--runs` probes |
| 6 — phase defects in imprinted orbits | `--trackTopology` core tracks, `--historyMatrix` orbit window, `--runs` scans and ensembles |
| benchmark — Figs. 4 and 5 of the paper | `--harness` step timing, `--benchmark kernels` isolated kernel timing |

1. [Example 1: Coherent Excitation of Polariton Topological Corner States](example_1/README.md)  
   Explore the stability of topological corner states in large AAH-SSH potential lattices using efficient time-domain simulations.

2. [Example 2: Algorithm-Assisted Localization of Exceptional Points](example_2/README.md)  
   Demonstrates the localization of exceptional points in reservoir-coupled polariton condensates using numerical optimization.

3. [Example 3: Localized Vortices in Spinor Polariton Condensates](example_3/README.md)  
   Investigates the formation and classification of vortex states with spin-orbit coupling in spinor polariton condensates.

4. [Example 4: Phase-Space Sampling and Quantum-State Tomography](example_4/README.md)  
   Analyzes quantum coherence and statistical properties of polariton condensates using Monte Carlo simulations.

# Benchmarking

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

# Selected further applications
   
1. [Exceptional rings in nonlinear non-Hermitian planar optical microcavities](example_5/README.md) [![arXiv](https://img.shields.io/badge/arXiv-2507.07099-b31b1b.svg)](https://arxiv.org/abs/2507.07099)  
   Analyzes linear response of spin-orbit coupled microresonators with circular dichroism.
   The Python notebook is [`example_5/example.ipynb`](example_5/example.ipynb); the original
   MATLAB script is kept alongside it as `example_5/example.m`.

2. [Dynamics of Phase Defects Trapped in Optically Imprinted Orbits in Dissipative Binary Polariton Condensates](example_6/README.md) [![arXiv](https://img.shields.io/badge/arXiv-2112.09415-b31b1b.svg)](https://arxiv.org/abs/2112.09415)  
   Traces Magnus-force driven vortex circulation, frozen dark solutions and the snake
   instability in ring lattices imprinted by a radially modulated pump, including the
   collective motion of vortex constellations. The Python notebook is
   [`example_6/example.ipynb`](example_6/example.ipynb).
