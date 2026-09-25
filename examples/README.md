![banner.png](../resources/banner.png)


# Examples

This folder contains examples demonstrating the capabilities of PHOENIX for modeling and analyzing polariton condensate systems. Each example showcases a specific application with detailed explanations and results. Click on the links below to access the respective example's README.

## Running the notebooks

The notebooks drive PHOENIX through **`pyphoenix`** (`pip install .` from the
repository root) and use the solver's native instrumentation
(`--trackPoint`/`--trackCut`/`--matrixStats`/`--fft`/`--historyMatrix`) instead of
re-implementing the analysis in NumPy.

* They need a built `PHOENIX` / `PHOENIX_GUI` executable. `pyphoenix` finds it
  automatically; set the `PHOENIX_PATH` environment variable if your binary lives
  elsewhere.
* Run the notebooks from inside their own directory (`examples/example_N/`), or
  from any directory inside the repository — the shared preamble walks up to find
  the repository root.
* Each run writes under `<example>/results*/` or `<example>/runs/` (git-ignored).
  Shared helpers live in [`utils.py`](utils.py) (plot-only) and
  [`example_configs.py`](example_configs.py) (the runstrings, also asserted by
  `pyphoenix/tests/test_examples_runstrings.py`).
* The scans use `WORKERS = 1` by default so they run safely inside Jupyter
  (Windows `multiprocessing` uses `spawn`). Raise it from a `.py` script guarded
  by `if __name__ == "__main__":` for parallel execution.

1. [Example 1: Coherent Excitation of Polariton Topological Corner States](example_1/README.md)  
   Explore the stability of topological corner states in large AAH-SSH potential lattices using efficient time-domain simulations.

2. [Example 2: Algorithm-Assisted Localization of Exceptional Points](example_2/README.md)  
   Demonstrates the localization of exceptional points in reservoir-coupled polariton condensates using numerical optimization.

3. [Example 3: Localized Vortices in Spinor Polariton Condensates](example_3/README.md)  
   Investigates the formation and classification of vortex states with spin-orbit coupling in spinor polariton condensates.

4. [Example 4: Phase-Space Sampling and Quantum-State Tomography](example_4/README.md)  
   Analyzes quantum coherence and statistical properties of polariton condensates using Monte Carlo simulations.

# Selected further applications
   
1. [Exceptional rings in nonlinear non-Hermitian planar optical microcavities](example_5/README.md) [![arXiv](https://img.shields.io/badge/arXiv-2507.07099-b31b1b.svg)](https://arxiv.org/abs/2507.07099)  
   Analyzes linear response of spin-orbit coupled microresonators with circular dichroism.
   The Python port is [`example_5/example.ipynb`](example_5/example.ipynb); the original
   MATLAB script is kept alongside it as `example_5/example.m`.

