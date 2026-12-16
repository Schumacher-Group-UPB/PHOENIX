![banner.png](../../resources/banner.png)

# Reproductions

Full research notebooks. Each folder reproduces a published result - the
figures of a paper - with the complete physics: a bespoke potential or pump
built in Python, a production-size grid, and a scan or ensemble where the paper
has one. These are the notebooks to read when you want to see PHOENIX used the
way a research group uses it; for one-flag-at-a-time demonstrations see
[`../unit/`](../unit/README.md), and for performance figures see
[`../benchmark/`](../benchmark/README.md).

Every notebook drives the solver through its native instrumentation rather than
reimplementing the analysis in NumPy:

| Example | Native features |
|---|---|
| 1 — curved zigzag superlattices | `--matrixStats`, `--trackMode`, `--runs` curvature/depth campaign |
| 2 — exceptional points | `--trackCut ... tfft`, `--matrixStats`, `--runs` batch scan |
| 3 — vortices | `--fft`, `--trackTopology`, `--matrixStats`, `--runs` batch scan |
| 4 — Monte Carlo | `--fft`, `--matrixStats`, `--process output matrices`, `--runs` batch campaign |
| 5 — linear response | `--fft` mask, `--process output matrices` central strip, `--runs` probes |
| 6 — phase defects in imprinted orbits | `--trackTopology` core tracks, `--process output matrices` orbit window, `--runs` scans and ensembles |
| 7 — spinor exciton vortices | custom four-component `.system`, `--imagTime` + `mu_shift` relaxation, `--matrixStats`, `--trackTopology` winding |

## Running a reproduction

The prerequisites are the same as for every example folder: a built
`bin/PHOENIX` / `bin/PHOENIX.exe` and `pip install .` from the repository root
(or just run from a checkout - every notebook adds the root to `sys.path`). Run
a notebook from its own directory or from the repository root; run data lands
in that folder's `runs/` (git-ignored) and a re-executed analysis cell reads the
existing run instead of simulating again.

These notebooks are sized like research, not like demos: expect minutes per
simulation, and a `--runs` scan can take tens of minutes. Each notebook's
README says what it produces and how long it takes.

The first code cell of every notebook is a **global settings cell**
([`../shared.py`](../shared.py)): checkboxes for quick/full mode, GUI
visualization (all or selected run indices), runstring printing/export, and
cache reuse.  It prints the resulting run count; the short cell below it
re-applies the widgets after a change.  GUI rendering requires the
`PHOENIX_GUI` build and `--runs ... gui` support; each window blocks until it
is closed.  "Export runstrings" writes a copy-pasteable `runstrings.txt` next to
the notebook.

## Index

1. [Example 1: Topological Edge States in Curved Zigzag Superlattices](example_1/README.md) [![DOI](https://img.shields.io/badge/PRB-113%2C%20115302-b31b1b.svg)](https://doi.org/10.1103/rhs6-7mmk)  
   Band structures, edge states and curvature/depth existence maps of a two-sublattice
   zigzag polariton lattice, plus the nonlinear regime driven by a homogeneous pump.

2. [Example 2: Algorithm-Assisted Localization of Exceptional Points](example_2/README.md)  
   Demonstrates the localization of exceptional points in reservoir-coupled polariton condensates using numerical optimization.

3. [Example 3: Localized Vortices in Spinor Polariton Condensates](example_3/README.md)  
   Investigates the formation and classification of vortex states with spin-orbit coupling in spinor polariton condensates.

4. [Example 4: Phase-Space Sampling and Quantum-State Tomography](example_4/README.md)  
   Analyzes quantum coherence and statistical properties of polariton condensates using Monte Carlo simulations.

5. [Exceptional rings in nonlinear non-Hermitian planar optical microcavities](example_5/README.md) [![arXiv](https://img.shields.io/badge/arXiv-2507.07099-b31b1b.svg)](https://arxiv.org/abs/2507.07099)  
   Analyzes linear response of spin-orbit coupled microresonators with circular dichroism.
   The Python notebook is [`example_5/example.ipynb`](example_5/example.ipynb); the original
   MATLAB script is kept alongside it as `example_5/example.m`.

6. [Dynamics of Phase Defects Trapped in Optically Imprinted Orbits in Dissipative Binary Polariton Condensates](example_6/README.md) [![arXiv](https://img.shields.io/badge/arXiv-2112.09415-b31b1b.svg)](https://arxiv.org/abs/2112.09415)  
   Traces Magnus-force driven vortex circulation, frozen dark solutions and the snake
   instability in ring lattices imprinted by a radially modulated pump, including the
   collective motion of vortex constellations. The Python notebook is
   [`example_6/example.ipynb`](example_6/example.ipynb).

7. [Vortices in Spinor Cold Exciton Condensates with Spin-Orbit Interaction](example_7/README.md) [![arXiv](https://img.shields.io/badge/arXiv-1310.0877-b31b1b.svg)](https://arxiv.org/abs/1310.0877)  
   Ground-state vortices in a four-component indirect-exciton condensate: half
   vortices, warped vortices, a half-depleted solution and the Rashba-Dresselhaus
   stripe phase. The Python notebook is [`example_7/example.ipynb`](example_7/example.ipynb).
