![banner.png](../../../resources/banner.png)

# Topological edge states in curved zigzag superlattices

Reproduction of J. Wang, T. Schneider, W. Hu, S. Schumacher and X. Ma,
*Topological edge states in curved zigzag superlattices in nonlinear
semiconductor microcavity exciton polaritons*,
[Phys. Rev. B **113**, 115302 (2026)](https://doi.org/10.1103/rhs6-7mmk).

A zigzag superlattice of two staggered chains of round potential wells - a wide
shallow one (Lattice-1) and a narrow deep one (Lattice-2) - supports several
topological edge states at once.  Bending the chain into an arc changes the
intralattice coupling of Lattice-2 only, so an edge state can become a bulk
state and back; a repulsive nonlinearity does the same at fixed geometry, and
allows two different edge states to coexist.

## Edge-state labels

The paper's labels are not symmetric between the two sublattices, and using
them correctly is the difference between the figures matching and not:

| label | sublattice | gap | position at $V_2-V_1=3$ meV |
|---|---|---|---|
| **L1** | Lattice-1 | fundamental | left edge, $\omega\simeq-6.9$ THz |
| **L2** | Lattice-1 | dipole | left edge, $\omega\simeq-5.9$ THz |
| **R1** | Lattice-2 | fundamental | right edge, $\omega\simeq-10.8$ THz |
| **R2** | Lattice-2 | dipole | right edge, $\omega\simeq-8.8$ THz |
| **R3** | Lattice-2 | upper quadrupole | right edge, $\omega\simeq-6.3$ THz |
| **R4** | Lattice-2 | lower quadrupole | right edge, $\omega\simeq-6.4$ THz |

There is **no left edge state in Lattice-2**.  The paper's Fig. 2 text is
explicit: "the right edge states, R1, R2 and R3, in Lattice-2 and the left edge
state, L2, in Lattice-1"; and "the eigenfrequency of the L1 edge state in
Fig. 1(i) corresponds to the fundamental mode of Lattice-1".

`solve.classify_edges` assigns each eigenstate to this table by the sublattice
of its edge well and by the Lattice-2 manifold (s, p, d) it belongs to.  The
manifold centres are taken from the isolated Lattice-2 spectrum at the same
$V_2$, so a band crossing cannot relabel a branch.  `track_family` then follows
each family in $V_2-V_1$ by energy continuity.

## What the notebook produces

| Figure | Panels | Method |
|---|---|---|
| 1 | lattice geometry (a-c) | geometry, common $0\ldots-V_1$ scale |
| 1 | bands vs $V_1$ (d), vs $V_2$ (e), vs $V_2-V_1$ (f) | linear eigenproblem |
| 1 | amplitude + phase of the marked states (g-i) | **quadrupole** eigenstates |
| 2 | edge-state dispersion (a); six edge-mode profiles (b-g) | the same spectra |
| 3 | curved lattices (a); existence maps (b-e); well amplitudes (f) | one spectrum per map pixel |
| 4 | four profiles showing the curvature-enhanced L1 state | four spectra |
| 5 | nonlinear existence map (a); bulk state (b); coexisting L2/R3 (c-e) | **PHOENIX GP runs** |

Only Fig. 5 is a time-domain simulation.  Everything else is the linear
eigenvalue problem of Eq. (2) of the paper.

## Model and parameters

$$i\hbar\frac{\partial\psi}{\partial t}=
\left[-\frac{\hbar^2}{2m}\nabla^2-i\hbar\frac{\gamma}{2}
+g|\psi|^2+V(\mathbf r)\right]\psi+E_0e^{-i\omega t}$$

with $m=10^{-4}m_\mathrm{e}$, $\gamma=0.005~\mathrm{ps^{-1}}$,
$g=2\,\mu\mathrm{eV}\,\mu\mathrm{m}^2$.

* **Lattice-1**: 15 wells, diameter $4\,\mu$m, depth $V_1=5\,$meV.
* **Lattice-2**: 15 wells, diameter $2.8\,\mu$m, depth $V_2$.
* Both at a lattice constant of $4\,\mu$m, staggered by half a period and
  separated by $2.75\,\mu$m, so the nearest big-small distance is
  $3.4\,\mu$m.
* A curvature $\kappa$ puts Lattice-1 on a circle of radius $1/\kappa$ and
  Lattice-2 on $1/\kappa-2.75\,\mu$m.  At
  $\kappa=2\pi/(15\cdot4)=0.1047\,\mu$m$^{-1}$ the chain closes into the ring of
  Fig. 3(a).
* The wells are soft disks, $V=-V_0\exp[-(r/(d/2))^{20}]$ - the same
  construction as the authors' earlier lattices - so the diameter is the
  $V_0/e$ contour.  This reproduces the isolated-well spectra of Figs. 1(d,e)
  and the edge energies of Fig. 2(a) to a few tenths of a THz.

## How it runs

The notebook starts with the usual global settings cell (quick mode, GUI,
runstring export, cache reuse).  The linear part is pure NumPy/SciPy: a
9-point Laplacian on a $\Delta x=0.2\,\mu$m grid, solved with a shift-inverted
sparse eigensolver (`eigsh(..., sigma=...)`) and cached in `assets/spectra/`.

Three details matter for the edge states:

* **Wide solver window.**  `k=160`, `sigma=-7.5` meV covers
  $-11\ldots-4.4$ THz, i.e. the whole fundamental-to-quadrupole manifold.  The
  previous `k=130, sigma=-6` meV clipped R1 at the bottom of its window.
* **Deterministic Lanczos start.**  The bands are nearly degenerate, so every
  solve uses `v0=ones` and `tol=1e-10`.  Without a fixed start, re-solving a
  degenerate subspace could return a different (rotated) mode for the same
  eigenvalue index.
* **One solve per geometry.**  A spectrum stores the eigenvalues and the peak
  amplitude in every well, so the band structures, edge branches, existence
  maps and well profiles read the same file.

Re-executing a cell is free; changing a parameter invalidates only its own
pixels.  The cache key includes the potential hash, `k`, `sigma`, `h`, the
stencil and a cache version.

| Stage | Full mode | Quick mode |
|---|---|---|
| Figs. 1-2 (101 spectra in $V_2-V_1$) | ~10 min first time | ~3 min |
| Fig. 3(b-e) ($41\times41$ vs $25\times25$ spectra) | ~3-7 h first time | ~1-2.5 h |
| Fig. 3(f) and Fig. 4 | seconds after 3(b-e) | seconds |
| Fig. 5(a) (one GP run per pixel) | disabled by default | disabled by default |
| Fig. 5(b-e) | disabled by default | disabled by default |

The finer Fig. 3 map is deliberately expensive: the previous $11\times11$
`gouraud` map was the main reason the existence areas looked blocky.  All
spectra are cached, so the second run is seconds.

## Fig. 5 (nonlinear regime)

Fig. 5 is **off by default** (`SET.toggle("fig5", ..., False)`).  When enabled:

* the GP campaigns use the CUDA build (`bin/gpu/PHOENIX_gpu_fp32.exe`), which
  reports `cuda | fp32 + fp64` on this machine, with `--precision fp64`;
* the batch name contains a hash of the runstrings, so changing the precision,
  seed or `tmax` cannot silently reuse an old campaign;
* the seed is the *corrected* L2 (Lattice-1 dipole left edge) and R3 (upper
  quadrupole right edge) for 5(c-e), and the linear R1 mode at each curvature
  for 5(a);
* `tmax` is 2500 ps (1000 ps in quick mode) instead of 400 ps, and
  `convergence_report` flags any run whose `max|psi|` still drifts by more than
  $10^{-3}$ over the last 5 % of the run.

The earlier notebook mixed cached `fp32` runs from before the precision change
with new `fp64` runs, drove 5(c-e) at a bulk-band frequency because L2 was a
Lattice-2 state, and stopped at 400 ps while `max|psi|` was still drifting by up
to 40 %.  Those results must not be reused.

## Validation (and what is approximate)

At $V_2-V_1=3$ meV the reproduction gives

| branch | paper (digitised) | notebook | edge ratio |
|---|---|---|---|
| L1 | $-6.9$ | $-6.92$ | 0.57 |
| L2 | $-5.9$ | $-5.89$ | 0.30 |
| R1 | $\sim-10$ | $-10.80$ | 0.05 |
| R2 | $-8.6$ | $-8.77$ | 0.05 |
| R3 | $-6.1$ | $-6.26$ | 0.07 |
| R4 | $-6.4$ | $-6.41$ | 0.23 |

The discretisation check in the last cells compares $\Delta x=0.2$ and
$0.1\,\mu$m (max difference $\sim0.05$ THz) and the 9-point against the 5-point
stencil (max difference $\sim0.02$ THz).  The stencil is **not** the reason the
old figures looked different: switching to 5-point changes the L1 edge ratio
from 0.58 to 0.66 and makes the edge state less localised, so the 9-point
stencil is kept.

Because the published well profile is not available:

* L1's ratio at $\kappa=0$ is 0.57 rather than $\le0.5$, so its existence area
  starts at $\kappa\approx0.02$ instead of 0.
* R1 becomes bulk at $\kappa\simeq0.08$ rather than $0.055$, and at
  $V_2-V_1=2$ meV the R1 branch sits about $0.9$ THz below the paper's (at
  3 meV the offset is $0.3$ THz).
* The higher edge branches (R3) sit about $0.15$ THz below the paper's.

These offsets are properties of the reconstructed profile, not of the solver.
If a closer match is needed, parameterise the super-Gaussian exponent and
radius and fit to the digitised Fig. 1(d,e) and Fig. 2(a) together; a simple
radius increase fixes L1 but degrades L2 and shifts all isolated bands.

## Native PHOENIX features

| Feature | Used for |
|---|---|
| `--system gpscalar` | the scalar driven-dissipative GP equation |
| `--precision fp64 --backend cuda` | the nonlinear campaign |
| `--envelope potential load` | the lattice written with `px.save_matrix` |
| `--envelope initial_state load` | the linear edge mode as the seed |
| `--envelope pulse ... time iexp` | the homogeneous continuous-wave pump |
| `--matrixStats psi` | convergence of $\max|\psi|$ |
| `--trackMode psi reference ...` | overlap of the final state with the seed |
| `--runs` | the whole curvature/depth campaign in one launch |

## Notes

* **Absolute energies.**  The band structures of Figs. 1(d,e) agree with the
  paper to $\sim0.05$ THz; the edge branches of Fig. 2(a) to a few tenths of a
  THz.  The residual offsets are listed above.
* **Maps.**  The colored area is the edge ratio; white means the branch has
  merged into the bulk (ratio $>0.5$).  Full mode uses $41\times41$ pixels,
  quick mode $25\times25$.
* **Multistability.**  A pumped steady state depends on the seed.  The notebook
  seeds with the linear edge mode and reports the `--trackMode` overlap; a run
  that failed to reach the requested state is visible rather than silently
  wrong.  Fig. 5 additionally reports unconverged runs.
* **Pump amplitudes** are the paper's $E_0=10.234\,\mu$eV (Fig. 5a,b) and
  $66.522\,\mu$eV (Fig. 5c-e), used as PHOENIX's peak pulse amplitude.
* The previous contents of this folder (the AAH-SSH corner-state reproduction)
  are preserved in the git history.
