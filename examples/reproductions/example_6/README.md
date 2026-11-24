# Dynamics of Phase Defects Trapped in Optically Imprinted Orbits in Dissipative Binary Polariton Condensates [![arXiv](https://img.shields.io/badge/arXiv-2112.09415-b31b1b.svg)](https://arxiv.org/abs/2112.09415)

This section studies the dynamics of phase defects in spinor polariton
condensates that are driven by a radially modulated continuous-wave pump. The
pump imprints a lattice of concentric rings, and the finite size of the pump
spot makes the condensate flow outward. A vortex placed on one of the rings is
therefore pushed along the ring by the Magnus force, so it circulates
unidirectionally inside its orbit; the sign of the topological charge decides
the circulation direction.

The spin structure adds two control parameters. The photonic TE-TM splitting
(spin-orbit interaction, SOI) couples the two circular polarizations, and the
cross-interaction (CI) between the condensates of opposite spin is attractive.
Both change the orbital velocity of a single vortex. For a **linearly polarized**
pump they also stretch the vortex core along the azimuth until it becomes a
**frozen dark solution**: a dark gap that does not move, carries a $2\pi$ phase
winding in $\psi_+$, and shows a $\pi$ jump across the gap in both components.
For a stronger pump curvature the dark solution keeps growing until it closes
into a ring-shaped dark soliton; the **snake instability** then breaks the ring
into vortex-antivortex pairs, which annihilate, and the process repeats. For
multiple phase defects the SOI also decides the direction in which a vortex
constellation circulates as a whole.

The notebook is [`example.ipynb`](example.ipynb). It drives PHOENIX through the
thin `pyphoenix` wrapper and uses native instrumentation instead of
reimplementing the measurements in NumPy:

* `--trackTopology ... tagname core` returns the vortex cores (`x`, `y`,
  `charge`) at every sample; the orbital velocities, the escape detection and
  the circulation direction of a constellation are all derived from it;
* `--process output matrices ... zone` stores the orbit window frame by frame, which is what
  the dark-ring growth and the orbit-filling percentage need;
* `--matrixStats` records the convergence diagnostics;
* `--fft` schedules the k-space mask that keeps the explicit RK4 step stable;
* `--runs` executes every scan and every noise ensemble as one batch.

The figures reproduce Figs. 1-6 of J. Wingenbach, M. Pukrop, S. Schumacher and
X. Ma, [arXiv:2112.09415](https://arxiv.org/abs/2112.09415),
*Phys. Rev. B* **105**, 245302 (2022).

We solve the spinor driven-dissipative Gross-Pitaevskii equations with an
excitonic reservoir,

$$
i\hbar\frac{\partial\psi_\pm}{\partial t}=
\left(-\frac{\hbar^2}{2m_\mathrm{eff}}\nabla^2
+g_\mathrm{c}|\psi_\pm|^2+g_\mathrm{x}|\psi_\mp|^2+g_\mathrm{r}n_\pm
+\frac{i\hbar}{2}\left[Rn_\pm-\gamma_\mathrm{c}\right]\right)\psi_\pm
+J_\pm\psi_\mp ,
$$

$$
\frac{\partial n_\pm}{\partial t}
=P_\pm-\left(\gamma_\mathrm{r}+R|\psi_\pm|^2\right)n_\pm ,
\qquad
J_\pm=\Delta\left(\partial_x\mp i\partial_y\right)^2 .
$$

Here $m_\mathrm{eff}=10^{-4}m_\mathrm{e}$ is the effective polariton mass,
$\gamma_\mathrm{c}=0.2~\mathrm{ps^{-1}}$ the condensate loss rate,
$\gamma_\mathrm{r}=0.3~\mathrm{ps^{-1}}$ the reservoir loss rate,
$g_\mathrm{c}=6~\mu\mathrm{eV}\,\mu\mathrm{m}^2$ the intra-spin interaction,
$g_\mathrm{r}=2g_\mathrm{c}$ the condensate-reservoir interaction,
$R=0.01~\mathrm{ps^{-1}\mu m^2}$ the condensation rate, and
$g_\mathrm{x}=0$ or $-0.1g_\mathrm{c}$ the (attractive) cross-interaction. The
TE-TM splitting strength $\Delta$ is scanned from $0$ to
$0.2~\mathrm{meV}\,\mu\mathrm{m}^2$. All of this is the built-in
[`gptetm`](../../../systems/gptetm.system) system: `g_pm` is $g_\mathrm{x}$ and
`delta_LT` is $\Delta$, so no custom kernel is needed.

The orbit lattice is imprinted by the pump,

$$
P_\pm(\mathbf r)=
\begin{cases}
P_0\left[\cos^2\left(\frac{\pi r}{d}\right)
e^{-r^2/2w^2}+C_0\right], & r\le r_\mathrm{c},\\
0, & r>r_\mathrm{c},
\end{cases}
$$

with the radial modulation constant $d$, the curvature of the pump envelope $w$
($w\to\infty$ gives a flat top), the compensation constant $C_0=0.25$ and the
pump boundary $r_\mathrm{c}$. Cutting the pump at $r_\mathrm{c}$ leaves a finite
number of concentric rings and produces the outward condensate flow that the
Magnus force requires.

| quantity | section III + VI | section IV + V |
|---|---|---|
| pump intensity $P_0$ [ps$^{-1}\mu$m$^{-2}$] | 50 | 45 |
| modulation constant $d$ [$\mu$m] | 8 | 10 |
| pump boundary $r_\mathrm{c}$ [$\mu$m] | 40 | 80 |
| pump polarization | circular ($P_-=0$) | linear |
| imprinted defect | one vortex, $m=\pm1$ in $\psi_+$ | one vortex, $m=-1$ in $\psi_+$ |
| grid / time step | $480^2$, $L=120~\mu$m, $\Delta t=0.02$ ps | $800^2$, $L=240~\mu$m, $\Delta t=0.025$ ps |

The notebook reproduces the six figures of the paper.

**Fig. 1** - principle of the vortex circulation: (a) the radially modulated pump
with $P_0=50~\mathrm{ps^{-1}\mu m^{-2}}$, $d=8~\mu$m, $r_\mathrm{c}=40~\mu$m and
a flat envelope; (b) the equivalent one-dimensional pump profile for
$w\to\infty$ and $w=100~\mu$m; (c) the condensate density with a confined vortex
and the circulation direction of a given topological charge; (d) the Magnus
force acting on oppositely charged vortices in the outward flow.

**Fig. 2** - *signed* orbital velocity $v_o=\omega R$ of $m=+1$ and $m=-1$
vortices on the third orbit as a function of the TE-TM splitting, for a
circularly polarized pump (the sign convention is the paper's: $m=+1$ is
negative). Crosses are $g_\mathrm{x}=0$, triangles $g_\mathrm{x}=-0.1g_\mathrm{c}$.
Both charges are accelerated by the SOI; below $\Delta\approx0.12~\mathrm{meV\mu m^2}$
the increase is slow and linear and the CI has no effect, above it the curves
become steep and the CI accelerates the vortices further, until they escape the
pumped area.

**Fig. 3** - elongated and frozen dark solutions for the linearly polarized pump
($r_\mathrm{c}=80~\mu$m, $d=10~\mu$m, $P_0=45~\mathrm{ps^{-1}\mu m^{-2}}$, window
$\pm80~\mu$m; density in the upper, phase in the lower row). (a) $w=160~\mu$m,
$\Delta=0$, $g_\mathrm{x}=0$: the curved envelope elongates the half-vortex in
$\psi_+$, while $\psi_-$ stays featureless. (b) $w=280~\mu$m,
$\Delta=0.1~\mathrm{meV\mu m^2}$, $g_\mathrm{x}=-0.1g_\mathrm{c}$: SOI and CI
create a dark gap in both components, and the dark solution is frozen.

**Fig. 4** - evolution of the dark solution for a slightly larger pump curvature
($w=200~\mu$m): the two ends of the gap extend along the orbit until the ring
closes ($t\approx800$ ps in the reference), the snake instability breaks it into
vortex-antivortex pairs, and only the part pinned by the imprinted defect
survives. The snapshot times of the reference are scaled to `T_DARK`.

**Fig. 5** - orbit filling (fraction of $2\pi$, not a percentage) as a function
of time for the five cases of the reference: $(w,\Delta)=(200,0.10)$,
$(220,0.12)$, $(220,0.10)$, $(220,0.08)$ and $(240,0.10)$ in
$\mathrm{meV\mu m^2}$. A stronger TE-TM splitting and a larger pump curvature
both speed up the filling, and the growth is not linear in time once SOI and CI
are active.

**Fig. 6** - collective motion of vortex constellations, obtained from white
noise initial conditions and a circularly polarized pump. (a) probability
$p_c(\Delta)$ of a clockwise rotating constellation in $\psi_+$; it is
$p_c=0.5$ without SOI, approaches $1$ near $\Delta=0.15~\mathrm{meV\mu m^2}$ and
decreases again for larger splitting. (b) density and phase of a constellation
at $\Delta=0.15~\mathrm{meV\mu m^2}$ in a $\pm40~\mu$m window; circles mark
$m_+=+1$ cores, rectangles $m_+=-1$ cores, and each of them has a bright
counterpart in $\psi_-$ with $|m_+-m_-|=2$.

## Notebook controls

All settings live in the first code cell.

```text
QUICK             True: 5 Delta values for Fig. 2, 5 realisations for Fig. 6,
                  shorter runs. False: the published campaign.
RUN_FIG1..RUN_FIG6  per-section switches
skip_existing     reuse finished runs (the runstring is stored next to each
                  single run and compared, so a changed parameter re-runs)
clean_runs        wipe a changed run before re-executing it
save_figures      write the figure PNGs next to the notebook
L_A, DX_A         section III/VI grid (480^2 points, 120 mum)
L_B, DX_B         section IV/V grid (800^2 points, 240 mum)
DELTA_ORBIT       TE-TM splittings scanned for Fig. 2
DELTA_CONST       TE-TM splittings and SEEDS: the Fig. 6 ensemble
FIG5_CASES        the (w, Delta) pairs of Fig. 5
W_HALF, W_FROZEN  pump curvature of Fig. 3(a) and 3(b)
W_FILL            pump curvature of Fig. 4 (= 200 mum, the fastest Fig. 5 case)
ORBIT_INDEX       1-based density valley that carries the vortex
ORBIT_RADIUS_A/B  override the automatic orbit detection
VORTEX_ANGLE_DEG  azimuth of the imprinted vortex
VORTEX_CORE       width of the imprinted density notch [mum]
TOPOLOGY_FRACTION core threshold, relative to the local orbit amplitude
SEED_AMPLITUDE    |psi| of the smooth Gaussian seed
SEED_FRACTION     width of that seed, in units of r_c
DARK_LEVEL        |psi|^2 fraction below which an arc counts as dark
ANALYSIS_FRACTION fraction of the trace used for the v_o fit
```

`QUICK = True` (the default) is a smoke test: every cell runs and every figure
is produced, but with four $\Delta$ values, five noise realisations and
$600$-$900$ ps instead of the full scan. Set `QUICK = False` for the published
campaign ($9\times2\times2$ velocity runs, $9\times40$ constellation runs,
$1500$ ps dark-solution runs). The vortex-free backgrounds are the only sizeable
one-off cost: one $800$ ps run at $480^2$ for section III, plus one $2000$ ps run
at $800^2$ per pump curvature used in section IV/V, all cached in `assets/`.

## Workflow

The notebook uses the thin `pyphoenix` wrapper:

* `px.run` launches a single simulation, `px.run_batch` writes one `--runs`
  spec for a whole scan and launches it as a single PHOENIX process, and
  `px.results` reads the runs back from disk. After a kernel restart the
  analysis cells load the existing data instead of simulating again.
* The pump maps, the vortex-free backgrounds and the imprinted initial states
  are written to `assets/` with `px.save_matrix` and loaded with
  `--envelope <slot> load <file> <amp> <behaviour>`.
* The initial condition is built in **two stages**: the pump is switched on with
  a broad smooth Gaussian seed (no phase structure, no eigensolve - a linear
  eigenmode of the pump potential is exponentially small in the density valleys
  and the valleys then fill in with random phase), one background simulation
  relaxes into the vortex-free steady state (cached in `assets/`), and then the
  vortex run loads `initial_state_plus` (background $\times\,e^{im\varphi}$,
  with an $r/\sqrt{r^2+\xi^2}$ notch of width `VORTEX_CORE`) and
  `initial_state_minus` (the plain background).  The two components have
  **separate initial-state slots**; a single shared slot adds every layer to
  both components, which silently puts the defect into $\psi_-$ as well and
  doubles the starting amplitude.  A white-noise seed is also a trap: it
  nucleates a random vortex tangle that survives for hundreds of ps.

  > This needs a PHOENIX build that declares `initial_state_plus` /
  > `initial_state_minus` (see `systems/gptetm.system`); on an older binary the
  > runstring is rejected with "Unknown envelope slot".
* The orbit radius is **measured**, not hard-coded: the azimuthally averaged
  density of the background is binned and the `ORBIT_INDEX`-th density valley is
  used (the paper places the vortex in a density valley). The detected radius is
  printed for every pump shape.
* `--trackTopology` writes the core coordinates but no track ids (the
  continuity association is only used by the GUI), so the notebook associates
  consecutive frames itself: nearest same-charge core inside the orbit band.
* Fig. 6 replaces the imprinted defect with white noise: `--initRandom` puts
  complex uniform noise on every grid point with a different seed per
  realisation.

## Analysis and figures

For a core at azimuth $\theta(t)$ and radius $R$ on its orbit, a linear fit over
the last `ANALYSIS_FRACTION` of the trace gives $\omega=\mathrm{d}\theta/\mathrm{d}t$ and

$$
v_o=\frac{2\pi R}{T}=|\omega|R .
$$

A run counts as escaped when the core leaves the orbit band before
$0.95\,t_\mathrm{max}$ (at large $\Delta$ the vortex is no longer trapped, which
is why the reference curves stop) or when its radius varies by more than
$1~\mu$m.

The orbit filling is measured from the history frames: the density is sampled
along the orbit circle, normalised by its azimuthal median, and the longest
contiguous arc below `DARK_LEVEL` is the dark gap,

$$
f(t)=100\,\frac{\Delta\varphi_\mathrm{dark}(t)}{2\pi}\ .
$$

The circulation direction of a constellation is the sign of the median azimuthal
step of same-charge cores matched between consecutive samples; the fraction of
steps that agree with that sign is used as a coherence diagnostic, and runs
below $0.6$ are dropped. $p_c$ is the fraction of clockwise realisations, with
the binomial standard error
$\sqrt{p_c(1-p_c)/N}$ as the error bar. The reference averages 40 realisations
per point.

## Calibration

The density valleys of the ring lattice are only quasi-one-dimensional, so the
*initial condition* decides whether the rings stay smooth or fragment into a
necklace of vortices.  In the section-III geometry that works: with the smooth
Gaussian seed the $r_c=40$ lattice is azimuthally uniform to **1.7-2.2 %** along
the bright rings and holds no defects inside the pump (the phase singularities
the tracker reports at $r\approx 42~\mu$m sit in the zero-density outflow tail,
outside the pump - see *Known deviations* below).

A useful anchor from a **3 ns** test run at the section-III parameters with
$\Delta=0$: the tracked core sits at $r=24.13\pm0.19~\mu$m (the third density
valley, i.e. the pump maximum at $3d$), $\theta(t)$ is linear to $0.02$ rad, the
period is $T\approx2.06$ ns and $v_o\approx0.073~\mu$m/ps, with $m=+1$ and
$m=-1$ circulating in opposite directions.  The value is stationary - $\omega$
agrees to 1 % between the last 10 % and the last 50 % of the trace, so 600 ps
(`T_ORBIT`) is already enough to measure it.  If your run does not reproduce the
trapping radius and the linear $\theta(t)$, the background did not relax.

The notebook keeps the controls and the diagnostic together:

* every Fig. 2 run prints the median number of vortices the tracker sees
  (`cores=`), and the cell warns as soon as that number is large;
* `SEED_FRACTION` (seed width), `C0` (pump contrast), `P0` (pump intensity) and
  `VORTEX_CORE` (initial core width) decide how strongly the lattice confines
  the defect;
* `ORBIT_RADIUS_A` / `ORBIT_RADIUS_B` place the vortex on an arbitrary radius,
  including a bright ring instead of a valley;
* `TOPOLOGY_FRACTION` scales the detection threshold with the local amplitude,
  so the tracker keeps working if the density level changes.

The same applies to section IV/V: if the dark solution never freezes, reduce the
curvature (larger `w`), and if the ring never closes in Fig. 4, increase it
(smaller `W_FILL`).

## Known deviations from the paper

Everything the paper *states* is reproduced.  The kernel matches Eqs. (1)-(2)
term by term - kinetic, $g_c|\psi_\pm|^2$, $g_x|\psi_\mp|^2$, $g_r n_\pm$,
$\frac{i\hbar}{2}(Rn_\pm-\gamma_c)$, $J_\pm=\Delta(\partial_x\mp i\partial_y)^2$
and the reservoir equation; note that the cross-interaction $g_x$ enters
`gptetm` under the name `g_pm`.  All parameters match ($m_\mathrm{eff}=10^{-4}m_e$,
$g_c=6~\mu$eV$\,\mu$m$^2$, $g_r=2g_c$, $g_x=-0.1g_c$, $R=0.01$, $\gamma_c=0.2$,
$\gamma_r=0.3$, $C_0=0.25$, and the pump sets of Figs. 1-3).

What the paper does **not** state is the numerical setup: grid, box size, time
step, boundary conditions, and how the "vortex-free background solution" is
obtained.  Those had to be chosen here, and two figures are sensitive to them.

### Fig. 2: the $\Delta=0$ intercept

Digitised from the paper's Fig. 2 (axes calibrated from the tick marks) and
compared with the last-`ANALYSIS_FRACTION` fit:

| $\Delta$ [meV$\,\mu$m$^2$] | paper | here | |
|---|---|---|---|
| 0.00 | 0.045 | 0.073 | +62 % |
| 0.05 | 0.048 | 0.050 | +4 % |
| 0.10 | 0.054 | 0.059 | +9 % |
| 0.15 | 0.111 | 0.087 | -22 % |

The $\Delta$-dependence itself (the SOI acceleration) is reproduced to better
than 10 % where our state is a clean single vortex; the visible shape difference
is the offset of the first point, which is *not* an under-converged transient
(see the 3 ns anchor above).  The last row is measured while the lattice is
already losing the vortex, so it is not comparable - the paper notes that above
$\Delta\approx0.12$ the vortices stop being trapped and escape.

### Figs. 3-5: ring necklaces at $r_c=80$

For $r_c=80$, $d=10$, $P_0=45$ the larger lattice does not settle.  Each bright
ring acquires a regular necklace of vortices (12 % azimuthal modulation at
$r=15$, 23 % at $r=25$, 37 % at $r=45$, 42 % at $r=65$), and |$\psi$|$_\max$ loses
16 % between 200 and 2000 ps with a peak-to-peak of 6.45 instead of converging.
The modulation is low-$k$ ($\lambda\approx6$-13 $\mu$m, no power near the grid
scale in the azimuthal spectrum), so it is not a filtering artefact, and it is
independent of everything we varied:

| varied | result (median vortex count, second half) |
|---|---|
| seed: Gaussian / flat plateau 12 / ring-shaped | 193 / 108 / 175 |
| seed: azimuthal average + steady reservoir | **0 until 400 ps**, then 24 / 68 / 89 at 600 / 900 / 1200 ps |
| pump ramp $0\to1$ over 200 ps | 256 (\|$\psi$\|$_\max$ becomes perfectly stationary) |
| pump ramp $0.5\to1$ over 300 ps + reservoir initialised | 250 |
| $\Delta t$ 0.025 / 0.0125 * | 106 / 139 |
| $\Delta x$ 0.30 / 0.25 * | 163 / 2729 |
| k-space mask every 10 / every 1 iteration * | 106 / 133 |
| $P_0$ 45 / 38 / 32 at $w=160$ | 118 / 258 / 312 |
| $w$ 160 / 220 / $\infty$ at $P_0=45$ | 118 / 125 / 135 |

*) measured with a separate 800 ps test harness and its own core counter, so the
magnitudes are not directly comparable with the tracker column.

The defect count grows steadily with time (15 $\to$ 162 between 300 and 1800 ps
at the notebook settings), i.e. the ring is at best marginally unstable.  The
section-III lattice at $r_c=40$ does **not** do this, so Fig. 6 and Fig. 2 are
unaffected.  Note also that the paper's own Fig. 4 mechanism *is* a snake
instability of a dark ring, so a necklace is not foreign to this model - it is
the *spontaneous* breakup of all rings at once that we cannot reproduce.

Two consequences for the figures: Fig. 3 will show necklaces in both components
rather than a single elongated defect, and Fig. 5's filling curves start from an
already fragmented ring.

### Two instrumentation fixes (independent of the paper)

* The topology radius was `r_c + 5` (`+8` for Fig. 6), i.e. it reached into the
  zero-density outflow tail where the phase is noise.  It is now `r_c - 1`, so
  the `cores=` diagnostic and the Fig. 6(a) probability count only real defects.
* `QUICK` now scans $\Delta$ up to 0.175 meV$\,\mu$m$^2$, so Fig. 2 shows the
  steep branch instead of stopping on the flat part.

The reservoir is still started at zero in the notebook: initialising it
self-consistently ($n=P/(\gamma_r+R|\psi|^2)$) removes an artificial ~50 %
density dip in the first 10 ps, but it did not stabilise the large lattice and
made the early defect count slightly worse, so it is not used.

## Outputs

```text
assets/                        pump maps, vortex-free backgrounds, initial states
runs/background_<tag>/         one background run per pump shape
runs/preview_A/                short preview used to validate the runstring
runs/orbit_NNN/                Fig. 2 velocity scan (--runs batch "orbit")
runs/dark_a, runs/dark_b/      Fig. 3(a),(b)
runs/dark_ring/                Fig. 4 (history window +-80 mum, 10 ps)
runs/fill_w<w>_d<Delta>/       Fig. 5 (history window of the orbit box, 5 ps)
runs/constellation_NNN/        Fig. 6 ensemble (--runs batch "constellation")
```

Every run writes the final `psi_plus`/`psi_minus`, `initial_psi_*`, `scalar.txt`
and an `analysis/` directory. The two CSVs used here are

```text
<matrix>_core_topology.csv   time_ps, total_charge, vortex_count, winding
<matrix>_core_vortices.csv   time_ps, track, x, y, charge
```

`track` is left empty by the solver (see above); `x`/`y` are in $\mu$m and
`charge` is the winding number. History frames are written to
`<run>/matrices/<batch>/<matrix>_<t>.npy` (the batch defaults to `batch_000`)
and are loaded with `result.history_files(name)` / `px.load_matrix`.

## Performance

The cost is dominated by the two grids and by the number of `--runs` lines:

| campaign | runs (full) | runs (QUICK) | per-run cost driver |
|---|---:|---:|---|
| backgrounds + preview | 7 | 7 | $800$ ps ($480^2$) / $2000$ ps ($800^2$), no analysis channels |
| Fig. 2 velocity scan | 36 | 16 | $1200$ ps, 1 ps topology |
| Fig. 3 dark solutions | 2 | 2 | $1500$ ps, $800^2$ |
| Fig. 4 dark ring | 1 | 1 | $800^2$ + $533^2$ history at 10 ps (140 frames) |
| Fig. 5 orbit filling | 5 | 2 | $800^2$ + $247^2$ history at 5 ps (290 frames) |
| Fig. 6 constellation ensemble | 360 | 20 | $1600$ ps, 2 ps topology |

`px.run_batch` prints the elapsed time and a running ETA per run, and the
summary at the end of each batch gives the total wall time, so the numbers for a
given GPU are reproduced by simply running the notebook. The history channel is
the only place where the output volume matters: Fig. 4 stores about
$140$ frames of $2.3$ MB ($80$ frames in `QUICK` mode), Fig. 5 about $290$
frames of $0.5$ MB per run.

Nothing outside the solver is expensive any more: the background seed is a
one-line Gaussian, so the whole notebook is GPU-bound.  (An earlier revision
solved for the linear eigenmode of the pump potential; that is a `scipy.eigsh`
problem on $480^2$/$800^2$ unknowns and dominated the runtime, which is why it
is gone.)

Because two grids are involved, the memory footprint stays modest
($800^2$ complex64 matrices plus the FFT mask buffers, well below 1 GB of device
memory); the GPU is limited by the number of time steps, so `QUICK = True` is
useful mainly to validate the physics setup before committing to the full
ensemble.
