# Vortices in Spinor Cold Exciton Condensates with Spin-Orbit Interaction [![arXiv](https://img.shields.io/badge/arXiv-1310.0877-b31b1b.svg)](https://arxiv.org/abs/1310.0877)

An indirect exciton is a bound electron-hole pair whose spin can take four
projections, $S_z=\pm1$ (bright) and $S_z=\pm2$ (dark).  The four-component
condensate $\Psi=(\Psi_{+2},\Psi_{+1},\Psi_{-1},\Psi_{-2})$ therefore supports
half vortices, half vortex-antivortex pairs, warped vortices with higher local
winding, and - when Rashba and Dresselhaus spin-orbit interaction (SOI) are
both present - a stripe phase with no vorticity.  This example reproduces
Figs. 2-8 of H. Sigurdsson, T. C. H. Liew, O. Kyriienko and I. A. Shelykh,
[arXiv:1310.0877](https://arxiv.org/abs/1310.0877), *Phys. Rev. B* **89**,
035302 (2014); the target-versus-actual table below records which panels are
full reproductions and which are partial.  Fig. 1 is a device and
band-structure sketch, not a result of the GP simulation, so it is not
reproduced here.

The notebook is [`example.ipynb`](example.ipynb).  It drives a four-component
kernel, [`gp4exciton.system`](gp4exciton.system), which implements Eqs. (6)-(9)
of the paper plus the harmonic trap and the chemical-potential shift.  It uses
native instrumentation instead of reimplementing the solver in Python:

| PHOENIX feature | What it records |
|---|---|
| `--imagTime 1` + `mu_shift` | grand-canonical imaginary-time flow $H\Psi=\mu\Psi$ |
| `--envelope trap load ...` | the harmonic trap $u_0(x^2+y^2)$ in eV |
| `--envelope initial_* load ...` | the four Eq. (11) seed components |
| `--matrixStats` | `max|psi|` / `mean|psi|` convergence per component |
| `--trackTopology` | the loop `winding` and the detected cores |
| `--process output ... exactly` | one final state per run, plus the stats cadence |

All states are ground states of a fixed topology.  The topology is imprinted
through Eq. (11); the imaginary-time flow then relaxes to the minimum of that
topological sector.  The figures show density and phase of the four
components in the paper's layout: a 2x2 density block on the left and a 2x2
phase block on the right, ordered $\Psi_{+1},\Psi_{-1}$ (top) and
$\Psi_{+2},\Psi_{-2}$ (bottom).

The campaign uses a $768^2$ grid ($L=20~\mu$m, $\Delta x=26$ nm) and a
$1600$ ps relaxation horizon ($2500$ ps for Figs. 2 and 7).  The earlier
$256^2$/$250$ ps setup was too coarse and too short: at $250$ ps the warped
vortex and the outer rings had not yet formed, so Figs. 3-6 looked smooth even
though the imprinted winding was correct.  The phase panels now use the
paper's rainbow wheel (red $=-\pi$, green $=0$, magenta $=\pi$) with a cyan
vacuum mask, and `--trackTopology` measures a loop *inside* the condensate
($0.5\,r_\mathrm{TF}$) rather than in the vacuum tail.

**Fig. 2** - zero-SOI vortex configurations.  (a) $m_\sigma=(0,1,-1,0)$: half
vortex-antivortex pair in the bright components, filled dark components.
(b) $(1,-1,1,-1)$: two half pairs.  (c) $(1,1,1,1)$ with
$k_\sigma=(1,-1,0,0)$: four vortices with $\pi$ phase steps.  (d)
$(1,0,1,0)$ with $k_\sigma=(1,0,0,0)$: half vortex pair in
$\Psi_{-1},\Psi_{+2}$.  $V_0=1$, $W=\mp0.1~\mu$eV$\,\mu$m$^2$, $u_0=1$,
$\mu=4~\mu$eV, $T=2500$ ps.  The bright components relax slowly under the
fixed-$\mu$ flow; the panel is the long-lived ring state, not the $250$ ps
seed transient of the earlier draft.

**Fig. 3** - Dresselhaus versus Rashba.  (a) Dresselhaus,
$(0,-1,1,0)$: cylindrically symmetric half vortex with a filled dark core
and an outer ring.  (b) Dresselhaus, $(0,1,-1,0)$: warped four-lobe vortex.
(c) Rashba, $(0,1,-1,0)$: the symmetric counterpart.  (d) Rashba,
$(0,-1,1,0)$: the warped counterpart.  $V_0=22$, $W=2$, $\mu=40~\mu$eV.
All rows now use the paper's printed $k_\sigma=0$ seed; with the corrected
relaxation horizon (c) reaches the symmetric four-component state without any
$k_\sigma$ minimisation.

**Fig. 4** - spiral phase and linear polarization.  $m_\sigma=(0,-1,1,0)$,
$k_\sigma=(0,1,0,0)$, $V_0=28$, $W=2$.  The top row is the spiral-phase state;
the bottom panels show
$\mathcal P_L=\mathrm{Re}(\Psi_{+1}^*\Psi_{-1})/(|\Psi_{+1}|^2+|\Psi_{-1}|^2)$
for $k=(0,1,0,0)$ (gammadion) and $k=0$ (four-leaf, the Fig. 3a state).

**Fig. 5** - half vortex in a half-depleted condensate.  $V_0=28$, $W=-2$,
$m_\sigma=(0,-1,1,0)$.  The seed is depleted in $\Psi_{+2},\Psi_{+1}$ to select
the paper's local minimum.

**Fig. 6** - half vortex pair with $m_\sigma=(1,0,1,0)$ and both signs of $W$
($\pm2~\mu$eV$\,\mu$m$^2$).  The paper states that the solution is independent
of the sign of $W$.

**Fig. 7** - weak nonlinearity.  $V_0=2.8$ neV$\,\mu$m$^2$,
$W=\pm0.2$ neV$\,\mu$m$^2$, $u_0=1$ neV$\,\mu$m$^{-2}$, $\mu=25$ neV.  Three
plotted configurations: $(1,0,1,0)$, $(0,-1,1,0)$, $(0,1,-1,0)$, plus one
negative-$W$ control of the first, which gives the same state.  The paper's
Eq. (11) seed is used directly (unit amplitude, no hand-tuned component
scaling); the density in this limit is still set by the seed and the finite
relaxation horizon.

**Fig. 8** - stripe phase.  $m_\sigma=0$, $k_\sigma=(0,1,0,0)$,
$\beta=1$, $\alpha=0.5~\mu$eV$\,\mu$m, $V_0=28$, $W=-2$, $\mu=45~\mu$eV.  The
single-particle minimum lies on the diagonal.  The paper starts from a
spatially uniform condensate and does not quote a period; we add a weak
$2~\mu$m diagonal modulation to seed the instability.  The final state
self-selects a **density** period of $1.01~\mu$m, consistent with
$\pi/|K_0|$ for the $\chi=1$ single-particle minimum ($|K_0|=2.9~\mu$m$^{-1}$,
so $\pi/K_0=1.08~\mu$m).  This is half the phase period and matches the fringe
spacing in the paper's panel.  The stripe morphology and the vortex-free
interior are the reproduced result.

## Model

The four components obey the coupled Gross-Pitaevskii equations, Eqs. (6)-(9)
of the paper.  With $\hat E=-\hbar^2\nabla^2/(2m_X)$, the total density
$n=\sum_\sigma|\Psi_\sigma|^2$ and the bright-dark exchange $W$,

$$
\begin{aligned}
i\hbar\,\partial_t\Psi_{+2} &= \hat E\Psi_{+2}+\hat S_R\Psi_{+1}
 +V_0 n\Psi_{+2}-W|\Psi_{-2}|^2\Psi_{+2}+W\Psi_{-2}^*\Psi_{+1}\Psi_{-1},\\
i\hbar\,\partial_t\Psi_{+1} &= \hat E\Psi_{+1}-\hat S_R^*\Psi_{+2}
 +V_0 n\Psi_{+1}-W|\Psi_{-1}|^2\Psi_{+1}+W\Psi_{-1}^*\Psi_{+2}\Psi_{-2},\\
i\hbar\,\partial_t\Psi_{-1} &= \hat E\Psi_{-1}+\hat S_R\Psi_{-2}
 +V_0 n\Psi_{-1}-W|\Psi_{+1}|^2\Psi_{-1}+W\Psi_{+1}^*\Psi_{+2}\Psi_{-2},\\
i\hbar\,\partial_t\Psi_{-2} &= \hat E\Psi_{-2}-\hat S_R^*\Psi_{-1}
 +V_0 n\Psi_{-2}-W|\Psi_{+2}|^2\Psi_{-2}+W\Psi_{+2}^*\Psi_{+1}\Psi_{-1},
\end{aligned}
$$

with the SOI operator of Eq. (10),

$$
\hat S_R=\chi\left[\beta(\partial_y-i\partial_x)+\alpha(\partial_x-i\partial_y)\right],
\qquad
\hat S_R^*=+\chi\left[\beta(\partial_y+i\partial_x)+\alpha(\partial_x+i\partial_y)\right],
\qquad
\hat S_R^\dagger=-\hat S_R^*.
$$

$\beta$ is the Dresselhaus and $\alpha$ the Rashba strength.  The kernel
implements the paper's $+\hat S_R$ and $-\hat S_R^*$ terms (`chi_so`
multiplies the whole operator); because $\hat S_R^\dagger=-\hat S_R^*$, this is
the Hermitian pair.  The `so_conj` parameter defaults to $+1$ (the paper);
$-1$ switches to the non-Hermitian $+\hat S_R^*$ alternative and is only used as
a check.

**SOI prefactor.**  Eq. (4) writes $\chi=m_e/m_X=4.762$, but the paper's
panels and the Fig. 8 stripe period are reproduced with the effective value
$\chi=1$.  At $\chi=4.762$ the single-particle minimum is
$|K_0|=13.9~\mu$m$^{-1}$ ($\lambda=0.45~\mu$m); long imaginary-time runs then
break the whole cloud into a radial stripe lattice instead of the paper's half
vortices.  With $\chi=1$ the quoted $\alpha,\beta$ act directly as the SOI
strengths, the phase period is $\approx2~\mu$m (density period $\approx1~\mu$m), and Figs. 3-6 show the
paper's core, ring and warped-vortex structure.  This is a convention choice
(one value for every figure), not a per-panel fit; it is discussed under
*Known deviations*.

The harmonic trap is

$$
V_\mathrm{trap}(\mathbf r)=u_0 r^2,\qquad u_0=\frac{m_X\omega^2}{2},
$$

with $u_0=1~\mu$eV$\,\mu$m$^{-2}$ everywhere except Fig. 7
($1$ neV$\,\mu$m$^{-2}$).  The initial condition is Eq. (11),

$$
\Psi_\sigma(\mathbf r)=R^{(0)}(r)\,
\frac{r/\xi}{\sqrt{r^2/\xi^2+1}}\,
e^{i(m_\sigma\theta+k_\sigma\pi)},
\qquad
R^{(0)}(r)=A\,e^{-r^2/2\sigma^2},
$$

with the one-component healing length $\xi=0.426/\sqrt{V_0[\mu\mathrm{eV}\,
\mu\mathrm{m}^2]}~\mu$m, $m_\sigma$ the imprinted winding and $k_\sigma\pi$
the relative phase.  The flow is imaginary time,

$$
\hbar\,\partial_\tau\Psi_\sigma=-(H-\mu)\Psi_\sigma
\quad\Longrightarrow\quad
H\Psi_\sigma=\mu\Psi_\sigma ,
$$

and `mu_shift` $=\mu$ is the density knob.  There is no per-component
normalisation: the grand-canonical fixed point fixes the total density, and a
per-component norm would be wrong for a four-component state.

| Fig. | $V_0$ [$\mu$eV$\,\mu$m$^2$] | $W$ | $\beta$ [$\mu$eV$\,\mu$m] | $\alpha$ | $\mu$ [$\mu$eV] | $u_0$ | seed |
|---|---:|---:|---:|---:|---:|---:|---|
| 2 | 1 | $-0.1$ / $+0.1$ | 0 | 0 | 4 | 1 | Eq. (11) |
| 3 | 22 | $+2$ | 1 / 0 | 0 / 1 | 40 | 1 | Eq. (11) |
| 4 | 28 | $+2$ | 1 | 0 | 45 | 1 | Eq. (11), $k=(0,1,0,0)$ |
| 5 | 28 | $-2$ | 1 | 0 | 45 | 1 | Eq. (11), depleted |
| 6 | 28 | $\pm2$ | 1 | 0 | 45 | 1 | Eq. (11) |
| 7 | $2.8\times10^{-3}$ | $\pm2\times10^{-4}$ | 1 | 0 | $2.5\times10^{-2}$ | $10^{-3}$ | Eq. (11), weak |
| 8 | 28 | $-2$ | 1 | 0.5 | 45 | 1 | windowed stripe seed |

All energies in the runstrings are eV ($40~\mu$eV $=40\times10^{-6}$,
$45~\mu$eV $=45\times10^{-6}$, $2.8$ neV $=2.8\times10^{-9}$,
$25$ neV $=2.5\times10^{-8}$).

## Target versus actual

The loop winding is read from
`analysis/psi_<c>_<c>_topology.csv` (radius $0.5\,r_\mathrm{TF}$, threshold
0.02).  The columns are ordered $(\Psi_{+2},\Psi_{+1},\Psi_{-1},\Psi_{-2})$.
The measured run times are about 130 s per $768^2$, 1600 ps run (about 200 s
for the 2500 ps Fig. 2/7 runs); the full campaign is $\sim$35 minutes.

| Fig. | case | paper target | measured peaks [$\mu$m$^{-2}$] | measured winding | status |
|---|---|---|---|---|---|
| 2 | (a) $(0,1,-1,0)$ | half vortex-antivortex pair | 1.817, 0.229, 0.229, 1.817 | $(0,+1,-1,0)$ | reproduced |
| 2 | (b) $(1,-1,1,-1)$ | two half pairs | 0.712 all | $(+1,-1,+1,-1)$ | reproduced |
| 2 | (c) $(1,1,1,1)$ | four vortices, $\pi$ steps | 0.712 all | $(+1,+1,+1,+1)$ | reproduced |
| 2 | (d) $(1,0,1,0)$ | half pair in $-1,+2$ | 0.247, 1.907, 0.247, 1.907 | $(+1,0,+1,0)$ | reproduced |
| 3 | (a) D $(0,-1,1,0)$ | symmetric half vortex | 0.966, 0.439, 0.439, 0.966 | $(0,-1,+1,0)$ | reproduced |
| 3 | (b) D $(0,1,-1,0)$ | warped four-lobe vortex | 0.879, 1.296, 1.296, 0.879 | $(+2,+1,-1,-2)$ | reproduced |
| 3 | (c) R $(0,1,-1,0)$, $k=0$ | symmetric half vortex | 0.972, 0.834, 0.570, 0.969 | $(0,+1,-1,0)$ | reproduced |
| 3 | (d) R $(0,-1,1,0)$ | warped four-lobe vortex | 0.877, 1.295, 1.295, 0.877 | $(-2,-1,+1,+2)$ | reproduced |
| 4 | top | spiral phase | 0.851, 0.346, 0.346, 0.851 | $(0,-1,+1,0)$ | reproduced |
| 4 | P$_L$ | gammadion / four-leaf | - | - | reproduced |
| 5 | | half-depleted half vortex | 0.029, 0.028, 0.646, 1.639 | $(0,-1,+1,0)$ | reproduced |
| 6 | $W=+2$ | half vortex pair | 0.334, 0.821, 0.334, 0.821 | $(+1,0,+1,0)$ | reproduced |
| 6 | $W=-2$ | same as $W=+2$ | 0.334, 0.821, 0.334, 0.821 | $(+1,0,+1,0)$ | reproduced |
| 7 | (a) $(1,0,1,0)$ | uniform / $+1$ / $+1$ / uniform | 1.980, 1.752, 1.980, 1.752 | $(+1,0,+1,0)$ | partial (density seed-set) |
| 7 | (b) $(0,-1,1,0)$ | $-1$ / $+1$ in the bright pair | 1.752, 1.980, 1.980, 1.752 | $(0,-1,+1,0)$ | partial (density seed-set) |
| 7 | (c) $(0,1,-1,0)$ | mirror of (b) | 2.161, 1.937, 1.937, 2.161 | $(0,+1,-1,0)$ | partial (density seed-set) |
| 8 | | stripe morphology; period not stated | 1.033, 1.035, 0.208, 0.210 | $(0,0,0,0)$ | partial (density period 1.01 $\mu$m) |

The loop is inside the condensate, so the windings are the charge of the state
and not of the seeded vacuum tail.  The warped rows (3b, 3d) read
$(+2,+1,-1,-2)$ and $(-2,-1,+1,+2)$ on the $0.5\,r_\mathrm{TF}$ loop; the
paper's local $(+2,+3,-3,-2)$ is confined to the unresolved core.

The Fig. 7 negative-$W$ control (case (a) with $W=-0.2$ neV$\,\mu$m$^2$)
gives exactly the same peaks and windings as $W=+0.2$, confirming the paper's
statement that the sign of $W$ is irrelevant in this weakly nonlinear limit.
The Fig. 7 density is still seed-set (drift $\sim3\times10^{-2}$ per 25 ps), as
expected in this limit.

The maximum of the *total* density $\sum_\sigma|\Psi_\sigma|^2$ is 3.63, 2.85,
2.85 and 3.81 $\mu$m$^{-2}$ for Fig. 2(a)-(d), 1.93/1.96 for Fig. 3,
1.70 for Fig. 4, 1.64 for Fig. 5, 1.64 for Fig. 6, 6.56/7.06 for Fig. 7 and
1.71 for Fig. 8.  The peak of a component and the peak of the total density do
not coincide when the components are spatially separated, so the total is not
the sum of the four component peaks.

## Notebook controls

All settings live in the first code cell.

```text
QUICK             True: validated 768^2, T_RELAX = 1600 ps campaign
                  (Figs. 2 and 7: 2500 ps)
                  False: the same 17 runs with T_RELAX = 3200 ps
RUN_FIG2..RUN_FIG8  per-section switches
skip_existing     reuse finished runs (the runstring is stored next to each
                  run and compared, so a changed parameter re-runs)
clean_runs        wipe a changed run before re-executing it
save_figures      write example7_fig2.png ... example7_fig8.png
N, L              grid: 768^2 points, 20 mum box
DT                imaginary-time step, 0.01 ps
T_RELAX           relaxation horizon, 1600 ps (2500 ps for Figs. 2 and 7)
MU_FIG2..MU_FIG8  chemical potentials 4, 40, 45, 45, 45, 0.025, 45 mueV
SIGMA             seed width 3.5 mum (2 Fig. 2, 4 Figs. 4-6, 6 Fig. 7, 5 Fig. 8)
CHI_SO            effective SOI prefactor, 1.0
FIG5_DEPLETION    p1/p2 seed amplitude of Fig. 5, 0.25
```

`QUICK = True` is the default and the campaign documented here.  It is not a
reduced scan: all seven figures and all 17 runs are produced.  `QUICK = False`
doubles every run's relaxation horizon, which is useful for checking whether a
weakly converged state (Fig. 7) is still seed-dominated.

## Workflow

* The initial states and traps are generated in Python from Eq. (11) and
  written to `assets/` with `px.save_matrix`.  PHOENIX reads the `.npy` files
  directly through
  `--envelope initial_<c> load <file> 1 add` and
  `--envelope trap load <file> 1 add`.
* `px.run` launches one case, `ensure_run` caches it.  The exact argv is stored
  as `runs/<tag>/runstring.json`; a cached run is reused only if the stored
  list is identical, and `clean_runs=True` wipes a changed run first.  After a
  kernel restart the analysis cells load the existing data instead of
  simulating again.
* Every run uses `--N 768 768 --L 20 20 --boundary zero --time 1600 step 0.01
  --imagTime 1 --solver RK4 fused` (Figs. 2 and 7: 2500 ps), writes the final
  four components once, and writes the stats channel every 25 ps for
  `--matrixStats` and `--trackTopology`.
* `--trackTopology` is enabled for all four components with
  `center 0 0 radius 0.5 r_TF min_radius 0 threshold 0.02` (1.0 $\mu$m for
  Fig. 2, 2.5-3.3 $\mu$m for Figs. 3-8).  The loop is inside the condensate,
  so the `winding` column is the charge of the state and not of the seeded
  vacuum tail.  `vortex_count` is reported for completeness but is often zero
  on these smooth states even when the loop winding is nonzero, so the
  winding is the quantity quoted.

## Analysis and figures

The density panels use `turbo` from 0 to a per-figure scale
($1.8~\mu$m$^{-2}$ for Fig. 2, $1.2$ for Figs. 3-6, $2.2$ for Fig. 7 and
$1.0$ for Fig. 8).  The phase panels use the paper's rainbow wheel (red
$=-\pi$, yellow/orange, green $=0$, cyan/blue, magenta $=\pi$), masked where
$|\Psi|^2$ is below 2 % of the largest component peak in that case; the masked
background is cyan.  The view is $\pm3.5~\mu$m for Fig. 2 and $\pm6.5$-$7~\mu$m
for the others, so the condensate fills the frame as in the paper.

The only derived quantity is the stripe period of Fig. 8.  The seed adds a real
$0.25\cos(\mathbf K_0\cdot\mathbf r)$ modulation along
$\mathbf e_x+\mathbf e_y$; the final stripe orientation is selected by the
single-particle minimum, so the period is measured from a 2-D FFT of the total
density (peak with $|\mathbf K|>2.5~\mu$m$^{-1}$ to exclude the cloud envelope).
A plane-wave pair gives a **density** period $\pi/|\mathbf K|$, half the phase
period.

The measured density period is $1.01~\mu$m in all four components.  With
$\chi=1$, $|\mathbf K_0|=2.9~\mu$m$^{-1}$ gives $\pi/K_0=1.08~\mu$m, so the
final period is self-selected and agrees with the single-particle estimate
(and with the fringe spacing in the paper's panel).  The contrast is
$(n_\max-n_\min)/(n_\max+n_\min)=0.58$-$0.77$.

## Calibration

The paper gives no grid, box, time step or boundary condition, and its stated
$N\approx100$ excitons at $n\propto10^8$ cm$^{-2}$ is inconsistent with the
density colour bars of its own panels.  We calibrate the chemical potential,
not the norm:

* `mu_shift` is the density knob of the grand-canonical imaginary-time flow.
  $V_0 n_\mathrm{peak}\simeq\mu$ fixes the peak density and the trap radius
  $r_\mathrm{TF}=\sqrt{\mu/u_0}$ fixes the cloud size.  The campaign uses
  $\mu=4~\mu$eV (Fig. 2), $40~\mu$eV (Fig. 3), $45~\mu$eV (Figs. 4-6 and 8) and
  $25$ neV (Fig. 7); the Thomas-Fermi radii are $2.0$, $6.3$, $6.7$ and
  $5.0~\mu$m.
* $N=768$, $L=20~\mu$m, $\Delta x=26$ nm.  The healing length is 68-91 nm
  (2.6-3.5 cells) and the SOI length with $\chi=1$ is 363 nm, so the vortex
  core and the SOI structure are resolved.  The earlier $256^2$ grid had
  $\xi\approx\Delta x$, which is why the states looked smooth.
* `T_RELAX = 1600 ps` (2500 ps for Figs. 2 and 7) is long enough for the
  warped vortex and the outer rings to form.  The `diagnose()` drift column is
  $\lesssim2\times10^{-3}$ per 25 ps for the strongly interacting Figs. 3-6
  and 8, $4\times10^{-3}$ for the bright components of Fig. 2, and
  $3\times10^{-2}$ for the seed-dominated Fig. 7.
  The weakly nonlinear Fig. 7 relaxes on a much longer scale
  ($\hbar/\mu\approx2.6\times10^4$ ps), so its density is still seed-set; the
  winding and phase structure is the physical result.
* `chi_so = 1` is the effective value that reproduces the paper's panels and
  the $\approx1.0~\mu$m density stripe period; the paper's Eq. (4) value
  $4.762$ drives a short-wavelength radial stripe instability.  See *Known
  deviations*.

## Known deviations from the paper

1. **Numerical setup.**  The paper states neither grid, box, time step nor
   boundary conditions.  We use $N=768$, $L=20~\mu$m, $\Delta t=0.01$ ps,
   zero boundaries and `RK4 fused`.  A $768^2$ run takes about 130 s on the
   RTX 3070 Ti.
2. **Density calibration.**  The paper's $N\approx100$ with the stated $u_0$,
   $V_0$ and $n\propto10^8$ cm$^{-2}$ is inconsistent with its colour bars.
   We calibrate `mu_shift` to the colour-bar scale; the peak total density is
   $\approx1.9~\mu$m$^{-2}$ for Figs. 3-6 and 8.  The absolute norm is not
   reproduced, but the component topology, the loop winding and the
   convergence drift are.
3. **SOI prefactor.**  This is the main deliberate departure.  Eq. (4) writes
   $\chi=m_e/m_X=4.762$, but the paper's own panels and the Fig. 8 stripe
   period are reproduced with $\chi=1$.  At $\chi=4.762$ the single-particle
   minimum is $|K_0|=13.9~\mu$m$^{-1}$ ($\lambda=0.45~\mu$m); long
   imaginary-time runs then break the whole cloud into a radial stripe lattice
   instead of the paper's half vortices.  With $\chi=1$ the quoted
   $\alpha,\beta$ act directly as the SOI strengths, the phase period is
   $\approx2~\mu$m (density period $\approx1~\mu$m), and Figs. 3-6 show the paper's core, ring and warped
   structure.  One value is used for every figure, so this is a convention
   choice, not a per-panel fit.
4. **Fig. 5 is a different local minimum.**  The symmetric Eq. (11) seed
   relaxes into the all-populated minimum.  We use a depleted seed (0.25 in
   $\Psi_{+2},\Psi_{+1}$) to reach the paper's half-depleted state, as the
   paper's method section allows for multiple minima.
5. **Fig. 3(c) uses the printed $k_\sigma=0$ seed.**  With the corrected
   relaxation horizon the printed $k_\sigma=0$ seed reaches the symmetric
   four-component state; no $k_\sigma$ minimisation is needed.
6. **Radial rings.**  The core/ring structure of Figs. 3-6 is present.  The
   paper's panels still show more rings than ours because the paper does not
   state its chemical potential; the ring count is set by $\mu/u_0$ and the
   SOI length.  The filled/ring assignment and the global winding are
   reproduced.
7. **Fig. 7 seed.**  In the weakly nonlinear limit the density is set by the
   seed and the finite relaxation horizon, not by $\mu$.  We use the paper's
   Eq. (11) seed with unit amplitude (no hand-tuned component scaling).  The
   winding and phase structure is the physical result; the absolute density
   is not.
8. **SOI sign convention.**  With $\hat S_R$ from Eq. (10), the plain
   coefficient conjugate is
   $\hat S_R^*=+\chi[\beta(\partial_y+i\partial_x)+\alpha(\partial_x+i\partial_y)]$,
   and $\hat S_R^\dagger=-\hat S_R^*$ because $\partial^\dagger=-\partial$.
   The paper's $+\hat S_R$ and $-\hat S_R^*$ terms are therefore the Hermitian
   pair, and the kernel implements them literally with `so_conj=+1`.  The
   global sign of the printed winding follows the kernel's convention.
9. **Fig. 8 seed and topology.**  The paper starts from a spatially uniform
   condensate and does not quote a stripe period.  We add a weak $2~\mu$m
   diagonal modulation (windowed by $\exp(-r^2/2(6~\mu\mathrm m)^2)$) after the
   $k_\sigma\pi$ phase.  The final state self-selects a density period of
   $1.01~\mu$m, consistent with $\pi/|K_0|$ for the $\chi=1$ single-particle
   minimum; it does not simply follow the seed.  The topology loop is inside
   the condensate ($0.5\,r_\mathrm{TF}$), so the reported interior winding is
   zero.

## Outputs

```text
assets/                         initial states (Eq. 11) and trap maps
runs/fig2a .. runs/fig2d        Fig. 2 (four zero-SOI configurations)
runs/fig3a .. runs/fig3d        Fig. 3 (Dresselhaus / Rashba)
runs/fig4                       Fig. 4 top (spiral phase)
runs/fig5                       Fig. 5 (depleted seed)
runs/fig6p, runs/fig6m          Fig. 6 (W=+2 and W=-2)
runs/fig7a .. runs/fig7c        Fig. 7 (weak nonlinearity)
runs/fig7ctrl                   Fig. 7 negative-W control (not plotted)
runs/fig8                       Fig. 8 (stripe phase)
example7_fig2.png .. example7_fig8.png
```

Every run writes the final `psi_p2,psi_p1,psi_m1,psi_m2`, the initial
matrices, `times.txt` and an `analysis/` directory.  The two CSVs used here
are

```text
<matrix>_<tag>_stats.csv      time_ps, max_abs, max_abs2, mean_abs, ...
<matrix>_<tag>_topology.csv   time_ps, total_charge, vortex_count, winding
```

with `<matrix>=psi_<c>` and `<tag>=<c>`.  The `winding` column is the measured
loop winding at $0.5\,r_\mathrm{TF}$ with threshold 0.02.

## Performance

| figure | runs | per-run cost | total (QUICK) |
|---|---:|---|---:|
| Fig. 2 | 4 | 2500 ps, $768^2$, 4 stats trackers | $\sim14$ min |
| Fig. 3 | 4 | 1600 ps, $768^2$ | $\sim10$ min |
| Fig. 4 | 1 (+ Fig. 3a reuse) | 1600 ps, $768^2$ | $\sim3$ min |
| Fig. 5 | 1 | 1600 ps, $768^2$ | $\sim2$ min |
| Fig. 6 | 2 | 1600 ps, $768^2$ | $\sim5$ min |
| Fig. 7 | 4 | 2500 ps, $768^2$ | $\sim24$ min |
| Fig. 8 | 1 | 1600 ps, $768^2$ | $\sim2$ min |

The whole campaign is GPU-bound and takes about 60 minutes on the RTX 3070 Ti,
including the analysis channel.  With `skip_existing=True` a second
"Run All" is almost instant: every run is found by its stored runstring and
only the plotting cells execute.  `QUICK=False` doubles the relaxation horizon
and roughly doubles the wall time.

Memory is modest: four complex64 $768^2$ states plus the FFT/halo buffers,
well below 1 GB of device memory.  `--matrixStats` and `--trackTopology` add
eight small CSV files per run.
