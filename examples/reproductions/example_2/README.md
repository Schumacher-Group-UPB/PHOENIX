# Algorithm-Assisted Localization of Exceptional Points in Reservoir-Coupled Polariton Condensates

This section investigates the localization of exceptional points (EPs) in reservoir-coupled polariton condensates, leveraging PHOENIX's computational efficiency. Exceptional points are singularities in non-Hermitian systems where eigenvalues and eigenvectors coalesce, enabling unique phenomena like loss-induced transparency and unidirectional invisibility. These points, particularly in nonlinear systems, present challenges for precise localization due to the coupling of mode gain, loss, and energy through nonlinearities. To simulate the dynamics of the polariton condensate under non-resonant excitation, we solve the following form of the Gross-Pitaevskii model with the phenomenological extension of an excitonic reservoir:

$$
\partial_t\psi= \frac{-i}{\hbar}\biggl(-\frac{\hbar^2}{2m}\nabla^2+V(x,y)+g|\psi|^2+g_\mathrm{r} n + \frac{i\hbar}{2} [Rn-\gamma] \biggr) \psi,
$$
$$
\partial_t n = P(x,y) - (\gamma_\mathrm{r}+R|\psi|^2)n.
$$

Here $m=0.5\cdot 10^{-4}m_\mathrm{e}$ defines the effective polariton mass, $\gamma=0.16~\mathrm{ps^{-1}}$ the polariton loss rate and $\gamma_\mathrm{r}=1.5\gamma$ the reservoir loss rate, $g=6~\mathrm{\upmu eV\upmu m^2}$ the polariton-polariton and $g_\mathrm{r}=2g$ the polariton-exciton interaction strength, and $R = 0.01 \mathrm{ps^{-1}\upmu m^2}$ the condensation rate.

A second-order exceptional point is studied in a double-well potential described by:

$$
V(x, y) = V_1 f_V(x-x_1, w_v) + V_2 f_V(x-x_2, w_v),
\qquad
f_V(\mathbf r, w) = \exp\left[-\left(\frac{\mathbf r^2}{w^2}\right)^2\right],
$$

where the wells are separated by $d=4~\upmu\text{m}$ and $w_v=1.5~\upmu\text{m}$. The well depths are $V_1 = -2.2~\text{meV}$ (left) and $V_2 = -2.0~\text{meV}$ (right). Nonresonant excitation is applied via an exponentially localized pump:

$$
P(x, y) = P_1 f_P(x-x_1, w_p) + P_2 f_P(x-x_2, w_p),
\qquad
f_P(\mathbf r, w) = \exp\left(-\frac{|\mathbf r|}{w^2}\right),
$$

where $w_p = 1~\upmu\text{m}$. The left pump is fixed at $P_1 = 12~\mathrm{ps^{-1}\upmu m^{-2}}$ and the right pump $P_2$ is varied. By gradually increasing $P_2$, the exceptional point is traced, showcasing condensation dynamics, mode-energy bifurcation, and the characteristic condensation switch-off near the EP. The EP is localized by a one-dimensional optimizer on $P_2 = [0, 20]~\mathrm{ps^{-1}\upmu m^{-2}}$.

![example2_overview_tc2.png](example2_overview_tc2.png)

The figure shows:
(a) Spatial distribution of the pump intensity in $\mathrm{ps^{-1}\upmu m^{-2}}$.
(b) Double-well potential distribution in $\mathrm{meV}$.
(c) Integrated density of polariton modes and mode-energy bifurcation at the exceptional point. Insets show bonding and antibonding modes localized in the wells.
(d) Algorithm-assisted localization of the exceptional point with increasing iterations marked by progressively lighter colors.

## Initial condition

The initial condensate is the second-lowest eigenstate of the linear Hamiltonian
(the periodic 2D Laplacian plus the double-well potential), scaled by 75 as in
`example.m`. The reservoir starts at zero and the pump enters as a source term;
loading the pump directly into the condensate instead produces a strong
transient and, for the deeper left well, a numerical instability.

## Notebook controls

All settings live in the first code cell.  The analysis window is defined
relative to `t_end`, so changing the run length rescales the transient, the
cost/spectrum window, the output cadence, and the preview together:

```text
t_end             total simulation time
sample_fraction   analysis starts at t_end * sample_fraction   (default 2/3)
sample_after      t_end * sample_fraction
analysis_window   t_end - sample_after
fft_samples       number of samples in the native tfft window  (default 2000)
sampling_rate     analysis_window / fft_samples
cut_window        fft_samples
window_percent    central fraction for the tfft/history window (default 0.5)
preview_fraction  preview length relative to t_end             (default 1/6)
preview_time      t_end * preview_fraction
history_frames    history cadence = analysis_window / history_frames
history_step      analysis_window / history_frames
```

Fast switches:

| setting | meaning |
| --- | --- |
| `QUICK` | `True` uses `t_end=1500 ps` and `n_scan=9` for a smoke test |
| `n_scan` | number of $P_2$ points in the scan (default 45) |
| `pump_max` | largest $P_2$ (default 15) |
| `skip_existing` | reuse finished runs with an identical runstring |
| `clean_runs` | wipe a changed run directory before re-executing it |
| `make_animation` | export the optional preview MP4 |
| `RUN_OPTIMIZATION` | run the bounded EP search |

The full scan is 45 points between $P_2=0$ and $P_2=15$ with
$t_\mathrm{end}=3000$ ps.  `QUICK=True` switches to 9 points and
$t_\mathrm{end}=1500$ ps; because every derived time is relative to `t_end`,
the analysis window and cadence follow automatically.

## Workflow

The notebook uses the thin `pyphoenix` wrapper:

* `px.run` launches the short preview and the optional optimizer evaluations.
* `px.run_batch` writes one `--runs` spec for the scan and launches it as a
  single PHOENIX process.
* `px.results` reads the runs back from disk; the launch objects carry no data.
* `skip_existing=True` makes the scan restart-safe and `clean_runs=True` wipes
  a run directory before a changed runstring is executed.  The notebook only
  analyses the expected first `n_scan` indices, so leftover higher-index
  directories from an earlier longer scan do not shift the curves.
* The existing `runs/scan_*` directories were produced with the previous
  mirrored well/pump assignment and pump-initial-state setup.  Their runstring
  differs, so the first execution re-runs every point; `clean_runs=True`
  removes them before launching.  Rename `runs` first if you want to keep the
  old data.

The FFT mask (`--envelope fft_mask ...` with `--fft every 1 it`) damps high-$k$
modes and is required for stability at $\Delta t=0.02$ ps.  The temporal
spectrum comes from the native `--trackCut ... tfft` tracker with
`cut_window = fft_samples` samples, starting after the transient at
$t_0=t_\mathrm{end}\cdot2/3$.  With the default settings that is 2000 samples,
i.e. 1000 ps at the 0.5 ps sampling cadence.

## Analysis and figures

For every scan point the notebook evaluates

$$
\mathcal C(P_2)=\int_{t_0}^{t_\mathrm{max}}\max_{\mathbf r}|\psi(\mathbf r,t)|^2\,dt
$$

from the full `psi_max` column of `scalar.txt`, and the left/right well
energies

$$
E_i=-\hbar\omega_i,
\qquad
S_i(\omega)=\left|\int_{t_0}^{t_\mathrm{max}}\psi(\mathbf r_i,t)e^{i\omega t}\,dt\right|^2,
$$

where $\omega_i$ is the peak of the temporal spectrum at well $i$.  A mode is
recorded only when that well is actually condensed ($\max_{\mathbf r_i}|\psi|^2>1$).
The exceptional point is the minimum of $\mathcal C(P_2)$ and the point where
the two well energies coalesce.  The optional optimizer is
`scipy.optimize.minimize_scalar(method="bounded")` on $[0,20]$ with
`xatol=0.1`, matching MATLAB's `fminbnd`.

The overview figure contains six panels:

* integrated density $\mathcal C(P_2)$ and the EP line;
* left/right mode energies and their coalescence;
* absolute mode splitting $|E_R-E_L|$;
* the $P_2$-resolved temporal spectrum, with the extracted branches overlaid;
* the left/right well occupation from the final density;
* the final $\max|\psi|^2$ after $t_0$, showing the condensation switch-off.

A second figure shows the density, phase, and temporal convergence for the
points below, at, and above the EP.  The density/phase panels zoom into the
double-well region; the time traces use the full `psi_max` series and mark
$t_0$.  The optional optimizer plots the cost along the searched path.

## Outputs

The scan writes `runs/scan_NNN/` and the summary table

```text
fft_cost_scan.txt
pump_amp  cost  energy_left_meV  energy_right_meV  left_fraction  right_fraction  last_psi_max
```

The preview writes `results_preview/` and, with `make_animation=True`, the
optional `scan_preview.mp4`.

## Performance

The full 45-point scan runs at roughly 58 s per point on an RTX 3070 Ti
($200\times200$ grid, `fp32`, 3000 ps, $\Delta t=0.02$ ps), about 45 minutes for
the scan.  `QUICK=True` (9 points at 1500 ps) is intended for a smoke test and
typically takes a few minutes on a free GPU; the exact time depends on the GPU
and its current load.  The optional optimizer
adds one full simulation per evaluation.  The existing `runs/scan_*` data can
be deleted after the corrected scan has finished if disk space is needed.
