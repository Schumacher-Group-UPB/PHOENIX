# Phase-Space Sampling and Quantum-State Tomography of Polariton Condensates with Monte Carlo Simulations

This section demonstrates how PHOENIX can analyze statistical properties of polariton condensates, including quantum coherence, using the truncated Wigner approximation (TWA). Quantum coherence provides a measure of Fock-state superpositions within the condensate, offering insights beyond traditional first- and second-order correlation functions ($g^{(1)}$ and $g^{(2)}$).

Monte Carlo methods were used to simulate stochastic differential equations incorporating quantum and classical fluctuations. PHOENIX's implementation solves these equations efficiently, allowing systematic sampling of the condensate wavefunction. 

To investigate coherence properties of polariton condensates, we solve the following form of the stochastic Gross-Pitaevskii model with the phenomenological extension of an excitonic reservoir:

$$
d\psi= \frac{-i}{\hbar}\biggl(-\frac{\hbar^2}{2m}\nabla^2+g|\psi|^2+g_\mathrm{r}n + \frac{i\hbar}{2} [Rn-\gamma] \biggr) \psi dt+ dW ,
$$
$$
\partial_t n = P(x,y) - (\gamma_\mathrm{r}+R|\psi|^2)n.
$$

Here $m= 10^{-4}m_\mathrm{e}$ defines the effective polariton mass, $\gamma=0.2~\mathrm{ps^{-1}}$ the polariton loss rate and $\gamma_\mathrm{r}=1.5\gamma$ the reservoir loss rate, $g=6~\mathrm{\upmu eV\upmu m^2}$ the polariton-polariton and $g_\mathrm{r}=2g$ the polariton-exciton interaction strength, and $R = 0.01 \mathrm{ps^{-1}\upmu m^2}$ the condensation rate. The stochastic noise term is scaled by parameter $\nu$, and correlations of the complex Wiener noise are defined as:

$$
\langle dW(\textbf{r})dW(\textbf{r'})\rangle = 0, \quad 
\langle dW(\textbf{r})dW^*(\textbf{r'})\rangle = (Rn + \gamma_\mathrm{c})\frac{\delta_{\textbf{r,r'}}}{2\Delta V}.
$$

A continuous-wave pump with a super-Gaussian profile was applied:

$$
P(\textbf{r}) = P_0 \exp\left(-\frac{\textbf{r}^4}{w_p^4}\right),
$$

where $w_p = 65~\mu\text{m}$. The simulation involved $150$ repetitions, sampling wavefunctions every $5~\text{ps}$ over $1~\text{ns}$. After convergence, key properties such as polariton excitation number, $g^{(2)}(0)$, and quantum coherence $\zeta$ were evaluated for varying pump intensities.

## TWA estimators used in the notebook

With $\psi_{\mathbf k}$ the Fourier transform of one sample, the
shot-noise-subtracted k-space occupation is

$$
b_{\mathbf k} = \left|\mathcal F[\psi]_{\mathbf k}\frac{\Delta V}{L}
                - \frac12\right|^2,
\qquad \frac{\Delta V}{L} = \frac{dx^2}{L}.
$$

The condensate modes are the disc $|\mathbf k|\le r_k$ around the origin, where
$r_k$ is the radius at which $\langle n_{\mathbf k}\rangle$, scanned outward from
the centre, falls below `mode_threshold`. With $N_p$ modes in the disc,

$$
n_c = \frac1{N_p}\sum_{|\mathbf k|\le r_k}\left(\langle b_{\mathbf k}\rangle-\frac12\right),
$$

$$
(\Delta n_c)^2 = \frac1{N_p}\left[
  \sum_{|\mathbf k|\le r_k}\left(\langle b_{\mathbf k}^2\rangle-\langle b_{\mathbf k}\rangle\right)
  - \sum_{|\mathbf k|\le r_k}\left(\langle b_{\mathbf k}\rangle-\frac12\right)^2
\right],
$$

$$
\alpha_0^2 = \sqrt{n_c^2+n_c-(\Delta n_c)^2},\qquad
\bar n = n_c-\alpha_0^2,
$$

$$
g^{(2)} = 1+\frac{(\Delta n_c)^2-n_c}{n_c^2},\qquad
g^{(2)}_\mathrm{an} = 2-\left(1+\frac{\bar n}{\alpha_0^2}\right)^{-2},
$$

$$
\mathcal C = \frac{1-e^{-f}I_0(f)}{(\bar n+1)^2-\bar n^2},
\qquad f = \frac{2\alpha_0^2}{(\bar n+1)^2-\bar n^2}.
$$

The notebook sets the run parameters in the first code cell:
`grid_size`, `x_max`, `t_max`, `t_step`, `t_av` (start of the sampling window),
`samples_per_simulation` (history frames per run), `simulations_per_amplitude`,
`pump_amps`, `mode_threshold` and the seed base. The history cadence is derived
from the requested number of samples, `(t_max - t_av)/samples_per_simulation`,
and rounded to the time step. Frames are full-grid complex128 `.npy` files of
about 1 MB each at $256^2$; the default campaign
(15 amplitudes x 5 runs x ~200 frames) therefore writes roughly 15 GB under
`runs/mc_NNN/matrices/batch_000`. Finished simulations are skipped on a rerun
and the ensemble averages are cached in `runs/analysis_cache.npz`; delete that
file (or rerun with `skip_existing=False`) to force a fresh analysis.

PHOENIX performed $2250$ samples with GPU acceleration, requiring approximately 60 hours of computation. Each sample took 95 seconds on an NVIDIA RTX 4090 GPU. PHOENIX's computational efficiency allows for comprehensive statistical analyses and is extendable to quantum state tomography and density matrix reconstruction, as demonstrated in recent studies.

## PHOENIX 2.0 performance

The 60-hour figure above is from the original release. With the current PHOENIX
the same 2 250-run campaign runs substantially faster: native `--runs` batches
keep one process (and its JIT cache) alive for all simulations, matrices and
history frames are written and read as binary NumPy arrays instead of formatted
text, and the notebook caches its ensemble analysis separately.

Measured for the notebook's default campaign (15 pump powers x 5 realisations =
75 runs, `t_max = 2000` ps, ~200 full-grid history frames per run, `256^2`
grid) on an NVIDIA RTX 3070 Ti:

| campaign | runs | wall time | per run |
|---|---:|---:|---:|
| notebook default (measured) | 75 | ~22 min | ~17 s |
| published campaign (extrapolated) | 2 250 | ~11 h | ~17 s |
| published figure (original PHOENIX, RTX 4090) | 2 250 | ~60 h | ~95 s |

The extrapolation is linear in the number of runs (30x the measured 75-run
campaign, i.e. 22-24 min x 30 = ~11-12 h) with the *same* 200 frames per run,
i.e. exactly the sampling budget of the published data set. Even on the slower
RTX 3070 Ti this is about 5x faster than the original 60 h on an RTX 4090; on
comparable hardware the speed-up is larger (a 4090 is roughly 2-2.5x faster
than a 3070 Ti for this workload, which would put the same campaign at roughly
5-6 h). Halving `t_max` and using 20 frames per run instead of 200 brings
the 75-run campaign down to about 11 min (~8-9 s per run), which is the setting
used for quick experiments.

![example4_overview_tc.png](example4_overview_tc.png)

The figure displays:  
(a) $k$-space expectation values above the condensation threshold ($P_0 = P_\mathrm{thr}$). The red ring highlights the selected modes for analysis.  
(b) Mean and variance of the polariton excitation number as a function of excitation power in multiples of $P_\mathrm{thr}$.  
(c) Transition of $g^{(2)}(0)$ from thermal ($g^{(2)}=2$) to coherent ($g^{(2)}=1$) states with increasing excitation power.  
(d) Quantum coherence $\zeta$ as a function of excitation power, saturating around $\zeta = 0.2$.

The notebook reproduces panels (a)-(d) from its own TWA ensemble and additionally
shows the ensemble-averaged real-space density, the full 15-amplitude k-space
grid, the radial mode-selection profile, representative history snapshots and
the measured/moment-based $g^{(2)}$ comparison.
