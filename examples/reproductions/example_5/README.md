# Dispersion visualization via linear response theory [![arXiv](https://img.shields.io/badge/arXiv-2507.07099-b31b1b.svg)](https://arxiv.org/abs/2507.07099)

This section demonstrates how PHOENIX can be used to calculate the linear response of microresonator systems. The example shows how exceptional rings emerge in spin-orbit coupled planar microresonators exhibiting circular dichroism.

The Python port is [`example.ipynb`](example.ipynb); the original MATLAB script is kept alongside it as [`example.m`](example.m). The notebook launches both probe polarizations through one PHOENIX `--runs` batch, records only a central strip with `--process output matrices`, and reads the actual probe time profile back from the scalar output. It reproduces the dispersion surfaces and spectral cuts below, with the eigenvalues of the $2\times2$ model overlaid.


We simulate the complex spatio-temporal dynamics of the cavity fields in
time-dependent, two-dimensional real-space calculations using the coupled
spinor equations

$$
i\hbar\,\partial_t \psi_\pm
  = \left(-\frac{\hbar^2}{2m_\mathrm{eff}}\nabla^2 + i\Gamma_\pm\right)\psi_\pm
    + J_\pm \psi_\mp + R_\pm ,
$$

with the TE-TM splitting operator

$$
J_\pm = \Delta_\mathrm{LT}\left(\partial_x \mp i\partial_y\right)^2 .
$$

The two spinor field components are denoted by $\pm$. Here
$m_\mathrm{eff}=10^{-4}m_\mathrm{e}$ is the effective mass and
$\Gamma_+=-0.2~\mathrm{meV}$ and $\Gamma_-=-0.4~\mathrm{meV}$ are the linewidths resulting from circular
dichroism; the CW pump on the plus component shifts $\Gamma_+$. The TE-TM
splitting strength is $\Delta_\mathrm{LT}=0.1~\mathrm{meV\,\mu m^2}$, and the
weak Gaussian probe $R_\pm$ has amplitude $E_0=5\times10^{-6}$ (solver field units),
temporal width $\sigma=0.5~\mathrm{ps}$, frequency
$\omega=0.025~\mathrm{ps^{-1}}$ and spatial width $w_p=1~\mu\mathrm m$. The plus
probe is applied as an imaginary drive (`complex+add`), the minus probe as a
real drive.

The linear susceptibility follows from the field and probe spectra,

$$
\chi_\pm(k,\omega) = \frac{\mathcal F[\psi_\pm](k,\omega)}
                          {\mathcal F[R_\pm](k,\omega)} ,
$$

and the effective non-Hermitian $2\times2$ Hamiltonian at momentum $k$ is

$$
H(k) =
\begin{pmatrix}
 \dfrac{\hbar^2 k^2}{2m_\mathrm{eff}} - i\gamma_1 & -\Delta_\mathrm{LT} k^2 \\[4pt]
 -\Delta_\mathrm{LT} k^2 & \dfrac{\hbar^2 k^2}{2m_\mathrm{eff}} - i\gamma_2
\end{pmatrix},
\qquad
\gamma_1 = |\Gamma_+|\hbar = 0.2~\mathrm{meV},\quad
\gamma_2 = \Gamma_-\hbar = 0.4~\mathrm{meV}.
$$

<img width="3693" height="2040" alt="figure2_update" src="https://github.com/user-attachments/assets/16f8dcb4-3464-4594-b4e6-472d0e688678" />

The figure displays $-\Im(\chi)$ for the diagonal elements (a) $\chi_{++} =  \frac{\mathrm{FFT}(\psi_+)}{\mathrm{FFT}(R_+)}$ and (b) $\chi_{--} =  \frac{\mathrm{FFT}(\psi_-)}{\mathrm{FFT}(R_-)}$ (surfaces), which dominate the system response for small TE-TM splitting. For comparison the eigenvalues (dots) of the effective 2x2 Hamiltonian showing perfect agreement.
