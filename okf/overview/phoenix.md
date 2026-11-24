---
type: Architecture
title: PHOENIX
description: What the solver computes, the models it ships with, and how to cite it.
resource: README.md
tags: [overview, physics, gross-pitaevskii]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

PHOENIX is a solver for the nonlinear two-dimensional Schrödinger equation on
GPUs. It integrates a complex field on a two-dimensional grid, in single or
double precision, on the CUDA or the Vulkan compute backend, and writes the
result as matrices, scalar series and analysis tables.

The name expands to *Paderborn Highly Optimized and Energy efficient solver for
two-dimensional Nonlinear Schroedinger equations with Integrated eXtensions*;
the start-up banner prints that expansion on every run.

The primary model is the exciton-polariton condensate — the driven-dissipative
Gross-Pitaevskii equation with a reservoir — and the same machinery covers the
plain nonlinear Schrödinger equation and atomic condensates. The physics is not
compiled in: a run selects a *system definition*, a text file that declares the
parameters, the matrices and the right-hand side. See
[system files](/usage/systems.md) for the shipped ones and
[custom kernels](/usage/custom-kernel.md) for writing your own.

# How

## The models that ship

Three systems are embedded in every binary from `systems/*.system` at configure
time, so `--system <name>` needs no files beside the executable:

| `--system` | Model |
| --- | --- |
| `gpscalar` | Scalar cavity-polariton condensate: one complex wavefunction `psi` plus a reservoir `n`, with pump, potential and pulse envelope slots. The default. |
| `gptetm` | Twin-polarization cavity: separate TE (`psi_plus`) and TM (`psi_minus`) wavefunctions, each with its own reservoir, coupled by a birefringent splitting `delta_LT` and a cross-interaction `g_pm`. |
| `nlse2d` | Plain 2D nonlinear Schrödinger equation, ħ = 1: `i dpsi/dt = -(1/2m) laplacian(psi) + g * norm(psi) * psi`. One complex state, no reservoir, no pump. |

`nlse2d` is the smallest complete system file and the reference for authoring a
new one.

## The equations

`gpscalar` couples a cavity field `psi` to a reservoir `n`. The field carries a
kinetic term with the effective polariton mass `m_eff`, a self-interaction
`g_c |psi|^2`, an interaction with the reservoir `g_r n`, a gain `R n` fed by the
reservoir and the cavity loss `gamma_c`. The reservoir is driven by the pump
envelope `P`, decays at `gamma_r` and is depleted by scattering into the
condensate at the rate `R |psi|^2`. Both interaction strengths are quoted in
`eV um^2`, the loss and scattering rates in `ps^-1`, so a run's parameters are
physical numbers rather than scaled coefficients.

The scaled Planck constant is `h_bar_s = 6.5821195e-4`, i.e. ħ in `eV ps`
(`hbar * e * 1e12`), and `m_eff = 5.6856e-4` is the effective mass in the
solver's scaled units. The default timestep is the system's `dt_default` when it
declares one — `gpscalar` and `gptetm` derive it as
`0.5 * dx * dy / (m_e / e_e * 1e8 / m_eff)` — and the generic `0.5 * dx * dy`
otherwise; `--time ... step` overrides both.

`gptetm` adds `g_pm` (TE/TM cross-interaction, negative by default) and
`delta_LT` (longitudinal-transverse splitting, in `eV`), and pairs the two
wavefunctions through a spectral cross-Hamiltonian in its split-step block.

## The grid

`--N` gives the number of grid **points** per axis; the points span
`-L/2 .. +L/2` inclusively, so `dx = L/(N-1)` and the effective cavity of a
`zero` boundary is `2*halo*dx` wider than `L`. The file layout and the
consequences for `dx` are in [output files](/usage/output-files.md).

## Configuration, not recompilation

One executable serves every precision (`--precision fp16|fp32|fp64`), every
compiled-in backend (`--backend cuda|vulkan`), every device (`--gpu <n>`) and,
in a GUI build, the GUI (`-headless`, `-nosfml`). Physics kernels are generated
from the system file and JIT-compiled by the bundled Slang compiler, so changing
an equation means editing a `.system` file, not rebuilding the C++ core. What
the solver does with those kernels is described in
[the solver](/architecture/solver.md).

# Why

The model lives in a text file rather than in C++ because the alternative — one
hand-written kernel per equation, compiled ahead of time — forces a rebuild for
every physics change and multiplies the code that has to stay numerically
identical across backends. A system document is parsed by one parser, emitted by
one emitter and executed through one kernel ABI, so a new equation inherits the
existing launch, halo, reduction and I/O machinery instead of reimplementing it.

The host side stays `fp64` and converts at the matrix boundary. Device
precision is a runtime choice, which is what allows a single binary to cover
`fp16`, `fp32` and `fp64` without tripling the build matrix.

# Examples

```bash
./bin/PHOENIX --system gpscalar gamma_c 0.15 \
  --envelope initial_state 0.1 add width 70 70 type gauss \
  --envelope pump 100 add width 4.5 4.5 type gauss+ring \
  --N 400 400 --L 40 40 --boundary zero --time 1000 --process output mat,scalar every 5ps --path output
```

```bash
./bin/PHOENIX --system nlse2d g 1.0 m 1.0 --N 256 256 --L 20 20 --time 100 --path out
```

```bash
./bin/PHOENIX --capabilities-json
```

# Citations

[1] J. Wingenbach, D. Bauch, X. Ma, R. Schade, C. Plessl, and S. Schumacher,
*Computer Physics Communications* **315**, 109689 (2025).
<https://www.sciencedirect.com/science/article/pii/S0010465525001912>

[2] Bauch, D., Schade, R., Wingenbach, J., and Schumacher, S. *PHOENIX: A
High-Performance Solver for the Gross-Pitaevskii Equation* [Computer software].
<https://github.com/Schumacher-Group-UPB/PHOENIX> — the citation the solver
prints at start-up.
