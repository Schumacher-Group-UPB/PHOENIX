---
type: Reference
title: System files
description: The built-in systems, what each declares, where the files live, and how a run selects one.
resource: systems/gpscalar.system
tags: [systems, physics, gpscalar, gptetm, nlse2d]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

A *system file* is the unit of physics configuration in PHOENIX. It is a
line-oriented text document that declares the parameters, the matrices, the
envelope slots, the guards, the observables and the equation kernels of one
model. `--system` selects one by built-in name or by file path; the solver parses
it, generates kernels from it and JIT-compiles them.

Three system files are in the repository and are embedded in every binary, so
a built-in needs no files beside the executable.

# How

## The built-ins

| Name | Title | Model | State matrices | Envelope slots |
| --- | --- | --- | --- | --- |
| `gpscalar` | Gross-Pitaevskii scalar | Scalar cavity-polariton condensate: one complex wavefunction plus a reservoir | `psi`, `n` | `initial_state`, `initial_reservoir`, `pump`, `pulse`, `potential`, `fft_mask` |
| `gptetm` | Gross-Pitaevskii TE/TM | Twin-polarization cavity: separate TE (`+`) and TM (`-`) wavefunctions with birefringent splitting and cross-saturation | `psi_plus`, `psi_minus`, `n_plus`, `n_minus` | `initial_state_plus`, `initial_state_minus`, `initial_state`, `initial_reservoir`, `pump_plus`, `pump_minus`, `pulse_plus`, `pulse_minus`, `potential_plus`, `potential_minus`, `fft_mask_plus`, `fft_mask_minus` |
| `nlse2d` | Nonlinear Schrodinger 2D | Plain 2D nonlinear Schrödinger equation, ħ = 1, no reservoir or pump | `psi` | `initial_state` |

`gpscalar` is the default and the one the README and most examples use. `nlse2d`
is the smallest complete system file and the reference for authoring a new one:
one parameter block, one state, one kernel, and an operator-split path.

Some documentation and the `--help` banner still call `gpscalar` and `gptetm`
"the two built-in systems". That is the two *polariton* systems; `nlse2d` is the
third and does not model a polariton condensate.

## Where they live

| Path | Role |
| --- | --- |
| `systems/gpscalar.system`, `systems/gptetm.system`, `systems/nlse2d.system` | The source of truth, human-readable, comment-rich. |
| `cmake/embed_system_sources.cmake` | Reads them at configure time into `build/system/systems_gen.hpp` as raw string literals. |
| `include/system/definition/builtin_systems.hpp` | The name → text registry: `names()` is `{ "gpscalar", "gptetm", "nlse2d" }`, first entry default. |

Editing a `.system` file therefore requires a re-configure (the file is a
`CMAKE_CONFIGURE_DEPENDS` entry), not a code change. An external file needs
neither.

## Selecting a system

```bash
PHOENIX --system gpscalar gamma_c 0.15      # built-in, with one parameter set
PHOENIX --system ./my.system                # external file
PHOENIX --system ./my.system my_gain 2.5    # external file plus its parameters
```

Parameters follow `--system` as bare `<name> <value>` pairs and are validated
against the declaration (`& range`, `& set`, `& unit`). `--system <name> --help`
prints that system's parameters, so the reference is always the selected model's.

In the GUI an external system is added to a picker that lists the built-ins plus
every loaded file; an unusable file is rejected with its diagnostics and never
listed. A `.phoenix` project embeds the exact system text, so a run can be
reopened after the `.system` file has moved or been deleted.

## What a system declares

A system file has up to nine sections. Only `-- Kernel --` is mandatory; without
`-- System --` the document takes its name from the source (the built-in name or
the file path). The sections are:

| Section | Declares |
| --- | --- |
| `-- System --` | `name`, `version`, and the GUI metadata `title` / `description`. |
| `-- Units --` | The internal/base unit per dimension (`length : mum`, `time : ps`, `energy : eV`) and optional custom units. |
| `-- Parameters --` | Scalars with types, defaults, ranges, units, descriptions and an edit class (`& live`, `& restart`, `& structural`), plus derived `FORMULA(...)` parameters. |
| `-- Matrices --` | Grid matrices with a role (`& state`, `& input`, `& auxiliary`), flags, attributes and init layers. An `& envelope` matrix *is* an envelope slot. |
| `-- Guards --` | Boolean expressions over parameters, matrix presence and envelope emptiness; they become `#define`s. |
| `-- Observables --` | Named reduced time series (`sum`, `mean`, `max`, `min`, `absmax`) written to `scalar.txt` or an analysis CSV, or a whole-grid `field` written per sample. |
| `-- Kernel --` | The right-hand side the integrator steps. |
| `-- Kernel SSFM Linear --` / `Nonlinear` / `Independent` | Optional operator-split steps; all three or none. |
| `-- Summation Hook --` | Optional fragment injected into the summation kernel. |

The grammar, the attribute list and the kernel-body rules are in
[custom kernels](/usage/custom-kernel.md).

## The equation is the kernel

`gpscalar`'s `-- Kernel --` reads the state and writes its rate
`d psi/dt = -i K psi + c psi + drive`:

```
var wf = in(psi)[i];
var norm = cabs2(wf);
var hk = hamilton_2d(in(psi), i, m_eff_scaled * one_over_h_bar_s);
var c_re = -0.5 * gamma_c;
var c_im = (-one_over_h_bar_s * g_c) * norm;
...
var wf_plus = cmake(cimag(hk) + c_re * creal(wf) - c_im * cimag(wf),
                    c_re * cimag(wf) + c_im * creal(wf) - creal(hk));
...
out(psi)[i] = wf_plus;
```

`hk` is the kinetic term already divided by `h_bar_s`. Every term that acts on
`psi` pointwise (nonlinearity, loss, reservoir gain and blueshift, potential,
stochastic correction) is accumulated into the one complex coefficient
`c = c_re + i c_im`, which is applied with a single complex multiply. The
expanded form, one complex product per term, computes the same rate with about a
third more floating-point instructions; the folded form made the fused RK4
kernel 2-6 % faster at fp32 and 8-33 % faster at fp64 (RTX 3070 Ti, 400², every
pump/pulse/potential combination).

Everything the body names — `psi`, `m_eff_scaled`, `g_c`, `gamma_c`,
`one_over_h_bar_s` — comes from the same document, so a parameter that is
declared but unused is visible as exactly that: unused. Guards wrap the optional
physics (`#if PHOENIX_USE_RESERVOIR`, `#if PHOENIX_USE_PUMP`, ...), which is why a
run with no pump never allocates a reservoir.

## What a run inherits from the system

- **Output names.** `psi`, `n`, `psi_plus`, ... are both the declaration names and
  the on-disk names (`& file_name` overrides the latter). The FFT child slots are
  synthesized: `psi_fft`, `psi_plus_fft`, `psi_minus_fft`.
- **Labels.** `& label "Psi+"` is the GUI panel title and is also accepted by the
  analysis trackers (`--trackPoint Psi+ ...`).
- **Default selection.** `mat,scalar` resolves against the matrices marked
  `& output` at run time (the start-up `initial` dump selects every grid matrix)
  plus the scalar series, not against a fixed list.
- **Default timestep.** The declared `dt_default` if present, otherwise
  `0.5 * dx * dy`.
- **Units.** `--L`, `--time` and every parameter value are read in the system's
  base units, so `--L 1mm` scales into µm.

# Why

One document holds the equation, its constants and its I/O names because those
three drift apart the moment they live in different files: a new term needs a new
parameter, that parameter needs a help entry and a GUI field, and its result
needs a matrix to land in. Declaring all of it in one place lets the parser
synthesize the amplitude vectors, the count scalars, the guard defines, the help
text and the output selection from a single source.

Embedding the built-ins as text rather than as C++ shortcuts means the built-ins
are parsed by the same parser an external file goes through. A grammar change
that would break a user's file breaks a built-in first.

# Examples

```bash
# Inspect a built-in's parameters
./bin/PHOENIX --system gptetm --help

# Run the plain NLSE with a Gaussian initial state
./bin/PHOENIX --system nlse2d g 1.0 m 1.0 \
  --envelope initial_state 1 add width 3 3 \
  --N 256 256 --L 20 20 --time 50 --process output mat,scalar every 1ps --path nlse

# Run a custom file that declares an extra parameter
./bin/PHOENIX --system ./my.system my_gain 2.5 --N 256 256 --L 20 20 --time 100 --path out
```

Which matrices those runs write, and in which folder, is described in
[output files](/usage/output-files.md).
