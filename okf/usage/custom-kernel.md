---
type: Guide
title: Writing a custom kernel
description: How to author a system file: declarations, envelope slots, guards, observables, kernel bodies, stencils and the operator-split blocks.
resource: systems/gpscalar.system
tags: [dsl, system-file, authoring, kernels]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

A system file changes the physics without editing or rebuilding the C++ core. It
declares parameters, matrices, envelope slots, guards, observables and the
equation kernels in one document; the solver parses it at start-up and
JIT-compiles the kernels it generates. This page is the authoring reference —
the built-in files are the worked examples.

# How

## Where the kernels live

Physics kernels are not compiled ahead of time. Each system file carries its own
blocks:

| Block | Role |
| --- | --- |
| `-- Kernel --` | The right-hand side the time-stepping iterator integrates. Required. |
| `-- Kernel SSFM Linear --`, `-- Kernel SSFM Nonlinear --`, `-- Kernel SSFM Independent --` | Optional operator-split steps. All three or none; without them SSFM is unavailable for that system. |
| `-- Summation Hook --` | Optional fragment injected into the single generated summation kernel. |

`kernels/dsl/` holds the equation-agnostic helper kernels only — FFT mask and
shift, halo exchange, the reduction set, the RNG and noise kernels, the bandwidth
probe, region gather. They are embedded at configure time and are never edited to
change physics.

To start a new system, copy a built-in (`cp systems/gpscalar.system my.system`)
and run it with `--system ./my.system`: the file is read on every launch, so no
rebuild is involved.

## Document layout

The sections are, in order: `-- System --`, `-- Units --`, `-- Parameters --`,
`-- Matrices --`, `-- Guards --`, `-- Observables --`, `-- Kernel --`, the three
optional SSFM blocks and `-- Summation Hook --`. Only `-- Kernel --` is required;
without `-- System --` the document is named after its source. The rest of this
page takes them in turn.

The `-- System --` header section takes the keys `name`, `version`, `generator`, `title`,
`description` and the optional `stability_omega : <expression>`: the local nonlinear
angular frequency in 1/ps, written in the [observable grammar](#observables). The
solver adds its largest value over the grid to the kinetic frequency when it
chooses the default timestep, e.g.
`stability_omega : g_c * abs2(in(psi)) * one_over_h_bar_s`. Without it only the
kinetic term bounds the step. See
[integrators](/architecture/integrators.md#the-nonlinear-frequency).

## Declarations

`-- Parameters --`, `-- Matrices --` and `-- Observables --` share one form:

```
<name> : <type> [| <type> ...] [= <default>] & <attribute> [<args>] & ...
```

- Type alternatives are `|`-separated, highest precision first:
  `complex64 | complex32`, `float64 | float32 | float16`.
- A line whose first non-blank character is `&` continues the previous
  declaration of the same section. A blank or comment line ends it.
- Comments outside a kernel body are `//` only, whole-line or trailing. `#` is
  reserved for the kernel preprocessor, so a `#` line outside a body is a parse
  error.
- Diagnostics are collected, not thrown per line, so one run reports every error
  with its line number.

## Parameters

```
gamma_c : float64 | float32 = 0.15 & range [0, inf) & unit ps^-1 & live
        & description "Cavity photon loss rate."
```

A base parameter needs `= <literal>`. Attributes: `& range [a, b)` (any bracket
pair, `inf` allowed), `& set {a, b, c}`, `& unit <u>`, `& description "<text>"`
(shown by `--help` and in the GUI), `& example "<cmd>"` (repeatable), and at most
one of `& live` (editable during a run, triggers a re-bake), `& restart` or
`& structural`.

A **derived** parameter is a typed formula, re-evaluated at setup and after every
edit, never per step:

```
m_eff_scaled     : float64 | float32 = FORMULA(-0.5 * h_bar_s * h_bar_s / m_eff)
one_over_h_bar_s : float64 | float32 = FORMULA(1.0 / h_bar_s)
minus_i_over_h   : complex64 | complex32 = FORMULA(minus_i / h_bar_s)
```

A formula may use the built-in scalars — grid geometry (`dx`, `dy`, `dV`,
`N_c`, `N_r`), `pi`, `imag_unit` / `minus_i` / `half_i`, the SI constants
`h_bar`, `m_e`, `e_e` — and parameters declared **earlier**. It may not use
`t`, `dt`, `t_max` or `w`, and it takes no `range` or `set`. Complex types are
allowed for derived parameters only. A parameter may not shadow a built-in.

`dt_default` is reserved: when declared, it is the timestep used when `--time`
has no `step`, instead of the generic `0.5 * dx * dy`. `gpscalar` scales it by
the free-electron to effective-mass ratio.

Set a base parameter from the command line by name:

```bash
./bin/PHOENIX --system ./my.system my_gain 2.5
```

## Matrices

```
psi  : complex64 | complex32 = 0.0 & state & output & normalize & label "Psi+"
     & fft mask fft_mask & init envelope initial_state
n    : complex64 | complex32 = 0.0 & state & output & normalize
     & error_exclude & only_when PHOENIX_USE_RESERVOIR & init envelope initial_reservoir
dW   : complex64 | complex32 & auxiliary & regen & only_when PHOENIX_USE_STOCHASTIC
     & init random gaussian scale stochastic_amplitude
```

- **Role**, exactly one: `& state` (integrated by the solver, the only role
  `in()`/`out()` accepts), `& input`, `& auxiliary`. A state must be complex
  (`complex64 | complex32`): the solver stores and steps every state component as
  complex, so a real type on a state is a parse error. A physically real state
  (a density) is a complex matrix whose imaginary part stays zero.
- **Flags**: `& output` (written to disk), `& envelope` (the matrix *is* an
  envelope slot; illegal on a state), `& normalize` (rescaled by `--imagTime`),
  `& error_exclude` (state only: left out of the adaptive error norm),
  `& regen` (regenerated noise field).
- **Attributes**: `& file_name <name>` (on-disk name, default the matrix name),
  `& fft` or `& fft mask <matrix>` (synthesizes the child slot `<name>_fft`),
  `& label "<text>"` (GUI title, also usable in `--trackPoint`), `& group <tag>`,
  `& count <n>`, `& only_when <guard>`.
- **Init layers**, repeatable and applied in order: `& init envelope <m>`,
  `& init file "<path>"`, `& init copy <m>`, `& init random <flavour>
  [scale <param>]`, `& init empty`. The `= <literal>` after the type becomes the
  first (`default`) layer.
- The number of `state` matrices is arbitrary; `gptetm` declares four.

## Envelope slots

An envelope slot is an input matrix flagged `& envelope`; there is no separate
section:

```
my_seed : complex64 | complex32       = 0.0 & input & envelope
my_pump : float64 | float32 | float16 = 0.0 & input & envelope & label "my pump"
```

The parser synthesizes `<name>_amp` / `<name>_amp_next`; the binding layer adds
the Int32 count scalar `n_<name>` when a kernel body names it. Populate the slot
from the command line:

```bash
--envelope my_pump 1.0 add width 10 10 time iexp 0 50 0.1
```

Repeating `--envelope my_pump ...` stacks components in order. A state takes an
envelope as its initial condition via `& init envelope <slot>`. Several slots can
be filled by one clause with `+`:

```bash
--envelope pulse_plus+pulse_minus 1 add width 5 5
```

## Guards

```
-- Guards --
MY_GUARD : my_gain > 0.0 and my_field not empty
```

Guards are boolean expressions over declared parameters, matrix presence
(`x empty`, `x not empty`, a bare `x`), and envelope emptiness, combined with
`and` / `or` / `not` and parentheses. They become `#define`s used by
`& only_when`, `& regen` and `#if` in the bodies. Guarding optional physics is
how a run avoids allocating and computing a reservoir it does not use.

## Observables

```
-- Observables --
norm        : sum cabs2(in(psi)) & unit 1
left_weight : sum cabs2(in(psi)) * step(0.0 - coord_x) & key analysis & every 2
```

Reducers: `sum`, `mean`, `max`, `min`, `absmax`, and `field` (alias `none`).
The expression is evaluated pointwise over the grid and may use `in(<matrix>)`,
parameters, `coord_x` / `coord_y`, the operators `+ - * / ^`, and the functions
`cabs2`/`norm`/`abs2`, `cabs`/`abs`, `real`/`re`, `imag`/`im`, `arg` (phase),
`atan2(y, x)`, `conj`, `sqrt`, `exp`, `sin`, `cos`, `tanh`, `step`, `sign`,
`neg`, `cmul`, `cadd`, and the spatial derivatives `ddx(f)`, `ddy(f)`, `lap(f)`.
`& key scalar` (the default) appends a column to `scalar.txt`; `& key analysis`
writes `analysis/observable_<name>.csv`; `& every <n>` subsamples the stats cadence.

`ddx`, `ddy` and `lap` take any sub-expression, nest, and use central differences
with the solver spacing `L / (N - 1)`. A periodic boundary wraps the neighbour
index; any other boundary clamps it at the edge (one-sided first difference,
zero-gradient second difference). `coord_x` / `coord_y` are the grid-point
coordinates `-L / 2 + index * L / (N - 1)`, the same grid and spacing as the
solver and the derivatives. `field` keeps the real part of the expression
for every cell instead of reducing it, so `& key` is ignored. A field observable
is shown by the GUI as a matrix and every sample, on the observable's own
`& every <n>` cadence of the stats channel, is written as
`analysis/observable_<name>_field_<t>ps.txt` (matrix text format, `<t>` the
sample time in ps):

```
phase   : field arg(in(psi))
density : field abs2(in(psi))
curv    : field lap(abs2(in(psi))) & every 4
```

There is no generic energy observable: the energy functional depends on the
system's Hamiltonian, so a system that wants one declares it here.

## Units

`-- Units --` chooses the internal base unit per dimension — `length`, `time`,
`energy` — and may define custom units:

```
-- Units --
length : mum
time   : ps
energy : eV
lattice = 2 mum
```

The SI grammar is hardcoded; the section only selects and extends it. A value
given on the command line is converted from the unit you type into the internal
one, so `--L 1mm` with `length : mum` is `1000`.

## Kernel bodies

A body is verbatim Slang over the declared resources. Reserved, body-visible
names:

| Name | Meaning |
| --- | --- |
| `i` | Padded-subgrid linear index of the cell. |
| `row_stride` | Padded row width. |
| `stage_stride` | Padded area of one stage (the row count times `row_stride`). |
| `local_tid`, `group_id` | Thread and group index; SSFM Linear block only. |
| `dx`, `dy`, `dV`, `N_c`, `N_r`, `pi` | Geometry, from the built-in scalar set. |
| `w` | Stage weight of the current Runge-Kutta stage (0..1). |
| `dt` | Timestep. |

`t` and `t_max` are not visible to kernel bodies; a body that names them fails to
compile. Time enters a kernel only through envelope reads: an inline envelope
evaluates its time dependence at the stage time `t_n + w * dt` in `-- Kernel --`,
and at the step-start time `t_n` in every other block.

State matrices are read and written through `in(<matrix>)[i]` and
`out(<matrix>)[i]`; other declared matrices are read by name at
`<matrix>[i + k * stage_stride]` for the `k`-th envelope layer. Scalars are read
by name — vector-loaded by default, or baked into the source with `-bake` (which
covers every scalar except `t`, `dt` and `t_max`; parameter edits then trigger a
recompile).

Multi-layer envelopes are summed in the body, one loop per layer:

```
[unroll]
for (int k = 0; k < n_pump; ++k) {
    var amp = w == 0.0 ? pump_amp[k] : (w == 1.0 ? pump_amp_next[k] : pump_amp[k] + w * (pump_amp_next[k] - pump_amp[k]));
    rv_plus = cadd(rv_plus, cmul_scalar(amp, pump[i + k * stage_stride]));
}
```

`pump_amp` / `pump_amp_next` are the layer's temporal amplitude at the start and
the end of the step, interpolated to the stage weight `w`. The selection reads
only the amplitude a stage needs: `w` is a literal per stage in the fused kernel,
so the branches fold at compile time, whereas the plain lerp
`pump_amp[k] * (1.0 - w) + w * pump_amp_next[k]` keeps the dead `0 * amp_next`
load and multiply at `w = 0`, because IEEE arithmetic does not allow folding it.

An inline (device-computed) envelope replaces each `<slot>[...]` read with a call
to the generated helper; any other reference to the slot name in code is
rejected. Comments and string literals are not code, so naming a slot in a
comment is fine.

## Stencils

The DSL accepts macro-like stencil calls. They are expanded to plain
`in_<m>[i ± ...]` text before the kernel is compiled, so the fused path can still
rewrite the accesses into shared tiles and the sequential path compiles exactly
what a hand-written body would say.

Generic names follow `--solver <scheme> hamilton <selector>` (default `5cell`):

| Call | Meaning |
| --- | --- |
| `hamilton_2d(in(m), i, prefactor)` | selected kinetic Hamiltonian: `prefactor * laplacian(m)` |
| `derivative_stencil_2d(in(m), i)` | selected 2D Laplacian |

`hamiltonian_2d` is an accepted alias. A body that names a **concrete** stencil
pins it and ignores the selector:

| Call | Cells | Radius | Order |
| --- | --- | --- | --- |
| `derivative_stencil_2d_5cell` | 5 | 1 | 2 |
| `derivative_stencil_2d_9cell` | 9 (3x3) | 1 | 2, isotropic |
| `derivative_stencil_2d_9cell_4th` | 9 (plus) | 2 | 4 |
| `derivative_stencil_1d_x_3cell` / `_y_3cell` | 3 | 1 | 2 |
| `derivative_stencil_1d_x_5cell` / `_y_5cell` | 5 | 2 | 4 |
| `mixed_derivative_2d_dxdy` / `_dydx` | 4 | 1 | 2 |

`hamilton_2d_5cell`, `_9cell` and `_9cell_4th` are the concrete Hamiltonian
wrappers. The 1D names are true second derivatives along one axis; the mixed
derivative is `(u++ + u-- - u+- - u-+) / (4 dx dy)`.

A radius-2 stencil needs two halo rings per stage, so `solver_initialization`
sets `halo = max(scheme halo, k_max * radius)` and the fused tiler sizes its
tile halo to `stages * radius`. The cost is more halo memory and exchange, and
smaller fused tiles.

Stencils are only valid in `-- Kernel --`. The SSFM blocks are full-grid kernels
with no halo and the summation hook is sliced per component, so a stencil there
is a parse error.

## Operator splitting

Three rules cover a split-step system:

1. **Every propagated wavefunction needs `& fft`.** The iterator keys on it to
   find the state's spectrum scratch. A state without it is treated as a
   reservoir: advanced in the spatial buffer, never transformed.
2. **All linear (k-space) terms belong in the Linear block.** That includes
   couplings between components: the block is a full-grid kernel whose
   `in(<state>)` bindings are spectra. It runs twice per step (Strang), so it is
   a `dt/2` half step.
3. **The Nonlinear block carries the space-diagonal part only.** Derivative
   terms are rejected there, because the block has no halo.

`ssfm_kx(i, row_stride, dx)` and `ssfm_ky(i, row_stride, stage_stride, dy)` give
the wave numbers of a full-grid kernel:

```
var k_x = ssfm_kx(i, row_stride, dx);
var k_y = ssfm_ky(i, row_stride, stage_stride, dy);
var linear = h_bar_s / 2.0 / m_eff * (k_x * k_x + k_y * k_y);
var phase = cdiv_scalar(cmul_scalar(cmul_scalar(minus_i, linear), dt), 2.0);
out(psi)[i] = cmul(cdiv_scalar(in(psi)[i], stage_stride), cexp(phase));
```

The grid size is passed as the integer `stage_stride`: `cdiv_scalar` converts it to the
working precision, whereas an explicit `float(...)` cast pins the divisor to fp32
(inexact above 2^24 grid cells under `--precision fp64`).

The wave numbers are those of the periodic length `N * dx`, not `L`, matching
what the FFT actually transforms. For `--boundary zero` or `neumann` the solver
reflects the grid first, so `N` in `ssfm_kx` / `ssfm_ky` and `stage_stride` is the
*extended* length (`2 (n + 1)` or `2 n`) and the same body is the DST-I / DCT symbol
with no change. `absorber`, a non-zero `dirichlet` value and a non-zero `neumann`
flux are rejected for SSFM; use an RK/adaptive scheme for them
(see [Walls in SSFM](/architecture/integrators.md#walls-in-ssfm)).

The nonlinear block may be derived from the compute body:

```
-- Kernel SSFM Nonlinear --
auto
```

The engine takes the `-- Kernel --` body, replaces every built-in stencil call and
every non-centre state read with a typed zero, then advances each component from
what is left: `psi * exp(dt * rhs / psi)` for an `& fft` component, `n + dt * rhs`
for a reservoir. It is multiplicative and cannot absorb an additive source, which
is why `gpscalar` and `gptetm` keep explicit nonlinear bodies: their pulse term is
additive.

## Inspecting and testing

```bash
./bin/PHOENIX --system ./my.system --jit debug kernels --N 64 64 --L 20 20 --time 1 --path out
```

dumps the generated kernels under `<path>/debug/kernels/`. Add `stdout` to print
them, `cuda` for the CUDA translation and `asm` for the backend assembly — all
in one clause (`--jit debug kernels stdout cuda`). Note that `asm` output requires
an actual compile; on a warm cache the dump is the `.slang` source and
`index.txt` only.

The parser and the DSL are covered by `PHOENIX_system_parser_test`,
`PHOENIX_dsl_parser_test` and `PHOENIX_dsl_prelude_test`; see
[testing](/testing/index.md).

# Why

Parameters, matrices and observables share one declaration form because all three
need the same `&`-attribute tail; one splitter means a quoted description may
contain `&` without a special case. Declarations wrap by starting the
continuation with `&`, which keeps a long parameter readable without inventing a
line-continuation character that would also appear inside kernel bodies.

Guards exist so optional physics costs nothing when unused: without them every
system would allocate every buffer, and the reservoir branch would be evaluated
against an exact-zero stand-in on every cell of every step.

# Examples

A complete minimal system, in the shape of `nlse2d`:

```
-- System --
name        : mynlse
version     : 1
title       : My NLSE

-- Parameters --
g : float64 | float32 = 1.0 & live & description "Nonlinear strength."
m : float64 | float32 = 1.0 & live & description "Mass."

-- Matrices --
psi           : complex64 | complex32 = 0.0 & state & output & normalize
              & fft & init envelope initial_state
initial_state : complex64 | complex32 = 0.0 & input & envelope

-- Kernel --
    var wf = in(psi)[i];
    var norm = cabs2(wf);
    var laplacian = derivative_stencil_2d(in(psi), i);
    var rhs = cmul_scalar(cmi_conjugate(laplacian), -0.5 / m);
    rhs = cadd(rhs, cmi_conjugate(cmul_scalar(wf, g * norm)));
    out(psi)[i] = rhs;
```

An observable and a guard added to it: `USE_GAIN : my_gain > 0.0` in
`-- Guards --`, and in `-- Observables --` a `norm : sum cabs2(in(psi)) & unit 1
& key scalar` plus a `peak : max cabs2(in(psi)) & key analysis & every 4`.
