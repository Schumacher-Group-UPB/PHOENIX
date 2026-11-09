## Custom Kernel Development

PHOENIX is designed so you can change the physics **without editing or rebuilding the C++ core**.
The whole system — parameters, matrices, envelopes, guards and the equation kernels — is declared in
a single self-contained **system-definition file**. The solver parses that file at startup and
JIT-compiles its kernels; there is no per-equation C++ to touch.

---

### Where the kernels live

Physics kernels are no longer compiled ahead of time from `kernels/dsl/*.dsl`. Each system file
carries its own kernel blocks:

- `-- Kernel --` — the right-hand side integrated by the time-stepping iterator.
- `-- Kernel SSFM Linear --`, `-- Kernel SSFM Nonlinear --`, `-- Kernel SSFM Independent --` —
  optional operator-split steps. If they are absent, SSFM is unavailable for that system.
- `-- Summation Hook --` — an optional fragment injected into the single generated summation kernel
  (stochastic / non-RK terms).

The built-ins are plain text:

- [`systems/gpscalar.system`](systems/gpscalar.system)
- [`systems/gptetm.system`](systems/gptetm.system)
- [`systems/nlse2d.system`](systems/nlse2d.system) — a plain 2D nonlinear Schrödinger equation
  (`i ∂ψ/∂t = -(1/2m)∇²ψ + g|ψ|²ψ`), the C1 acceptance demo and the smallest complete example.

[`kernels/dsl/`](kernels/dsl/) holds the **equation-agnostic helper kernels** (FFT
mask/shift, halo exchange, reductions, RNG/noise, bandwidth probe). They are embedded at configure
time. The GP physics bodies live only in the system files above — the JIT reads them from there.

#### Operator splitting (SSFM)

Three rules cover everything a split-step system needs:

1. **Every propagated wavefunction needs `& fft`.** The iterator keys on it to find the state's
   spectrum scratch (`MatrixContainer::StateComponent::has_fft`); a state without it is treated as a
   reservoir (advanced in the spatial buffer, never transformed).
2. **All linear (k-space) terms belong in the Linear block.** That includes couplings between
   components: the block is a full-grid kernel whose `in(<state>)` bindings are *spectra*, so it can
   read several components and write their half-stepped spatial results (see `gptetm.system`'s
   TE/TM cross-Hamiltonian). The block runs twice per step (Strang), so it is a `dt/2` half step.
3. **The Nonlinear block is the space-diagonal part only.** Derivative/stencil terms are rejected
   there (no halo); see below for deriving it automatically.

**Spectral wave numbers.** `ssfm_kx` / `ssfm_ky` (prelude `spectral.slang`) give the k grid of a
full-grid kernel, so no linear block has to re-derive it from `i`, `row_stride` and `dx`:

```
var k_x = ssfm_kx(i, row_stride, dx);
var k_y = ssfm_ky(i, row_stride, stage_stride, dy);
var linear = h_bar_s / 2.0 / m_eff * (k_x * k_x + k_y * k_y);
var phase = cdiv_scalar(cmul_scalar(cmul_scalar(minus_i, linear), dt), 2.0);
out(psi)[i] = cmul(cdiv_scalar(in(psi)[i], float(stage_stride)), cexp(phase));
```

The wave numbers are those of the periodic length `N * dx` (not `L_x`), matching what the FFT
actually transforms.

**SSFM is periodic.** The spectra are wrapped, so `--boundary zero` / `absorber` is not applied by
the spectral step (the factory warns when the runstring asks for one). Use `--boundary periodic`, or
an RK/adaptive scheme when the run needs a wall.

**Deriving the nonlinear step: `auto`.** When the compute RHS is proportional to the field (no
additive source), the nonlinear block can just say:

```
-- Kernel SSFM Nonlinear --
auto
```

The engine then takes the `-- Kernel --` body, replaces every built-in stencil call and every
non-centre state read (`in(m)[i ± …]`) by a typed zero, and advances each component from what is
left: `psi * exp(dt * rhs / psi)` for a `& fft` component (the diagonal propagator) and
`n + dt * rhs` for a reservoir. `w` is baked as 0 (the `_amp` value at `t`, as in a hand-written
SSFM body) and the compute block must assign `out(m)[i]` for every state — both are parse-checked.
Because the derived step is multiplicative it **cannot** absorb an additive source: a pulse (or any
term that is not `something * psi`) must stay in the Independent block, which is why `gpscalar` and
`gptetm` keep explicit nonlinear bodies.

**Linear couplings (worked example).** The TE/TM cross-Hamiltonian
`(∂²/∂x² - ∂²/∂y²) - 2i ∂²/∂x∂y` has the spectral symbol `-(k_x² - k_y²) + 2i k_x k_y`, so the
coupled half step is the exact exponential of the **Hermitian** 2×2 operator
`[[kinetic, c], [conj(c), kinetic]]` — the two off-diagonals must be conjugates of each other; using
the same complex symbol on both makes the operator non-Hermitian and the propagator grows
exponentially in k. Because `|c|² = (k_x² + k_y²)²`, the exponential is a single real rotation and
needs no complex trig: see `-- Kernel SSFM Linear --` in
[`systems/gptetm.system`](systems/gptetm.system). A first-order cross term would not conserve norm.

#### Structure of a kernel block

A block body is verbatim Slang over the declared resources. The reserved names are `i`,
`row_stride`, `stage_stride` (and `local_tid` / `group_id` in the SSFM Linear skeleton). State
matrices are read/written through `in(<matrix>)[i]` / `out(<matrix>)[i]`; other declared matrices are
read by name. Scalars are declared in `-- Parameters --` and read by name (vector-loaded, or baked
into the source with `-bake`). The SSFM linear block additionally has the spectral helpers
`ssfm_kx(i, row_stride, dx)` / `ssfm_ky(i, row_stride, stage_stride, dy)`.

Feature selection is baked at codegen: guards declared in `-- Guards --` become `#define`s and the
body uses ordinary `#if`.

#### Built-in derivative stencils

The DSL ships macro-like stencil calls that expand to plain Slang cells before the kernel is
compiled. They are not runtime functions: the DSL emitter replaces the call with `in_<m>[i ± …]`
text (so the fused-RK path can still rewrite the accesses into its shared tiles) and the result is
exactly what a hand-written body would say.

**The generic names are selected at run time** (the choice is baked into the emitted kernel):

```
--solver RK4 sequential hamilton 5cell      # five-point (default, historical)
--solver RK4 fused      hamilton 9cell      # 3x3 isotropic 9-cell
--solver RK4 fused      hamilton 9cell4th   # nine-cell "plus", fourth order
```

| Generic call | Description |
|---|---|
| `hamilton_2d(in(m), i, prefactor)` | selected kinetic Hamiltonian: `prefactor * laplacian(m)` |
| `derivative_stencil_2d(in(m), i)` | selected 2D Laplacian |

`hamiltonian_2d` is accepted as an alias of `hamilton_2d`. A body that names a **concrete**
stencil pins it and ignores `--solver hamilton`:

| Concrete call | Cells | Radius | Order |
|---|---|---|---|
| `derivative_stencil_2d_5cell(in(m), i)` | 5 | 1 | 2 |
| `derivative_stencil_2d_9cell(in(m), i)` | 9 (3x3) | 1 | 2 (isotropic) |
| `derivative_stencil_2d_9cell_4th(in(m), i)` | 9 (plus) | 2 | 4 |
| `derivative_stencil_1d_x_3cell` / `_y_3cell` | 3 | 1 | 2 |
| `derivative_stencil_1d_x_5cell` / `_y_5cell` | 5 | 2 | 4 |
| `mixed_derivative_2d_dxdy` / `_dydx(in(m), i)` | 4 | 1 | 2 |

`hamilton_2d_5cell` / `hamilton_2d_9cell` / `hamilton_2d_9cell_4th` are the concrete Hamiltonian
wrappers. The 1D names are true second derivatives along one axis
(`d2/dx2` or `d2/dy2`); the mixed derivative is the textbook
`(u₊₊ + u₋₋ − u₊₋ − u₋₊) / (4 dx dy)`.

The stencil's neighbour radius sizes the halo. A radius-2 stencil needs two rings per RK stage:
for RK4 the per-stage input halos become **8, 6, 4, 2** instead of the radius-1 **4, 3, 2, 1**.
`solver_initialization` therefore sets `halo = max(scheme halo, k_max * radius)`, and the fused
tiler uses the same value (its tile halo must cover `stages * radius`). Costs accordingly: more halo
memory/exchange, and smaller fused tiles.

Stencils are only valid in the `-- Kernel --` block. The SSFM blocks are full-grid kernels without a
halo and the summation hook is sliced per component; a stencil there is a parse error. (The SSFM
`auto` nonlinear block is the one exception in spirit: it *reads* the compute body's stencil calls and
replaces each with a typed zero, so no halo is ever touched.)

Example:

```
-- Kernel --
    var hamilton = hamilton_2d(in(psi), i, m_eff_scaled);
    var wf_plus = cmul_scalar(cmi_conjugate(hamilton), one_over_h_bar_s);
    ...
    out(psi)[i] = wf_plus;
```

Custom inline stencils remain fully supported; `derivative_stencil_2d_5cell` can be mixed with a
hand-written cross term (as `gptetm.system` does for its TE/TM mixed derivative).

---

### Declaration syntax

`-- Parameters --` and `-- Matrices --` share one declaration form:

```
<name> : <type> [| <type> ...] [= <default>] & <attribute> [<args>] & ...
```

- Type alternatives are separated by `|`, highest precision first (`complex64 | complex32`,
  `float64 | float32 | float16`, …). Every attribute starts with `&`.
- A line whose first non-blank character is `&` continues the previous declaration, so long
  declarations wrap:

  ```
  gamma_c : float64 | float32 = 0.15 & range [0, inf) & unit ps^-1 & live
          & description "Cavity photon loss rate."
  ```

- Comments are `//` (a whole line, or trailing). A `#` line outside a kernel body is an error: `#` is
  reserved for the kernel preprocessor (`#if`).

### Adding a parameter

Declare it in `-- Parameters --`:

```
my_gain : float64 | float32 = 1.0 & range [0, inf) & unit ps^-1 & live
        & description "Gain of my extra term."
```

- `= <default>` is required; attributes are `& range [<min>, <max>)` (any bracket pair, `inf`
  allowed) or `& set {a, b, c}`, `& unit <u>`, `& description "<text>"` (shown by `--help` and the
  GUI), `& example "<cmd>"` (repeatable);
- at most one of `& live` (editable in a running GUI session, re-baked), `& restart` or
  `& structural`.

A **derived** parameter is a typed formula over the built-in scalars (`dx`, `dy`, `dV`, `N_c`, `pi`,
`minus_i`, the SI constants `h_bar` / `m_e` / `e_e`, …) and parameters declared earlier. It is
re-evaluated after every edit, never per step, so it may not use `t`, `dt` or `t_max`:

```
my_rate : float64 | float32 = FORMULA(my_gain / h_bar_s)
        & description "Gain in solver units."
```

Read it by name in a kernel body, or set a base parameter on the command line:

```
--system gpscalar my_gain 2.5
```

### Adding a matrix

Declare it in `-- Matrices --`:

```
my_field : complex64 | complex32 = 0.0 & auxiliary
my_state : complex64 | complex32 = 0.0 & state & output & only_when MY_GUARD
         & init envelope my_seed
```

- **role** (exactly one, required): `& state` (integrated by the solver), `& input` or `& auxiliary`;
- `= <v>` after the type is the fill default;
- **flags**: `& output` (written to disk), `& envelope` (see below), `& normalize`, `& error_exclude`
  (state only), `& regen`;
- **attributes**: `& file_name <name>` (on-disk name, default: the matrix name), `& fft` or
  `& fft mask <matrix>`, `& label "<text>"`, `& group <tag>`, `& count <n>`, `& only_when <guard>`
  (the matrix exists only when the guard holds);
- **init layers** (repeatable, applied in order): `& init envelope <matrix>`, `& init file "<path>"`,
  `& init copy <matrix>`, `& init random <flavour> [scale <parameter>]`, `& init empty`.

`state` matrices are the ones the iterator integrates, and their number is arbitrary. Initialize them
with the declared `& init` layers rather than hand-written C++.

### Adding an envelope

An envelope slot is an input matrix flagged `& envelope`; there is no separate envelopes section:

```
my_seed : complex64 | complex32 = 0.0 & input & envelope
my_pump : float64 | float32 | float16 = 0.0 & input & envelope & label "my pump"
```

The slot name is the matrix name. The parser synthesizes the amplitude vectors `my_pump_amp` /
`my_pump_amp_next` and the count scalar `n_my_pump`. Populate it from the CLI:

```
--envelope my_pump 1.0 add width 10 10 time iexp 0 50 0.1
```

Repeating `--envelope my_pump ...` stacks blocks in order. A state takes an envelope as its initial
condition with `& init envelope <slot>`.

### Adding an observable

An observable is a reduced scalar (`sum`, `mean`, `max`, `min`, `absmax`) over a pointwise
expression of the matrices, parameters and `coord_x` / `coord_y`, sampled on the stats cadence.
`& key scalar` (the default) appends a column to `scalar.txt`; `& key analysis` writes
`analysis/observable_<name>.csv`, optionally only `& every <n>`th sample. The built-ins declare none;
for example:

```
-- Observables --
// norm        : sum cabs2(in(psi)) & unit 1
// left_weight : sum cabs2(in(psi)) * step(0.0 - coord_x) & key analysis & every 2
```

There is no generic energy observable - the energy functional depends on the system's
Hamiltonian - and the old `--trackEnergy` CLI flag has been removed from the solver and its
help. A system that wants an energy (or any other) time series declares it here, either as a
`& key scalar` column in `scalar.txt` or as its own `& key analysis` CSV.

### Adding a guard

```
-- Guards --
MY_GUARD : my_gain > 0.0 and my_field not empty
```

Guards are boolean expressions over parameters, envelope emptiness and matrix presence; they become
`#define`s used by `& only_when`, `& regen` and `#if` in the bodies.

---

### Loading and testing a custom system

1. Copy a built-in (`cp systems/gpscalar.system my.system`) or start from scratch, then edit it.
2. Run it directly — no rebuild:

   ```
   ./bin/PHOENIX --system ./my.system my_gain 2.5 --N 256 256 --L 20 20 --tmax 100 --path out
   ```

3. Inspect the generated kernels exactly as handed to the compiler:

   ```
   ./bin/PHOENIX --system ./my.system --jit debug kernels --N 64 64 --tmax 1 --path out
   ```

4. Regression gates: `PHOENIX_system_parser_test` and `PHOENIX_dsl_parser_test`.

A `.phoenix` project saved from a custom system embeds the whole system text, so it can be reopened
even if `my.system` moves or is deleted.

---

These instructions are meant to let you customise PHOENIX with minimal prior C++ experience. For
further assistance, refer to the built-in system files and the comments inside them.
