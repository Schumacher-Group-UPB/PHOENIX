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

[`kernels/dsl/`](kernels/dsl/) still holds the **equation-agnostic helper kernels** (FFT
mask/shift, halo exchange, reductions, RNG/noise, bandwidth probe) and the authored reference copies
of the GP physics (`gp_scalar*.dsl`). The helpers are embedded at configure time; the GP `.dsl`
files are reference only — the system file is what the JIT reads.

#### Structure of a kernel block

A block body is verbatim Slang over the declared resources. The reserved names are `i`,
`row_stride`, `stage_stride` (and `local_tid` / `group_id` in the SSFM Linear skeleton). State
matrices are read/written through `in(<matrix>)[i]` / `out(<matrix>)[i]`; other declared matrices are
read by name. Scalars are declared in `-- Parameters --` and read by name (vector-loaded, or baked
into the source with `-bake`).

Feature selection is baked at codegen: guards declared in `-- Guards --` become `#define`s and the
body uses ordinary `#if`.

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
