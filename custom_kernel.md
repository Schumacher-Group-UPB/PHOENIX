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

### Adding a parameter

Declare it in `-- Parameters --`:

```
my_gain : float64 | float32 = 1.0 [0, inf) unit ps^-1 live
```

- type alternatives, highest precision first (`complex64 | complex32`, `float64 | float32 | float16`, …);
- `= <default>`, an optional `[<min>, <max>]` range or `{a, b, c}` value set, an optional `unit`;
- `live` (editable in a running GUI session, re-baked) or `restart`.

Read it by name in a kernel body, or set it on the command line:

```
--system gpscalar my_gain 2.5
```

### Adding a matrix

Declare it in `-- Matrices --`:

```
my_field : complex64 | complex32 & matrix & auxiliary & default 0.0
my_state : complex64 | complex32 & matrix & state & only_when MY_GUARD & default 0.0
```

- **role**: `state` (integrated by the solver), `input`, `output` or `auxiliary`;
- **attributes**: `& default <v>`, `& output [<name>]`, `& fft [mask <mask>]`, `& error_exclude`,
  `& label "<text>"`, `& regen`, `& only_when <guard>`, `& normalize`, `& init <layer> …`.

`state` matrices are the ones the iterator integrates, and their number is arbitrary. Initialize them
with the declared `& init` layers (`envelope` / `file` / `empty` / `random` / `copy <matrix>`) rather
than hand-written C++.

### Adding an envelope

Declare a slot in `-- Envelopes --`:

```
mySlot : target my_field, complex, spatial, temporal
```

`spatial` and/or `temporal`, `complex` or `real`, optional `polarization both`. A temporal slot
automatically gets `mySlot_amp` / `mySlot_amp_next` amplitude vectors. Populate it from the CLI:

```
--envelope mySlot 1.0 add width 10 10 time iexp 0 50 0.1
```

Multiple slots may target one matrix; they stack in declaration order.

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
