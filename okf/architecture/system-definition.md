---
type: Architecture
title: System definition
description: How a .system document is parsed, validated and turned into the registry, guards, envelopes and kernels a run executes.
resource: include/system/definition/system_document.hpp
tags: [system, parser, guards, envelopes, kernels]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

A *system definition* is one line-oriented text document that names a model's
parameters, matrices, guards, observables and equation kernels. In the code it is
the immutable `PHOENIX::System::SystemDocument`
(`include/system/definition/system_document.hpp`), produced by
`parseSystemSource()` in `source/system/definition/system_parser.cpp`. Exactly one
document is active per process; it is the input to the parameter registry, the
matrix and envelope registries, the guard map and the kernel emitter, and it is
what makes a run's physics data rather than compiled code.

The authoring grammar is in [writing a custom kernel](/usage/custom-kernel.md);
the built-in models are in [system files](/usage/systems.md). This concept covers
the machinery between the text and a running configuration.

# How

## Where the text comes from

`System::selectActiveSystem(name_or_path)` (`source/system/definition/active_system.cpp`)
resolves the `--system` token in this order:

1. an in-memory text registered by `registerSystemText()` — a `.phoenix` import
   re-registers the archived definition under the same token, so a project
   reproduces its exact system after the original file is gone;
2. a built-in name through `Builtin::text()` (`builtin_systems.hpp`), whose texts
   are the `systems/*.system` files embedded at configure time;
3. an existing path, read as a file.

Anything else throws with the list of built-in names. The parsed document,
its source name and its raw text are stored process-globally;
`activeDocument()`, `activeSystemSourceName()`, `activeSystemText()` and
`activeSystemVersion()` read them. Re-selecting the same source with identical
text is a no-op, which is why `activeSystemVersion()` — and therefore the
registry cache in `ParameterRegistry::all()` — is not rebuilt when the GUI
validates a candidate run string for the running system.

`parseSystemSource(text, source_name)` never throws on malformed input. It
collects `Diagnostic{line, column, message, source_line}` values so one run
reports every error; `SystemParseResult::ok()` is `diagnostics.empty()`, and
consumers must check it before touching `document`. `formatDiagnostics()` renders
the `file:line:col: error: ...` form the CLI prints.

## The document

`SystemDocument` is a flat set of declarations plus precomputed name → index maps
(`param_index`, `matrix_index`, `guard_index`, `observable_index`) so the hot
paths never hash strings:

| Section | Member | Element type |
| --- | --- | --- |
| `-- System --` | `name`, `version`, `generator`, `title`, `description` | strings |
| `-- System --` | `stability_omega`, `stability_omega_line` | expression string, source line |
| `-- Parameters --` | `params` | `ParameterDecl` |
| `-- Matrices --` | `matrices` | `MatrixDecl` |
| `-- Guards --` | `guards` | `GuardDecl` |
| `-- Kernel --`, `-- Kernel SSFM * --` | `kernels` | `KernelBlock` |
| `-- Summation Hook --` | `summation` | `SummationHook` |
| `-- Observables --` | `observables` | `ObservableDecl` |
| `-- Units --` | `unit_decls` | raw trimmed lines |

`stability_omega` is an optional `-- System --` header key: the pointwise nonlinear angular frequency (1/ps) that
bounds the default timestep; the parser stores the expression verbatim and rejects
an empty, duplicate or unbalanced one, while the solver parses it with the observable
grammar at start-up ([integrators](/architecture/integrators.md#the-nonlinear-frequency)).

Only `-- Kernel --` (the compute block) is mandatory. The three SSFM blocks are
all-or-nothing — `hasSsfm()` is true only when Linear, Nonlinear and Independent
are all present — and `-- Envelopes --` no longer exists: declaring it is an
error that names the replacement, `& envelope` on an input matrix.

`ParameterDecl` carries the type union (`TypeDecl.numeric`, highest precision
first), default literal, `Range`, value `set`, `unit`, `description`, repeatable
`examples`, an optional `derived_formula` AST, and at most one of
`live`/`restart`/`structural`. `MatrixDecl` carries the type union, one
`MatrixRole` (`State`, `Input`, `Auxiliary`), `group_count`, the `& output` flag,
`file_name`, `regen`, `normalize`, `envelope`, `fft`/`fft_mask`, `error_exclude`,
`label`, `group`, `only_when` and the ordered `init` layers.

## Parse mechanics

The parser is split by concern. `parseSystemSource()` and `Parser::run()` live in
`source/system/definition/system_parser.cpp` with declaration assembly and the
kernel blocks; the per-section declaration parsers are in
`system_parser_declarations.cpp`; synthesis, index building and validation are in
`system_parser_validate.cpp`. The lexical helpers are in `parser_text.cpp`, the
attribute and value helpers in `parser_attributes.cpp`, and the guard and formula
tokenizer and readers in `parser_expression.cpp`. They share the private header
`include/system/definition/detail/parser_internal.hpp`
(`PHOENIX::System::detail`), which is not part of the public parsing API. The
line scanner (`Str::Line`, `Str::splitLines`) is in `include/misc/source_lines.hpp`,
shared with the [DSL kernel parser](/architecture/dsl.md).

`Parser::run()` splits the text into physical lines and walks them once:

- A blank or `//` line ends the declaration being accumulated. A `#` line outside
  a kernel body is an error, because `#` belongs to the kernel preprocessor.
- A line whose first non-blank character is `&` continues the previous
  declaration; the attribute tail is split on `&` outside quotes and outside
  brackets.
- `-- Name --` markers select the section. Kernel and summation bodies are taken
  verbatim as a byte range up to the next marker, so `#if`, `//` and `in(...)`
  inside them are the programmer's, not the parser's.
- Declarations are buffered and flushed, then dispatched by section:
  `parseParameter()`, `parseMatrix()`, `parseObservable()`, `parseGuard()`,
  `parseSystemLine()`, `parseUnitLine()`.

`parseMatrix()` turns `= <literal>` into the first `InitKind::Default` init layer
and parses `& init envelope|file|copy|random|empty` into `InitLayer` records with
their source line. Removed v1 spellings (`& matrix`, `& default`, `& optional`,
`& output_name`, the untyped `name : FORMULA(...)`) are reported with the
replacement and the declaration still registers, so a migrated file gets one
diagnostic per form instead of a cascade.

## Synthesized matrices

Two declaration forms create matrices the author never writes:

- **Envelope amplitudes.** Every `& envelope` matrix `m` gets auxiliary
  `m_amp` and `m_amp_next` complex matrices (`synthesizeEnvelopeAmplitudes()`).
  They are the per-step temporal amplitude vectors the kernels bind as
  `m_amp` / `m_amp_next`; declaring either by hand is an error.
- **FFT spectra.** Every `& fft` matrix `m` gets an auxiliary `m_fft` spectrum
  slot (`synthesizeFftSpectra()`), `& output` by default, inheriting `only_when`
  from its owner and carrying `fft_target = m`.

Both run before `buildIndexes()` and before validation, so the passes below see
the complete matrix list.

## Validation

`Parser::validate()` runs five passes and appends to the same diagnostic list:

| Pass | Rejects |
| --- | --- |
| `validateKernelSet()` | a missing compute block; one or two SSFM blocks; `auto` in a block other than SSFM Nonlinear; `auto` when the compute block never assigns `out(<state>)` for some declared state |
| `validateParameters()` | `dt_default` that is not real; a formula identifier that is neither a built-in scalar nor a parameter declared *earlier*; a formula over the per-step time built-ins `t`/`dt`/`t_max`/`w` |
| `validateMatrices()` | `& state & envelope` on one matrix; `only_when` naming an unknown guard; `fft mask` naming an unknown matrix; `error_exclude` outside a state; `& envelope & fft`; init layers referencing unknown matrices/slots/scale parameters; two matrices resolving to the same on-disk `fileName()` |
| `validateExprSymbols()` | guard identifiers that name nothing in any namespace |
| `validateBodies()` | `in()`/`out()` on a non-state matrix; a bare reference to a state matrix (states must use an accessor); a built-in stencil call outside `-- Kernel --` |

`validateBodies()` also does the bookkeeping the emitter consumes: it records
each body's `inputs`/`outputs` bindings, promotes every bare matrix reference to
an implicit input, and fills `KernelBlock::scalars` (declared parameters the body
names) and `identifiers` in encounter order.

## Guards

A guard is a named boolean expression over declared numeric parameters, matrix
presence and envelope emptiness: comparisons, `x empty` / `x not empty` / bare
`x`, `and` / `or` / `not`, parentheses and calls, parsed into `ExprAst`.
`System::evaluateGuards(doc, ctx)` evaluates every guard **once**, at start-up,
into `SystemParameters::guard_defines` (`name → 0|1`). Guards may reference other
guards, including forward references; a cycle resolves to 0. An `empty` /
`not empty` leaf resolves to the *envelope slot* when one exists and to the
matrix otherwise, because the scalar GP system lets `pump` be both.

The map is consumed in three places and nowhere else:

1. **Allocation.** `MatrixRegistry::evaluateGate()` reads `only_when` against the
   map, so a matrix whose guard is 0 gets no storage and no file.
2. **Code generation.** The emitter bakes each guard as a `#define`; the `#if`
   blocks in a kernel body are ordinary preprocessor conditionals over them.
3. **Gating.** The summation hook and `& regen` re-evaluation consult the same
   map.

`SystemParameters::refreshGuards()` re-evaluates the map after a live edit and
reports whether anything changed; `Solver::refreshGuardsAndReconcile()`
materializes newly active matrices, re-seeds their initial conditions, rebuilds
the envelope bindings and marks the plan dirty so the next step re-emits the
kernels with the new `#define`s.

## From document to runnable configuration

Three derived objects are built while the run string is parsed, and the matrix
registry later, when the solver is built:

1. **Values.** `SystemParameters::initializeSystemValues()` seeds
   `system_values` from the declared defaults; `--system <name> <p> <v>` pairs
   and the registry setters overwrite them; `evaluateDerivedFormulas()` then
   fills every `FORMULA(...)` parameter in declaration order.
2. **Units.** `-- Units --` lines are handed to `PHOENIX::Units` to build the
   run's `UnitSystem`, which is how `--L 1mm` scales into the base length unit.
3. **Envelopes.** `SystemParameters::buildEnvelopeRegistry()` calls
   `EnvelopeRegistry::build(doc)`, which creates one owned `Envelope` per
   `& envelope` matrix; `parseEnvelopeSlots()` fills it from
   `--envelope <slot> ...`.
4. **Matrices, at solver construction.** `MatrixContainer::constructAll()` calls
   `MatrixRegistry::build(activeDocument(), opts)` with the envelope group counts
   and the evaluated guard map, then allocates every active slot. It produces
   ordered `MatrixSlot`s. The slot copies the declaration, resolves the group
   count (an `& envelope` matrix takes it from the envelope registry's resolved
   envelope size, so an unpopulated slot allocates nothing; any other matrix is
   single-group unless it says `& count N`), computes `complex_family` from the
   type union, marks `fft_scratch` for a synthesized spectrum, `is_fft_mask` for
   a slot another matrix's `& fft mask` names, `init_source` for a slot feeding a
   state's initial condition, `grid = false` for the 1-D `_amp` vectors, and
   finally `active` from the guard map.

Kernel code generation happens later, per kernel variant, through
`System::dslSourceFromKernelBlock(doc, block, catalog, hamiltonian_stencil)` in
`source/system/definition/kernel_binding.cpp`. That bridge defines the binding
naming the dispatcher depends on:

| Written in the body | Binding the emitter declares |
| --- | --- |
| `in(psi)` | matrix `in_psi` |
| `out(psi)` | matrix `out_psi` |
| `dW` (bare input/auxiliary matrix) | matrix `dW` |
| a built-in scalar (`dx`, `dV`, `t`, `w`, ...) | scalar from `solverScalarCatalog()` |
| a declared parameter (`g_c`, `m_eff_scaled`) | scalar with the declared type union |

`in_` / `out_` is what lets one declared state resolve to two concrete buffers:
`in_<m>` is the current/k-stage input side and `out_<m>` the stage output.
Built-in stencil calls are expanded at this point, never per step, and
`requiredStencilRadius()` tells the solver how many halo rings the widest call
needs. `applySummationHook()` copies only the hook statements that write
`out(<component>)` into that component's summation kernel.

# Why

One document holds the equation, its constants and its I/O names because those
three drift apart as soon as they live in different files: a new term needs a
parameter, the parameter needs a help entry and a GUI field, and its result needs
a matrix to land in. Deriving the registry rows, the guard defines, the envelope
slots, the help text and the output selection from one source is what keeps those
in step.

The built-ins are embedded text rather than C++ shorthands so they are parsed by
the same parser an external file goes through: a grammar change that breaks a
user's file breaks a built-in first.

# Examples

```bash
PHOENIX --system nlse2d --help            # the parameters of that document
PHOENIX --system ./my.system my_gain 2.5  # external document plus one value
```

How those parameters reach the CLI surface is
[the parameter registry](/architecture/parameter-registry.md); what the solver
does with the resulting matrices is [the solver](/architecture/solver.md).
