---
type: Reference
title: Command line
description: The structure of a PHOENIX run string and the flags that select the system, grid, integrator and output.
resource: bin/PHOENIX --help
tags: [cli, runstring, reference]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

A PHOENIX run is one flat argument list. There are no positional arguments and no
config object: every clause is a keyword followed by its values, and the
`--system` clause additionally accepts the parameters of the selected system as
bare `<name> <value>` pairs.

```
PHOENIX --system <name|path> [<param> <value> ...] [options]
        [--time <END> [step <DT>] [at <T> step <DT>] ...]
        [--solver <scheme> [fused|auto] [adaptive ...] ...]
        [--output <WHAT> <params...>]...      (repeatable)
        [--path <dir>]
```

# How

## Selecting the system

```bash
PHOENIX --system gpscalar gamma_c 0.15 m_eff 5.7e-4
PHOENIX --system ./my.system my_gain 2.5
PHOENIX --system ./my.system --help
```

`--system` takes a built-in name or a path to a `.system` file. The parameters
that follow it are that system's declared scalars, in `<name> <value>` form;
values accept unit suffixes and the declared range is enforced. `--system
gpscalar --help` prints the parameters *of gpscalar* with their defaults, ranges
and descriptions — the parameter half of `--help` is always system-scoped.
[System files](/usage/systems.md) lists the built-ins;
[custom kernels](/usage/custom-kernel.md) explains how to write one.

## Envelopes

Spatial and temporal profiles are configured per declared envelope slot:

```
--envelope <slot> <amp> <behaviour> [width <wx> <wy>] [pos <px> <py>]
                  [exponent <n>] [charge <m>] [type <shapes+modifiers>]
                  [momenta <k0x> <k0y>] [ads <mode>] [move <kind> <p...>]
                  [compute <auto|cached|device>] [cache_after <n>]
                  [time [<kind>] [t0 <t>] [sigma <t>] [freq <f>]]
```

`amp` and `behaviour` are positional and required; everything else is a named
keyword in any order. `behaviour` combines (or replaces) the slot's earlier
components and carries modifiers: `add`, `subtract`, `multiply`, `divide`,
`replace`, `max`, `min`, `average`, plus `adaptive`, `complex`, `conjugate`,
`real`, `imag`. `type` joins shapes and modifiers with `+`: shapes `gauss`
(default), `sech`, `lorentz`, `disk`, `parabola`, `sinc`, `exp`, `lattice`,
`cross`; modifiers `ring`, `outerExponent`, `normalize`, `local`. A loaded
profile is `--envelope <slot> load <path> <amp> <behaviour>`; a loaded temporal
profile is `time load <path>` and must be three columns `t real imag`.

A slot may be given more than once; the components stack in order. Declared
slots for `gpscalar` are `initial_state`, `initial_reservoir`, `pump`, `pulse`,
`potential` and `fft_mask`; `gptetm` adds the `_plus` / `_minus` variants. An
undeclared slot name is an error.

## Grid and boundaries

| Flag | Meaning |
| --- | --- |
| `--N <Nx> <Ny>` | Grid **points** per axis (default `400 400`). Points span `-L/2 .. +L/2` inclusively, so `dx = L/(N-1)`. |
| `--L <Lx> <Ly>` | System size in the system's length unit (default `100 100` µm). |
| `--boundary <spec> [<spec>]` | `zero` (reflecting wall, default), `periodic`, or `absorber <c>` with `0 <= c <= 1`. One spec applies to both axes, two specs apply x then y. |

## Time

```bash
--time <END> [step <DT>] [at <T> step <DT>]...
```

`--time 1000` runs to t = 1000 in the system's time unit (ps for the built-ins).
`step` sets a fixed timestep; repeating the `at <T> step <DT>` pair gives a
piecewise schedule. Without `step`, the system's `dt_default` applies — or the
generic `0.5 * dx * dy` when it declares none.

## Integrator

```
--solver <scheme> [sequential|fused|auto] [adaptive [tol <T>] [min <dt>] [max <dt>]]
         [blocksize <N>] [subgrid <C> <R>] [tile <C> <R>] [batch <N>|auto|nobatch]
         [hamilton <5cell|9cell|9cell4th>]
```

Default is `rk4 fused`. Schemes: fixed-step `RK4`, `RK3`, `Heun2`, `Heun3`, `MP`,
`Ralston`, `Ralston3`, `Ralston4`, `Rule38`, `SSPRK3`, `HW`, `Newton`,
`Nystroem`, `SSFM`; embedded/adaptive `DP45`, `DP85`, `BoSha`, `CashKarp`,
`Fehlberg2`, `Fehlberg5`, `NSRK78`. `adaptive` (or any of `tol`/`min`/`max`,
which imply it) turns on error control; the values in force are printed at
start-up.

`sequential` runs one kernel per stage plus one per sum, `fused` keeps the
dependent stages local to each subgrid (the default), and `auto` lets
`--autotune` measure both; without `--autotune`, `auto` resolves to the default
fused mode. `subgrid <C> <R>` splits the grid, `tile <C> <R>`
pins the fused interior tile, `batch` folds fixed steps into one recorded plan.
`hamilton` selects the built-in Laplacian used by the generic stencil calls in a
system file.

## Output

Every clause is WHAT-first and repeatable:

```
--output <WHAT> [params]      WHAT = initial | final | interval | matrices
                                    | gui | points | cuts | stats | history | series
                                    | <selection> | never
```

The default selection is `mat,scalar`. The old leading-cadence form
(`--output every 5ps all`) is a syntax error. Phases, selections, formats,
`never` and the resulting file names are described once in
[output files](/usage/output-files.md).

`--path <dir>` (aliases `--workspace`, `--outputPath`) is the working folder for
generated data; default `data`. A relative `--cli logfile` path is resolved
against it.

## Hardware and precision

| Flag | Default | Meaning |
| --- | --- | --- |
| `--backend <cuda\|vulkan>` | first compiled-in backend | Compute backend. Only compiled-in backends are accepted; CUDA is the default in a CUDA build, Vulkan in a Vulkan-only build. |
| `--gpu <n>` | `0` | Device index for the selected backend. |
| `--precision <fp16\|fp32\|fp64>` | `fp32` | Ceiling for device element types. The host is always fp64. |
| `--threads <n>` | cores - 1 | Host OpenMP threads; also the default JIT compile-worker count. Never below 1. |
| `--list-devices [json\|text]` | `text` | Enumerate one backend's devices and exit. |
| `--capabilities-json` | — | Print backends, precisions, RNG engines and systems as JSON and exit. |

`--precision fp16` demotes every real buffer that declares fp16 and also demotes
`complex64` to `complex32`. There is no complex-fp16 type, so `psi` is
byte-identical between `--precision fp16` and `fp32`.

## Help

| Invocation | Output |
| --- | --- |
| `--help [<topic> ...]` | The reference, optionally filtered (`--help solver`, `--help output envelope`). Topics: help, system, grid, time, solver, hardware, random, envelope, output, analysis, benchmark, runtime, project. |
| `--helpVerbose`, `-hv` | The same with long descriptions, examples and per-keyword defaults. |
| `--help markdown`, `-mk` | The same as a Markdown table. |
| `--help json` | A machine-readable parameter registry. |

## Other clauses

| Clause | Purpose |
| --- | --- |
| `--config <file>` | Read arguments from a file; repeatable, later files win. Works inside `--runs` and `--harness` spec lines. |
| `--runs <spec> [path <dir>] [continue-on-error] [name <prefix>] [skip <n...>]` | Run one full run string per spec line, sequentially, in one process, sharing the JIT cache. |
| `--harness <spec> [warmup <n>] [reps <n>] [path <dir>] [detail]` | Time every spec line. See [the harness](/benchmarks/harness.md). |
| `--benchmark [...]`, `--benchmark kernels` | Sample per-kernel timings inside a run, or time each kernel in isolation. |
| `--jit [...]` | JIT recompile policy, PTX cache directory, and `--jit debug kernels` dumps. |
| `-bake` | Bake every scalar except `t`/`dt`/`t_max` into the JIT kernels; a baked-parameter edit then recompiles. |
| `--seed <n>` | Seed of the noise RNG. |
| `--noise <gauss\|random\|perlin> [corr <len>] [engine <philox\|curand>]` | Noise distribution, correlation length and RNG engine (`curand` is CUDA-only). |
| `--fft [every <X[unit]>] [once]` | Apply the `& fft mask` filter at that cadence (`it` by default, `ps` or `walltime`); `once` applies it a single time. |
| `--autotune [off\|on\|force] [blocks <b> ...] [warmup <n>] [reps <n>] [path <dir>]` | Sweep block size and subgrid layout once per device and cache the winner. |
| `--cli [...]` | Verbosity, progress style, colour, cadence and log file. |
| `--filehandler [threads <n>] [lru <size>]` | Matrix read pool and history-frame cache budget. |
| `--project import\|export\|none` | Resume from, or write, a `.phoenix` archive; `none` suppresses the end-of-run save. |
| `-headless`, `-nosfml`/`-norender`, `-start` | No window; no live graphics; skip the launcher screen. |

## Deprecated spellings

These are still parsed and translated; `--help json` carries the machine-readable
list.

| Old | Use |
| --- | --- |
| `--tmax`, `--tend`, `--tstep`, `--dt` | `--time <END>`, `--time ... step <DT>` |
| `--dt-adaptive`, `--tstep-adaptive` | `--time ... at <T> step <DT>` |
| `--timeline-offset` | `--timeline <file> offset <ps>` |
| `--historyMatrix`, `--hM`, `--hm` | `--output matrices` |
| `--outputFileType`, `--of`, `--fileoutPrecision` | `--output type <fmt>`, `--output precision <n>` |

`--tol`, `--rkvdt`, `--noiseType`, `--noiseCorrLength` and `--rngEngine` are
**not** aliases: they are rejected with a message naming the grouped spelling
(`--solver ... adaptive ...`, `--noise ... engine ...`).

`--iterator` and `--fftEvery` are **not** aliases any more either: use
`--solver <scheme>` and `--fft every <X>`. The envelope modifier `noDivide` is
gone because peak amplitude is the default; use `normalize` for the old divided
form.

# Why

The grammar is keyword-first and per-clause so that a run string is readable and
re-orderable: any clause can be moved, repeated or generated by a script without
knowing the order the parser expects. Only `--system` and `--envelope` take
positional values, because their arguments are a small declarative block that
reads better inline.

Repeated scalars are last-wins rather than accumulating, which is what makes
`--config base.txt --config override.txt` and "CLI beats the config file" work
without a separate precedence rule.

# Examples

A complete scalar run:

```bash
./bin/PHOENIX --system gpscalar gamma_c 0.15 \
  --envelope initial_state 0.1 add width 70 70 type gauss \
  --envelope pump 100 add width 4.5 4.5 type gauss+ring \
  --N 400 400 --L 40 40 --boundary zero --time 1000 \
  --output mat,scalar every 5ps --path output
```

Adaptive integration with an explicit backend and a moving pump:

```bash
./bin/PHOENIX --system gpscalar --backend vulkan --precision fp64 \
  --envelope pump 50 add width 8 8 move linear 0.5 0 \
  --solver DP45 fused adaptive tol 1e-6 min 1e-4 max 0.5 \
  --N 512 512 --L 40 40 --boundary absorber 0.25 periodic \
  --time 200 step 0.01 --output mat every 2ps --path out
```

Inspecting the parameter set of another system without running:

```bash
./bin/PHOENIX --system nlse2d --help
```
