---
type: Benchmark
title: Baselines and equivalence
description: What the checked-in baselines record, and how two builds or two execution modes are shown to agree.
resource: baselines/README.md
tags: [benchmark, baselines, equivalence, regression]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

`baselines/` holds two different kinds of record: **performance** baselines
(harness output kept for comparison) and **equivalence** specs (configurations
used to show that two builds, or two execution modes, produce the same physics).
Neither imposes a pass/fail threshold: performance numbers are informational and
physics agreement is judged by comparing the outputs.

# How

## What is in the folder

| Path | Content |
| --- | --- |
| `perf_matrix_cuda.txt`, `perf_matrix_vulkan.txt` | Reproducible performance matrices: one full run string per line, identical apart from the `--backend` token. Run them with `--harness`. |
| `perf_results_cuda/`, `perf_results_vulkan/`, and the `_batched/` and `_fixed/` variants | Harness output per backend and launch shape: `benchmark_harness.csv` plus a `benchmark_harness_<run_id>.txt` report per invocation. |
| `benchmark_harness.csv` (folder root) | An older summary written before the versioned CSV; it predates the `version`, `spec_index` and observer columns. |
| `matrix.sample.txt` | The reference config matrix: scalar, twin, reservoir, adaptive and SSFM variants on a 256² grid. |
| `d1_step1_matrix.txt`, `d1_step2_ab.txt` | The two equivalence specs (see below). |
| `d1_equivalence.md` | The manual equivalence procedure. |
| `test.txt` | A four-line smoke spec: CUDA and Vulkan, with and without `-bake`. |

The performance matrices are built to measure compute, not I/O: each line selects
its backend explicitly (the harness does not inherit the outer invocation's
backend), disables the FFT filter, and suppresses matrix and scalar output. Every
line seeds a non-trivial random initial field so the run is not evolving an exact
zero.

## The two equivalence specs

| Spec | Question |
| --- | --- |
| `d1_step1_matrix.txt` | Do the generated stage sequences reproduce the hand-written ones? Covers `RK4`, `DP45`, `BoSha`, `NSRK78` and `SSFM` on `gpscalar` and `gptetm`, in `fp32` and `fp64`, spelled with `--solver <scheme>`. |
| `d1_step2_ab.txt` | Do `--solver <scheme> sequential` and `--solver <scheme> fused` agree? Each pair differs only in that token, and the file also carries a `gptetm` line, a `--solver ... subgrid 2 2` line and an SSFM fallback. |

## How equivalence is established

There is no tolerance budget and no automated physics gate. Two independent
checks, in this order:

1. **Structural gate (automated).** `bin/solver/PHOENIX_integrator_plan_test`
   compares the generated `StepPlan` for each representative scheme against the
   expected stage sequence transcribed from the original hand-unrolled bodies, so
   a reordering or a dropped stage fails without a single run. The standing DSL
   gate `bin/dsl/PHOENIX_dsl_parser_test` covers the emitter and parser in the
   same pass. Both are host-only and need no device.
2. **Physics comparison (manual).** Run the **same line** on both binaries — or
   the same binary in both execution modes — with an explicit output folder, then
   compare the outputs:

   ```bash
   <binary-a> <spec-line> -headless -start --path cmp/a --output all type txt
   <binary-b> <spec-line> -headless -start --path cmp/b --output all type txt
   ```

   Files worth comparing:

   | File | Why |
   | --- | --- |
   | `psi.txt` / `psi_plus.txt`, `psi_minus.txt` | The state itself. |
   | `scalar.txt` | Modulus extrema versus time — the most sensitive single indicator. |
   | `times.txt` | The step schedule, to confirm both runs took the same steps. |

   Text output is full precision by default (`--output precision -1`), so a diff
   is meaningful without formatting noise. Fixed schemes and SSFM are expected to
   agree to the last printed digit; an embedded-adaptive tableau is run
   fixed-step here, so it is expected to agree the same way — its accept/retry
   path is exercised only by an explicit `--solver <scheme> adaptive` run, which
   these specs deliberately avoid.

A fused result can be read from `matrices/<batch>/` only if you asked for history
frames; fused writes the interior once per step, so the final dump is the
correctness check unless `--output matrices` is in the line.

Timing the A/B pair is informational:

```bash
PHOENIX --harness baselines/d1_step2_ab.txt warmup 10 reps 100 path cmp/timing
```

Fused is not required to win: on small subgrids the shared-memory traffic can make
it slower. The number to read is the clean `median_us_iter` column, not the
instrumented one; see [the harness](/benchmarks/harness.md).

## Reading a stored baseline

Each `perf_results_*/benchmark_harness.csv` is append-only across invocations, one
row per config, with `run_id` identifying the invocation. To compare a new run
against a stored one, filter both on the same `grid`, `iterator`, `precision` and
`gpu`, and compare `median_us_iter`; the `_<run_id>.txt` beside it carries the
full per-kernel table and the resolved configuration of each config.

Cross-backend numbers are not comparable: the observer cost differs (CUDA puts
per-kernel event nodes inside the captured graph, Vulkan writes timestamps into a
serial command buffer) and the kernel sums come from different hardware counters.
Compare CUDA against CUDA and Vulkan against Vulkan.

## Before re-running a checked-in spec

Some spec lines predate the current CLI and will be rejected or misread as they
stand. Translate before use:

| Old token | Current spelling |
| --- | --- |
| `--iterator <scheme>` | `--solver <scheme>` (`--iterator` no longer exists) |
| `--fftEvery <n>` | `--fft every <n>` |
| `pol <p>` in an envelope | omit (`--envelope <slot> ...` selects the component) |
| `type ...+noDivide` | omit `+noDivide`; peak amplitude is the default, `normalize` divides |

`--tmax` still works as a deprecated alias for `--time`.

# Why

The baselines contain no thresholds because the runtimes depend on the machine
and on the grid, and a shared CI runner would either fail constantly or be set so
loose that it catches nothing. What can be checked cheaply and deterministically
is checked structurally — the generated stage plan — and the rest is a diff that a
reader signs off.

Keeping the harness CSV append-only with the schema version in the file name
means an old baseline is never silently reinterpreted under new columns: a v1 file
keeps its old header, and rows written after the change land in
`benchmark_harness_v2.csv`.

# Reference numbers

Iteration time on a 1024 x 1024 grid, measured on the CUDA backend before the
JIT kernel pipeline replaced the hand-written kernels. They are indicative of the
solver's order of magnitude, not a guarantee on current hardware; measure your
own machine with the harness.

| System | FP32 GPU | FP64 GPU |
| --- | --- | --- |
| RTX 3070 Ti / Ryzen 6c | 311 us | 1120 us |
| RTX 4090 / Ryzen 24c | 94 us | 313 us |
| A100 / AMD Milan 7763 | 125 us | 232 us |

The CPU/OpenMP backend these were once compared against has been removed; the
published paper reports those figures.

# Examples

```bash
# Rebuild one performance baseline for the current machine
PHOENIX --harness baselines/perf_matrix_cuda.txt warmup 1000 reps 1000 path cmp/cuda_now

# Structural gate first, then the physics diff
bin/solver/PHOENIX_integrator_plan_test
bin/dsl/PHOENIX_dsl_parser_test
```

```bash
# sequential vs fused, same binary, same line
PHOENIX <spec-line> --solver RK4 sequential --path cmp/seq --output all
PHOENIX <spec-line> --solver RK4 fused      --path cmp/fused --output all
```
