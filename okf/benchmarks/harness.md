---
type: Benchmark
title: Benchmark harness
description: How to time a config matrix with --harness, what it writes, and how to read the summary.
resource: source/bench_harness.cpp
tags: [benchmark, harness, performance]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

Two benchmarking tools ship with the solver, and they answer different questions:

- `--harness <spec>` runs a **config matrix** — one full run string per line of a
  spec file — back to back and reports steady-state per-step wall time plus a
  per-kernel breakdown. This is the informal regression tool; it has no
  acceptance thresholds.
- `--benchmark kernels` times each kernel on its own, without simulating.

A third script, `bench/bench.py`, drives a fixed runstring across commits, build
configurations and machines. It is a shell around the binary, not a solver mode
and not `--harness`.

# How

## The spec file

One complete run string per line, the same grammar as a normal launch. Blank
lines and `#` comment lines are skipped; tokens are quote-aware, so an argument
may contain spaces, quotes, `#` and backslashes, and a `--config <file>` inside a
line is expanded. A line must **not** contain `--benchmark` — the harness injects
its own instrumentation.

```
# baselines/matrix.sample.txt
--system gpscalar --N 256 256 --L 20 20 --time 5000 --solver RK4 -bake
--system gptetm  --N 256 256 --L 20 20 --time 5000 --solver RK4 -bake
--system gpscalar --N 256 256 --L 20 20 --time 5000 --solver DP45
```

Each line is self-contained: system, grid, end time, integrator. Because the
harness stops after `warmup + reps` steps, set `--time` large enough that the
step cap, not the end time, ends the run.

## Running

```bash
PHOENIX --harness <spec-file> [warmup <n>] [reps <n>] [path <dir>] [detail]
```

| Keyword | Default | Meaning |
| --- | --- | --- |
| `warmup` | 10 | Steps discarded before timing. This is a *step* count, not a device warm-up: an idle GPU may still be at its low clock on the first pass. |
| `reps` | 100 | Steps recorded per config. |
| `path` | `<--path>/benchmarks/` | Results directory. An explicit value is used **as is** — it is not resolved relative to the data folder. |
| `detail` | off | Also write the full benchmark export per config. |

Every config is run **twice**: a clean pass without `--benchmark` for the
headline wall time, and an instrumented pass for the per-kernel numbers. The
instrumented pass uses a scratch directory (`<path>/work/`) that is removed after
each config.

`--harness` and `--runs` both take a spec file and both run many configs, but
`--runs` executes each line fully and writes its outputs, while `--harness`
discards them and reports timing.

## Output

In the results directory:

| File | Content |
| --- | --- |
| `benchmark_harness_v2.csv` | Append-only, one row per config. Created with its header when absent; never appended to with a different schema. |
| `benchmark_harness_<run_id>.txt` | The designated report: run header (version, commit, precision, device, spec file, warmup/reps), then per config the run string as written, the grid, integrator, step count, timings, the effective run string with injections, the resolved configuration, and the per-kernel table. |
| `config_<i>_benchmark_<run_id>.json/.csv/_series.csv` | With `detail`: the same export a `--benchmark` run produces. |

CSV columns:

```
run_id, timestamp, git_commit, version, precision, gpu, grid, iterator, twin,
reservoir, spec_index, config, steps, median_us_iter, mean_us_iter,
kernel_us_iter, instr_median_us_iter, instr_mean_us_iter, observer_overhead_pct
```

`spec_index` is the 0-based line position in the spec file and `config` is that
line verbatim, so a row can be traced back to its config. `twin` is on when the
system has more than one state matrix, `reservoir` when a state is marked
`& error_exclude`. `kernel_us_iter` is left empty — and printed as `n/a` — when
the instrumented pass recorded no kernels; it is never written as a fake `0.000`.

## Reading the summary

The console table has one row per config:

```
config                     steps  median_us    mean_us     instr_us    observer    kernel_us
256x256 RK4                1000   80.350       194.766     214.000     +166.3%     190.575
```

- `median_us` / `mean_us` — per-step wall time of the **clean** pass. This is the
  number that should match a plain CLI run of the same run string.
- `instr_us` — the same measurement with `--benchmark` on; the per-kernel
  breakdown comes from this pass.
- `observer` — the instrumentation overhead. It is **not** comparable across
  backends: CUDA carries per-kernel event nodes inside the captured graph, while
  Vulkan writes timestamps into an already-serial command buffer.
- `kernel_us` — sum of the per-kernel means from the instrumented pass. Indicative
  across backends, not authoritative.

Expect variance between runs; rerun the same spec as a stability check. Compare
rows by filtering the CSV on `run_id` — a single harness invocation writes one
`run_id` for all its rows.

## Per-kernel timing without a simulation

```bash
PHOENIX --benchmark kernels --system gpscalar --N 1024 1024 --L 40 40 --time 0
```

`kernels` times each kernel in isolation: `reps` timed replays of a `batch` of
launches (the median wins), after `warmup` untimed replays. `maxorder` sweeps the
summation order above what this run uses, `flushmb` controls the L2 eviction
sweep for the cold column, and `nocold` halves the run time by skipping it. It
accepts `--time 0`: capture one step, do not simulate.

The live `--benchmark` observer in a normal run is the expensive path (roughly
+128 % on CUDA against +12 % on Vulkan); prefer `kernels` when you only need
per-kernel numbers.

## The series runner

`bench/bench.py` runs a matrix of *builds* rather than a matrix of run strings:

```bash
python bench.py -c noctua2_7763_subgrids_socket.json
python bench.py -c noctua2_7763_subgrids_socket.json --dryrun --fields=grids,subgrids,threads=64 -o out.csv
```

The JSON config has `commits`, `envs`, `makes`, `threads`, `precisions`, `grids`,
`subgrids` and `likwid_metrics`; the case set is the product of all lists. Each
distinct `commits` × `envs` × `makes` combination is cloned and built once into
`bench/bins/build_<commit>_<env>_<make>` (the binary lands at `bin/PHOENIX` in
that clone), then run into `runs/<config-name>/<index>/`.

Per run, `run.json` holds `wall`, `ms/ps`, `ps/s`, `mus/it`, the CPU/GPU energy
fields, the whole commit/env/make record and the swept values. Optional tools
configured in `envs` write their own files next to it (`machinestate.json`,
`likwid.json`, `perf.out`, `nvidia.csv`) and contribute `cpu_energy_J_likwid`,
`cpu_energy_J_perf` and `gpu_energy` to `run.json`. `--dryrun` re-reads existing
directories instead of building and running; `--fields` selects CSV columns and
supports `name=value` filters; `plots.py` draws the figures from that
semicolon-separated CSV.

Device precision is not a build variant: the run string carries `--precision
fp32|fp64`, so the `precisions` axis changes the argument, not the binary.

# Why

The harness times each step itself instead of trusting the solver's own rate
figure, because a benchmark loop records no main-loop timer and the generic
rate would be computed from the sum of kernel times — a number that is not a
wall time.

It runs every config twice because instrumentation is not free and not equally
expensive on both backends. A single instrumented number would either overstate
the cost of every run or hide the per-kernel detail; two passes give the clean
headline and the breakdown, with the difference reported explicitly as the
observer cost. No threshold is imposed because the acceptable number depends on
the machine, the grid and the physics.

# Examples

A quick regression check of the integrators:

```bash
./bin/PHOENIX --harness baselines/matrix.sample.txt warmup 10 reps 100 path /tmp/h1
./bin/PHOENIX --harness baselines/matrix.sample.txt warmup 10 reps 100 path /tmp/h2
# compare the same columns of the two append-only summaries
cut -d, -f1,11,14 /tmp/h1/benchmark_harness_v2.csv
cut -d, -f1,11,14 /tmp/h2/benchmark_harness_v2.csv
```

Per-kernel cost curve for a 1024² grid:

```bash
./bin/PHOENIX --benchmark kernels reps 20 batch 32 warmup 5 maxorder 8 \
  --system gpscalar --N 1024 1024 --L 40 40 --time 0 --path bench_out
```

The checked-in performance matrices in `baselines/` are described in
[baselines and equivalence](/benchmarks/baselines.md).
