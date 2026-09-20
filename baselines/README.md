# Benchmark Harness (subplan 10)

Informal performance regression awareness — **no acceptance thresholds** (D-16/D-23).
Results are informational; correctness stays anchored on git history (D-16) and
manual physics comparison (D-51).

## How to run

```
PHOENIX --harness <spec-file> [warmup <n>] [reps <n>] [out <dir>] [detail]
```

Defaults: `warmup 10` (steps discarded before timing), `reps 100` (recorded
steady-state steps), `out` empty → results go to `<--path>/benchmarks/`. An
explicit `--harness out <dir>` (or `--benchmark path <dir>`) is an **absolute**
path and is used as-is — it is not resolved relative to the data folder.

Per config the harness:
1. appends `--benchmark warmup <n> iter <n+reps>` to the runstring (steady-state
   capture window),
2. runs `warmup + reps` steps headless, timing each step (wall clock, incl. host
   + sync overhead),
3. reports the **median** and mean µs/iteration over the `reps` recorded steps,
   plus the per-kernel breakdown (median/mean/min/max/std) from the existing
   `BenchmarkExport` aggregation.

## Spec file syntax

One **full runstring per line** (the same CLI grammar as a normal launch); blank
lines and `#` comments are ignored. Example: [`matrix.sample.txt`](matrix.sample.txt).

## Results

Results land in the resolved results dir (default `<--path>/benchmarks/`, or the
absolute `out` override):

- Console: a compact per-config table + per-kernel `textSummary` per config.
- `benchmark_harness.csv`: append-only, one row per config
  (`run_id, timestamp, git_commit, version, precision, gpu, grid, iterator,
  twin, reservoir, steps, median_us_iter, mean_us_iter, kernel_us_iter`) — diff
  across runs by filtering on `run_id`. Program version is included next to the
  git commit.
- `benchmark_harness_<run_id>.txt`: the designated verbose report —
  run header (program version, git commit, precision, device, harness settings,
  spec file) plus, per config, the complete runstring as written, the resolved
  configuration (`toRunstring()`), the key timings, and the per-kernel table.
- With `detail`: per-config `config_<i>_benchmark_<run_id>.json/.csv/_series.csv`
  (full export format, same as a `--benchmark` run).

The single-run `--benchmark` export (`benchmark_<run_id>.json/.csv/_series.csv`)
defaults to the same `<--path>/benchmarks/` folder; `--benchmark path <dir>` is
an absolute override.

> The summary CSV is appendable across runs. If the column layout ever changes,
> delete the existing `benchmark_harness.csv` so the new header is written fresh.

## Notes

- Spec lines must be self-contained valid runstrings (system, N/L/tmax/iterator/…).
  Each line must select a system (`--system gpscalar …` or `--system gptetm …`) and
  configure envelopes with `--envelope <slot> …`. A line must **not** contain
  `--benchmark` (the harness injects its own window).
- Each config runs `min(warmup + reps, t_max)` steps — set `--tmax` large enough
  for the desired sample count.
- Timing stability: expect variance between runs; rerun the same spec for an
  informal stability check. Warmup absorbs graph recording / driver ramp.
