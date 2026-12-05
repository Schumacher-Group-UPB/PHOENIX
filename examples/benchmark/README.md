![banner](../../resources/banner.png)

# Benchmark - reproducing Figs. 4 and 5 of the PHOENIX paper

The notebook [`example.ipynb`](example.ipynb) reproduces the performance figures
of

> J. Wingenbach, D. Bauch, X. Ma, R. Schade, C. Plessl, S. Schumacher,
> *PHOENIX - Paderborn highly optimized and energy efficient solver for
> two-dimensional nonlinear Schrodinger equations with integrated extensions*,
> Comput. Phys. Commun. **300** (2025) 108958,
> [arXiv:2411.18341](https://arxiv.org/abs/2411.18341)

on the machine it runs on, for **both compute backends of one binary**
(`--backend cuda` and `--backend vulkan`) and **both execution strategies**
(`sequential` and `fused`):

| Figure | Content |
|---|---|
| `assets/fig4_update_rate_sequential.png` | grid point update rate `U = N^2 / t_iter` over the grid size `N`, fp32 and fp64, for the subgrid layouts `1x1, 2x1, 4x1, 8x1`, batched and unbatched, sequential execution |
| `assets/fig4_update_rate_fused.png` | the same, fused execution |
| `assets/fig5_kernels_sequential.png` | per-kernel rates for a sequential step: derivative, two-term sum, five-term sum, all kernels |
| `assets/fig5_kernels_fused.png` | per-kernel rates for a fused step: the fused kernel, its snapshot copy, all kernels |

There is a second notebook, [`example_plain.ipynb`](example_plain.ipynb), that
reproduces the same Fig. 4 from **plain headless runs** (no `--harness`, no
`--benchmark`) and overlays the two:

| Figure | Content |
|---|---|
| `assets/fig4_plain_sequential.png` | Fig. 4 for sequential execution, measured by ordinary runs |
| `assets/fig4_plain_fused.png` | the same for fused execution |
| `assets/fig4_harness_vs_plain.png` | parity plot: `--harness` median vs plain-run mean, per configuration |

And a third, [`example_old.ipynb`](example_old.ipynb), which repeats the
measurement against the archived **v0.3.2** baseline binary:

| Figure | Content |
|---|---|
| `assets/fig4_old_binary.png` | the v0.3.2 baseline on its own, paper layout |
| `assets/fig4_old_vs_new.png` | baseline and current build side by side |
| `assets/fig4_old_speedup.png` | rate ratio (current / baseline) per subgrid layout |

Both are built from PHOENIX's own instrumentation - nothing is timed in Python:

| Run mode | What it reports | Figure |
|---|---|---|
| `--harness` | steady-state wall time per solver step (`median_us_iter`) | Fig. 4 |
| `--benchmark kernels` | every kernel of one step, measured on its own | Fig. 5 |

## Running it

Prerequisites:

* a built `bin/PHOENIX.exe` (or `bin/PHOENIX`), compiled with at least the two
  backends you want to compare (`--capabilities-json` lists them),
* `pip install .` from the repository root (the notebook also adds the checkout
  to `sys.path`),
* **an idle GPU**. A game, a video or a browser animation on the same card
  costs a factor of two to three and produces noise that looks like physics. The
  notebook's preflight cell samples `nvidia-smi` and warns, but it cannot close
  anything for you.

Then open `example.ipynb` and run it top to bottom. Controls are in the first
code cell:

| Setting | Default | Meaning |
|---|---|---|
| `QUICK` | `False` | five grid sizes instead of twelve (smoke test / CI) |
| `SKIP_EXISTING` | `True` | reuse finished sweeps; delete `runs/` to start over |
| `SAVE_FIGURES` | `True` | write the PNGs into `assets/` |
| `CHECK_GPU_IDLE` | `True` | sample `nvidia-smi` before collecting |
| `GRIDS` | 64 ... 4096 | must be divisible by the largest subgrid count (8) |
| `SUBGRIDS` | `1x1, 2x1, 4x1, 8x1` | the paper's GPU layouts |
| `EXEC_MODES` | `sequential`, `fused` | one figure per execution strategy |
| `HARNESS_WARMUP` / `HARNESS_REPS` | 100 / 300 | steps discarded / recorded per config |
| `KERNEL_WARMUP` / `KERNEL_BATCH` / `KERNEL_REPS` | 5 / 32 / 20 | isolated kernel protocol |

A full cold run compiles on the order of 2000 kernels and takes roughly an hour
(CUDA `slangc`/NVRTC plus Vulkan SPIR-V, and the fused variants compile a
separate kernel per tile and grid); afterwards the JIT disk cache makes a re-run
a few minutes. `QUICK = True` cuts that to roughly a third.

The kernel cache is global, not per notebook or per `--path`: `PHOENIX_CACHE_DIR`
if set, else `~/.cache/phoenix` (`%USERPROFILE%\.cache\phoenix` on Windows).
Every harness sweep, isolated-kernel run and interactive launch shares it, and
the key is the emitted source plus the device/driver/architecture tag, so a
configuration compiled once is reused across processes and builds.

## Sanity check: the same Fig. 4 from plain headless runs

`--harness` runs every configuration twice and injects `--benchmark` into the
second pass, so it is fair to ask whether the instrument changes the number it
reports. `example_plain.ipynb` answers that with an ordinary simulation per
configuration:

```
--system nlse2d --N <n> <n> --L 20 20 --precision <fp32|fp64> --backend <cuda|vulkan>
--solver RK4 <sequential|fused> subgrid <c> <r> <batch auto|nobatch>
-headless --cli less --time 6.4 step 0.01
--process output scalar every 320it exactly
```

The solver then reports its own steady-state rate at the end of the run:

```
Preparation: 1.29103 s
Total Runtime: 0.0364565 s --> ... --> 121.522 mus/it
```

`Total Runtime` excludes the first output interval (first-use JIT + warm-up) and
divides by the iterations actually advanced, so `mus/it` is directly the
paper's `t_iter`. The output cadence is what creates the window: the first
output lands at iteration 320 and is discarded, the second at 640, so exactly
320 steps are measured; 320 is a multiple of 16 so `batch auto` picks the same
batch length as in the harness sweep. `scalar` is the only channel, so no matrix
writes land inside the window.

The notebook verifies its own parse against `times.txt` (PHOENIX's per-output
timing table): the sum of all `Main-Loop` samples after the first must equal the
reported `Total Runtime` - 768 configurations, zero mismatches in the reference
run.

Then it compares the two sources. The harness reports a **median** per-step
wall time over 300 recorded steps; a plain run reports the **mean** over 320
steps. Expect agreement within a few percent; a systematic offset means the
instrument is in the way (harness higher) or the plain run pays for something
the harness avoids (plain higher).

The plain notebook covers Fig. 4 only: a normal run has no per-kernel numbers,
so Fig. 5 stays with `--benchmark kernels`.

## Comparing against the archived v0.3.2 baseline

`example_old.ipynb` repeats the Fig. 4 measurement against
`bin/gpu/PHOENIX_gpu_fp32_BASELINE.exe`, the archived **v0.3.2** build (it
announces itself in its banner). That binary predates the current command line,
so the runstring was re-derived from its `--help`:

| current | v0.3.2 |
|---|---|
| `--system nlse2d` | *(none - one built-in polariton model, configured by flags)* |
| `--precision fp32`, `--backend cuda` | *(build-time: single precision, CUDA only)* |
| `--solver RK4 sequential subgrid C R batch auto` | `--iterator RK4 --subgrids C R` |
| `--process output scalar every 320it exactly` | `--outEvery 3.2 --process output scalar` |
| `-headless` | `-nosfml` |
| *(default: zero boundaries)* | `--boundary zero zero` (its default is `zero periodic`) |
| *(nothing to disable)* | `--gammaC 0 --gammaR 0 --R 0 --gr 0 --gc 1` |
| `--runs <spec>` | *(none: one process per configuration)* |

The two ingredients that make the physics comparable are the zero boundary on
both axes (`--boundary zero zero` for v0.3.2, which defaults to `zero periodic`;
the current solver already defaults to `zero`) and zeroing the damping, the pump
and the reservoir coupling, which leaves
`i dpsi/dt = -1/2m lap(psi) + g|psi|^2 psi`. The timestep protocol is identical
to the plain notebook: 640 steps of `dt = 0.01 ps` with output every 3.2 ps.

Three asymmetries are deliberate and documented in the notebook:

1. **More work on the old side.** v0.3.2 integrates the polariton GPE, so each
   step also updates a reservoir field that `nlse2d` does not have.
2. **Batching on the new side.** The baseline has no plan batching at all, so
   the notebook reports both the batched and the unbatched ratio; the unbatched
   column is the like-for-like one.
3. **Different averaging, same window.** The baseline's headline `mus/it` covers
   the whole run, while the current solver prints its steady window. The
   notebook therefore takes the last output interval out of both `times.txt`
   files - the same steps 321-640 - and compares those.

The baseline also prints `Total allocated space for Device Matrices`, which the
notebook turns into bytes per grid point (56 B/point at these grids) and uses
for the L2-capacity marker instead of an estimate.

## Execution strategies

| Mode | One step | Kernels per subgrid |
|---|---|---|
| `--solver RK4 sequential` | the classic path: derivative, intermediate sum, derivative, ..., final sum | `K1..K4`, `Sum for K1..K4` |
| `--solver RK4 fused` | the whole fixed-step plan as ONE tiled kernel, stages kept in shared memory | `FusedRK` + one `FusedRK snapshot` copy |

The fused strategy reads the state once into the tile and writes it once, so a
fused step moves 32 byte per grid point in fp32 (snapshot + fused kernel)
against 248 byte for the five stage kernels. That is what its figure is there to
show - and why the fused bounds sit an order of magnitude higher.

Two things to know about the fused runs:

* the **tile is chosen by the solver**, not by the notebook: `--solver ... tile`
  is a separate knob (the shared-memory fit probe picks the largest tile that
  still fills the device) and is left at its default here, so the four coloured
  lines are a *subgrid* sweep in both figures;
* if **no tile fits** the shared-memory budget (or the scheme is adaptive), the
  solver silently falls back to the sequential path. A fused grid whose step
  contains no `FusedRK` row is dropped from the figure with a warning rather
  than being plotted as if it were fused.

## What the notebook measures

### Figure 4 - `--harness`

One runstring per (mode, precision, grid size), 32 sweeps (2 execution modes x
2 backends x 2 batch modes x 4 subgrid layouts), each with 24 configs. Three
details decide whether the number means anything:

* **Warm-up must exceed the plan batch.** With `--solver batch auto` the solver
  folds up to 16 fixed steps into one submission, so one `iterate()` call is not
  one step, and the first call also carries the first-use JIT compile. A
  `warmup 2 reps 5` run measures that call and reports nonsense (7357 us/step
  for a 64x64 grid, against 22 us/step for 128x128 with a proper warm-up). The
  notebook uses 100 + 300, which leaves at most a few dozen samples for a
  batched (`1x1`) run and 300 for an unbatched one.
* **No output boundary inside the window.** Every output, FFT or timeline
  boundary ends the plan and forces a re-record; the spec lines therefore write
  one scalar line per 10^6 iterations.
* **Only the clean pass is used.** `--harness` also runs an instrumented pass
  for the per-kernel breakdown; its per-step time is 2-10x the clean one (the
  live observer costs about **+128 % on CUDA** and ~+12 % on Vulkan) and is not
  comparable across backends.

### Figure 5 - `--benchmark kernels`

One process per (mode, backend, grid size) - 2 x 2 x 12 = 48 runs - because the
mode measures a single configuration and `--runs` cannot batch it (that mode
always simulates). Three flags matter:

* `--solver ... nobatch` - otherwise the recorded plan holds 16 steps, so
  `launches_per_step` in the report is the batch length and the per-step totals
  are off by that factor.
* `--jit stall` - otherwise the one captured step is timed while the remaining
  stage kernels compile in the background; identical derivative kernels then
  came out 3.6 / 38.9 / 26.9 / 24.4 us instead of ~7 us.
* `--benchmark kernels ... nocold` - the optional cold column subtracts an
  L2-eviction sweep, and CUDA and Vulkan default to different sweep sizes
  (`flushmb`), so it is not used for a cross-backend line.
* `--time 0` is accepted in this mode: it captures one step to learn the
  launches and then does not simulate, which is exactly what the notebook wants.

The per-step cost of a kernel family is `sum(hot_us * launches_per_step)` over
its rows (the derivative kernel runs once per RK stage and once per subgrid, the
fused kernel once per subgrid), and `U = N^2 / t_step`. Families are keyed by the
report's row labels:

| mode | family | rows | traffic per update (fp32) |
|---|---|---|---|
| sequential | derivative | `K1`, `K2`, `K3`, `K4` | 3 reads + 1 write = 32 B |
| sequential | two-term sum | `Sum for K1`, `Sum for K2`, `Sum for K3` | 2 + 1 = 24 B |
| sequential | five-term sum | `Sum for K4` | 5 + 1 = 48 B |
| sequential | all kernels | every step row (incl. the halo exchange, where the layout has one) | 23 + 8 = 248 B |
| fused | fused RK | `FusedRK` | 1 + 1 = 16 B |
| fused | fused snapshot | `FusedRK snapshot` | 1 + 1 = 16 B |
| fused | all kernels | every step row (incl. the halo exchange, where the layout has one) | 2 + 2 = 32 B |

The fused byte figures are the compulsory floor and ignore the halo overlap
between tiles, the same convention the paper uses for the derivative kernel's
"3 reads".

## The system: `nlse2d`, not `gpscalar`

The benchmarks use `systems/nlse2d.system` - the paper's scalar case: one
complex state, no reservoir, no pump, no smoothing. That is what makes the
48 byte per grid point (fp32) / 96 byte (fp64) of the paper's roofline hold.

The default `gpscalar` system carries a reservoir (two state matrices, plus
pump/potential/pulse envelopes), so it moves twice the data per update and
launches a different kernel set. Its curves would sit far below the paper's
bounds for reasons that have nothing to do with performance, and its kernels are
not the ones in the paper's Fig. 5.

## Bounds are literature values

The paper's dashed (L2 cache) and dotted (memory) lines are measured bandwidths
from Table 2 of the paper (`gpu-benches`). PHOENIX measures only the DRAM point
(a 128 MB copy probe, reported at startup and in every benchmark report), so
both lines in the notebook come from the `DEVICE_SPECS` table in the first code
cell, listed below. The solver keeps the datasheet and measured figures apart:
the start-up banner prints the **datasheet** bandwidth, while the benchmark
report prints the **measured copy** probe, and both are labelled. In the
per-kernel cost export the denominator is explicit - the column is
`pct_of_measured_peak` and the table header `%measured_peak` (formerly
`pct_of_peak` / `%peak`).

| value | RTX 3070 Ti | source |
|---|---|---|
| L2 size | 4 MiB | GA104 datasheet |
| L2 bandwidth | ~3400 GB/s | **estimate** |
| DRAM bandwidth | 608.3 GB/s | 19 Gbps x 256 bit GDDR6X |
| fp32 / fp64 | 21.7 / 0.339 TFLOP/s | device specifications |

The L2 number is the cache/memory ratio of the Ada consumer cards in the paper's
Table 2 (~5.7x) applied to this card. It only moves the dashed line; replace it
with a measured `gpu-benches` value if you have one. The fp64 throughput bound
(`P_fp64 / (bytes_per_update * 1/3)`) is why the fp64 panel flattens at about
2 GUP/s on a consumer die: 1/64-rate double precision, not bandwidth.

To benchmark another device, add an entry to `DEVICE_SPECS` under the name
`--list-devices json` reports. The notebook refuses to plot without one rather
than silently drawing the wrong bounds.

## Why the 3070 Ti never reaches the L2 bound

The paper's 4060 Ti peaks at ~6 GUP/s, i.e. *at* its L2 bound. Ours peaks at
~2.8 and sits on the DRAM line. That is the expected result for a card with
eight times less L2, and the arithmetic is short enough to check against the
figure:

| | RTX 4060 Ti (paper) | RTX 3070 Ti (here) |
|---|---|---|
| L2 | 32 MiB | 4 MiB |
| DRAM | 275 GB/s (paper) / 288 datasheet | 608.3 GB/s |
| traffic per step, fp32 | 248 B/point | 248 B/point |
| DRAM bound | 1.1 GUP/s | 2.45 GUP/s |
| L2 bound | 6.4 GUP/s | 13.7 GUP/s (estimate) |
| peak in Fig. 4 | 6.1 GUP/s = 1.5 TB/s | 2.5-2.8 GUP/s = 620-690 GB/s |
| step leaves the L2 at | N ~ 610 | N ~ 215 |

The peak of the paper's curve is a *cache* effect: 6.1 GUP/s x 248 B is
1.5 TB/s, which no DRAM on that card can deliver. It needs the ~90 B/point
working set of a step to fit in L2 - and that same estimate puts the paper's own
L2 limit at `N ~ 611`, exactly where its curve peaks.

With 4 MiB the step leaves the cache at `N ~ 215`, and at that size a step only
streams ~11 MB, i.e. ~19 us at the datasheet bandwidth, while launching the ~10
kernels of a step costs ~17-20 us on its own. The L2-resident region is
therefore hidden behind launch latency: the curve peaks at `N ~ 256` at
~2.6-3 GUP/s and then follows the DRAM line. That is what the figure shows, and
the figure now says so - the y-range follows the data instead of the unreachable
L2 bound, and the dotted vertical line marks the `N` beyond which the step no
longer fits in the cache.

Two consequences worth keeping in mind:

* For `N >= 2048` both cards are DRAM-bound, and there the 3070 Ti should be
  ~2.2x the 4060 Ti. The paper's curves converge to ~1.2-1.5 GUP/s at
  `N = 4096`; ours sit at ~2.4-2.5. Compare the right-hand end of the curves,
  not the peak.
* fp64 is not bandwidth-limited at all: 0.73-0.75 GUP/s is 60% of the fp64 DRAM
  bound and 37% of the fp64 *compute* bound (1/64 rate on GA104). The fp64 panel
  is a compute measurement, not a memory one.

And run it on an idle card. A competing game can cut the achieved bandwidth by
2-3x; the numbers above were taken at 8% utilisation, where the fp32 curve lands
at 92-114% of the datasheet. The notebook prints exactly that roofline check
(peak rate x the traffic model, in GB/s and as a percentage of the datasheet)
under the figure.

## Batching: why the bottom row is nearly a copy of the top one

`Solver::computeBatchSteps()` disables plan batching as soon as a run uses more
than one subgrid (the halo rings are exchanged once at the plan head). So with
`--solver ... batch auto`, only the `1x1` curve can change, and the `2x1`,
`4x1`, `8x1` curves are identical in both rows by construction. The notebook
prints that check after Figure 4 instead of leaving the reader to wonder.

The top row is the case the paper measured (one graph/command-buffer submission
per step). The bottom row is what the current default buys.

## Output layout

```
examples/benchmark/
  example.ipynb        # harness + isolated kernels (Figs. 4 and 5)
  example_plain.ipynb  # plain headless runs (Fig. 4 cross-check)
  example_old.ipynb    # the same against the archived v0.3.2 binary
  runs/
    harness/<mode>/<backend>/<batch>/<CxR>/benchmark_harness_v2.csv # Fig. 4 numbers (+ spec_index, config)
    harness/<mode>/<backend>/<batch>/<CxR>/spec.txt                 # the exact runstrings
    harness/<mode>/<backend>/<batch>/<CxR>/benchmark_harness_*.txt  # full report
    kernels/<mode>/<backend>/kernel_bench.csv                       # Fig. 5 numbers (append)
    kernels/<mode>/<backend>/kernel_bench_*.txt                     # one report per grid
    kernels/<mode>/<backend>/layout.json                            # layout of that sweep
    plain/<mode>/<backend>/<batch>/<CxR>/cfg_NNN/                   # one plain run per config
    plain/<mode>/<backend>/<batch>/<CxR>/plain_runs.csv             # parsed mus/it
    old/<CxR>/N<n>/                                                # one v0.3.2 run per config
    old/<CxR>/old_runs.csv                                          # parsed mus/it
  assets/fig4_update_rate_sequential.png
  assets/fig4_update_rate_fused.png
  assets/fig5_kernels_sequential.png
  assets/fig5_kernels_fused.png
  assets/fig4_plain_sequential.png
  assets/fig4_plain_fused.png
  assets/fig4_harness_vs_plain.png
  assets/fig4_old_binary.png
  assets/fig4_old_vs_new.png
  assets/fig4_old_speedup.png
```

`runs/` and `assets/` are git-ignored (see the repository `.gitignore`).

## Caveats

1. Neither `benchmark_harness_v2.csv` nor `kernel_bench.csv` records the backend -
   both append and both carry the same device name for CUDA and Vulkan. The
   notebook therefore uses one output directory per backend and never merges
   them; keep that convention if you extend it. `benchmark_harness_v2.csv` does
   add `spec_index` and `config` (the per-config runstring); its kernel
   column prints `n/a` in the table when the instrumented pass recorded no
   kernels (the `kernel_us_iter` CSV cell stays empty).
2. `kernel_bench.csv` does not record the subgrid layout either, so the notebook
   stamps `layout.json` next to it and wipes the CSV when the layout changes.
3. The kernel row labels (`K1`, `Sum for K1`, `FusedRK`, ...) come from the
   solver's current verb names. If a future version renames them,
   `kernel_group()` is the one place to update - it maps labels onto the
   families of each execution strategy.
4. Kernel numbers are **cache-hot** (batched back-to-back launches). That is the
   right analogue of the paper's single-kernel builds, where the running kernel
   owned the cache, but it is the best case for a kernel in isolation. The
   `cold` column of the same report is the other end of the range; drop `nocold`
   to get it (and pass the same `flushmb` to both backends before comparing).
5. A fused figure is only as good as the fallback check: the report does not say
   which tile was used, so the notebook can detect "fused fell back to
   sequential" (no `FusedRK` row) but not "fused used an unusual tile".
6. The plain-run notebook fixes `--time ... step 0.01` and measures a 640-step window
   (320 preparation + 320 measured). The per-step cost does not depend on `dt`
   for this system - the kernels are identical - but the number of measured
   steps sets how much submission jitter is averaged. Raise `MEASURED_STEPS`
   (keep it a multiple of 16) for a longer window.
7. Absolute numbers are not comparable to the paper - only the shape, the
   ordering of the layouts and the distance from the bounds.
