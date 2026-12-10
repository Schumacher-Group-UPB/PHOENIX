---
type: Benchmark
title: Refinement-zone benchmarks
description: Where the time of a refinement-zone superstep goes, what the optimizations and batching gained, and how accurate and how fast zones are on pulse-driven vortices.
resource: bench/zones/bench.py
tags: [benchmark, zones, refinement, performance, accuracy]
status: experimental
generated: { by: agent:phoenix-docs/1.0, at: 2026-12-10T00:00:00Z }
---

# What

Measurements of the [refinement zones](/architecture/refinement-zones-runtime.md): wall time per base step and its breakdown (B1), the effect of the superstep
optimizations (B2) and of batching (B4), and accuracy and runtime of `--zone auto` against uniform runs (B3). All drivers are in `bench/zones/`; correctness of the
optimized paths (bit identity) is a gate in `tests/zones/`, see [testing](/testing/index.md).

Machine: RTX 3070 Ti, CUDA 12.8, Vulkan 1.4, fp32 unless stated, RK4, `-bake`, 8 threads. Another process used the GPU intermittently, so every comparison is
round-robin (all configurations in each round, one discarded warm-up round) and quotes medians; ratios between rows of one table are reliable, absolute numbers
move by about 10 % with the background load.

# How

## Drivers

| Script | Use |
| --- | --- |
| `bench/zones/bench.py` | Case definitions and one headless measurement (median of `--reps` after a warm-up that fills the JIT cache). Reads the solver's `Total Runtime` line. |
| `bench/zones/interleaved.py` | Round-robin over a named set (`core`, `variants`, `b2`, `b4`, `b4long`), optionally with several executables (`--also name=<exe>`) in the same rounds; appends one JSON line per configuration. |
| `bench/zones/profile.py` | One case under Nsight Systems (graph nodes traced individually): launches and GPU time per kernel class, host CUDA API calls between two launches. |
| `bench/zones/b3/b3.py` | B3: `acc` (accuracy dumps), `timing`, `analyze`; `b3_analysis.py`, `b3_figs.py` and `b3_large.py` produce metrics, tables and figures. |

Example: `python bench/zones/interleaved.py --work <scratch> --out results.jsonl --set core --rounds 5`; B3: `python bench/zones/b3/b3.py acc --work <scratch>`, then `analyze`.

`bench/zones/results/` holds the rounds behind the B1, B2 and B4 tables (`il_core`, `il_var`, `b2_il_step3`, `b4_il`, `b4_il_quiet`); `bench/zones/b3/results/`
the accuracy metadata and timings of B3. Figures regenerate into `bench/zones/b3/figs/`.

## Cases

| Case | Setup |
| --- | --- |
| a | 400^2 base, L = 100 um, two constant-time pumps, a x2 zone of 40 x 40 um with a x4 zone of 10 x 10 um inside (the reference user case) |
| b | a plus a temporal `time iexp` pulse envelope |
| c | 128^2 base, L = 40 um, a vortex pulse, `--zone auto x8` (levels with 1/4/16/64 steps per base step) |
| ct | c with the temporal pulse |
| `_none`, `_uniform` | the same base grid without zones; the base refined to the finest resolution (1600^2, 1024^2) with the solver's own dt |

## Where the time goes (B1, case a, CUDA fused, before the optimizations)

One superstep of case a ran 918 us per base step (zones) against 91 us for the base grid alone and 404 us per step on the uniform 1600^2 grid, i.e. 7.1x faster than the
uniform run although it has 42x fewer cell-steps. The nsys profile of a superstep: 93 kernel launches, 408 us GPU time (p10):

| Item | Launches | GPU us | Share |
| --- | ---: | ---: | ---: |
| level 0 step | 1 | 25.0 | 6 % |
| level 1 steps (4) | 4 | 85.5 | 21 % |
| level 2 steps (16) | 16 | 134.1 | 33 % |
| RK snapshot copies before every step | 42 | 83.0 | 20 % |
| level transfers (fill + restrict) | 30 | 80.3 | 20 % |

* Kernels run back to back in the CUDA graph (about 0.2 us between nodes), so graph node overhead is negligible; a tiny kernel costs its own minimum of 1.0-1.2 us.
* The small levels are compute-bound at the full-grid rate: 6.4 Gcell/s on the base, 6.9 on levels 1 and 2, 6.3 on the uniform grid.
* The wall time was 2.25x the GPU time. Cause: the temporal amplitudes were uploaded with two small `cudaMemcpyAsync` per level step (42 per superstep for a, 170 for c, even for
  constant envelopes), each stream-ordered behind the previous graph replay, so about 260 us per superstep ran with the GPU idle. Vulkan uploads with a host `memcpy`
  and was GPU-bound (638 us for a, replay 548 us), faster than CUDA.
* fp64 is GPU-bound (zones 10.5x the base step, the cell-step ratio); `-bake` off costs 20 % with zones.

## Superstep optimizations (B2)

Wall time per base step in us (20 ps runs, median of 5 rounds, four binaries in the same rounds). Step 1 uploads the temporal amplitudes in bulk (one upload per slot,
level and kind, skipped when bit-equal to the host copy), step 2 ping-pongs refined levels instead of snapshot copies, step 3 fuses the transfer launches.

| Case | Before | 1 bulk upload | 2 + ping-pong | 3 + fused transfers | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA fused a | 879.7 | 577.3 | 482.7 | 445.3 | 1.96x |
| CUDA fused b | 1309.3 | 622.2 | 522.1 | 505.1 | 2.61x |
| CUDA fused c | 2391.0 | 854.8 | 747.5 | 721.2 | 3.32x |
| CUDA fused ct | 2455.2 | 868.6 | 763.7 | 746.7 | 3.29x |
| CUDA sequential a | 1656.5 | 1211.6 | 1211.0 | 1201.0 | 1.39x |
| Vulkan fused a | 645.0 | 627.6 | 526.2 | 501.0 | 1.29x |
| Vulkan fused c | 982.3 | 930.3 | 809.9 | 789.9 | 1.25x |
| CUDA fused a_none (batched, 300 ps) | 47.6 | 32.7 | 32.6 | 32.8 | 1.47x |
| CUDA fused b_none (batched, 300 ps) | 73.1 | 38.1 | 38.1 | 38.1 | 1.90x |

The bulk upload also speeds up zone-free runs with temporal envelopes (the base path had the same two uploads per folded step). Final nsys profile of case a: 33 launches
(21 steps, 10 transfers, 2 level-0 snapshots), GPU time 327.5 us p10 (steps 251.4, transfers 67.5, snapshots 8.7), launch period 429 us. Zones against the uniform fine grid: about 14x for a.
Sequential execution gains from step 1 only; Vulkan from steps 2 and 3 only.

A kernel thread that handled several components in one loop was not bit-identical on CUDA (nvcc contracts `acc + s * w` chains into fma differently when two accumulator
chains share a basic block); one thread per (entry, component) is, which is why the gate compares atlases byte for byte.

## Batching with zones (B4)

Steady state, 300 ps, CUDA fused, medians in us per base step (a, b: 9553 steps; c: 6049; about 30 % background GPU load; `interleaved.py --set b4long`):

| Case | Without batching zones (B2 build) | Default batching | `batch 4` | `batch 8` | `nobatch` | Default vs B2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a | 416.3 | 362.7 | 376.5 | 367.8 | 414.9 | -12.9 % |
| b | 464.4 | 402.4 | 418.8 | 408.2 | 464.7 | -13.3 % |
| c (x8) | 694.8 | 672.0 | 697.3 | 686.7 | 712.2 | -3.3 % |

Batching saves about the host launch cost per superstep (about 55 us): 13 % for x2/x4, 3 % for x8 where the step kernels dominate. On 20 ps runs it is a net loss for the
zone cases (a: 441 against 426 us; c: 1733 against 684 us), because every plan re-record walks the superstep `2K + 1` times and a batch change or a shorter last batch re-records;
for x8 that is about 1 s per record. Runs without zones are unchanged (a_none 31.4 us, `nobatch` 102.0 us). `nobatch` matches the unbatched build.

## Accuracy and runtime on vortices (B3)

Setup: gpscalar, no noise, periodic 128^2 base (L = 40 um), RK4 fused, dt0 = 0.04 ps, 20 ps (500 base steps), a homogeneous pump started at the fixed point so that the only dynamics is what
the vortices radiate. The vortex is a constant pulse (`0.004 add width 2 2 charge m exponent 2 type gauss`). S1: charge +1 at the origin. S2: +1 and -1 at x = -/+8 um (two zone stacks).
S1c: S1 on an under-resolved 64^2 base. References are uniform runs of the same factor on node-aligned grids, so fine cell g sits exactly at level cell g (see
[zone coordinates](/architecture/refinement-zones.md)). CUDA fp64 for accuracy; zone runs are repeated to 2, 4, 8, 12, 16, 20 ps because the finest atlases are dumped at the end only.

Relative L2 error of psi against the fine run of the same factor, whole domain, 20 ps:

| Scenario | Factor | Base, no zones | Zones | Fine x2 / x4 vs fine x8 |
| --- | --- | ---: | ---: | ---: |
| S1 | x2 / x4 / x8 | 7.4e-3 / 8.8e-3 / 9.1e-3 | 7.1e-3 / 7.9e-3 / 7.9e-3 | 3.2e-3 / 1.1e-3 |
| S2 | x2 / x4 / x8 | 3.7e-2 / 4.3e-2 / 4.4e-2 | 3.6e-2 / 3.9e-2 / 3.8e-2 | 1.4e-2 / 3.8e-3 |
| S1c | x2 / x4 / x8 | 2.0e-2 / 2.3e-2 / 2.3e-2 | 1.9e-2 / 2.0e-2 / 1.9e-2 | 8.8e-3 / 2.7e-3 |

Error in the footprint of the finest x8 zone over time:

| Scenario | Run | 2 ps | 8 ps | 20 ps |
| --- | --- | ---: | ---: | ---: |
| S1 | zones | 2.5e-4 | 1.1e-3 | 1.1e-2 |
| S1 | base, no zones | 5.7e-3 | 6.1e-3 | 1.25e-2 |
| S2 | zones | 5.0e-4 | 7.4e-3 | 3.2e-2 |
| S2 | base, no zones | 7.8e-3 | 1.5e-2 | 4.2e-2 |
| S1c | zones | 3.8e-4 | 2.0e-3 | 2.5e-2 |
| S1c | base, no zones | 2.2e-2 | 2.3e-2 | 2.4e-2 |

![S1 panels](assets/refinement-zones/S1_panels.png)
![S1 error](assets/refinement-zones/S1_error.png)

Every run ends with the same vortex content (none lost or created); the norm of zone runs stays within 1e-4 (S1, S1c) and 6.2e-4 (S2) of the fine run. Cores are tracked to 1e-3 to 6e-3 um up to 12 ps (base: 0.002-0.04 um).

Runtime to 20 ps (solver `Total Runtime`, median of 3 interleaved rounds, periodic base, unbatched):

| Scenario | Precision | Base | x2 | x4 | x8 | Fine x2 | Fine x4 | Fine x8 | Speed-up x2 / x4 / x8 vs matching fine |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S1 | fp64 | 0.07 s | 0.12 s | 0.50 s | 3.63 s | 0.55 s | 6.86 s | 106.6 s | 4.6x / 13.6x / 29.4x |
| S2 | fp64 | 0.07 s | 0.15 s | 0.71 s | 6.39 s | 0.56 s | 6.86 s | 107.3 s | 3.7x / 9.6x / 16.8x |
| S1c | fp64 | 0.09 s | 0.20 s | 1.05 s | 6.59 s | 0.47 s | 4.60 s | 65.5 s | 2.4x / 4.4x / 9.9x |
| S1 | fp32 | 0.05 s | 0.05 s | 0.12 s | 0.45 s | 0.22 s | 1.21 s | 10.3 s | 4.2x / 9.9x / 23.0x |
| S2 | fp32 | 0.05 s | 0.06 s | 0.14 s | 0.61 s | 0.19 s | 1.10 s | 18.4 s | 3.2x / 7.9x / 30.1x |
| S1c | fp32 | 0.06 s | 0.08 s | 0.17 s | 0.65 s | 0.25 s | 1.10 s | 7.9 s | 2.9x / 6.4x / 12.3x |

![Runtime](assets/refinement-zones/runtime.png)

Reading:

1. Locally the zones work. Early in a run x4 and x8 cut the error in the zone footprint by 1-2 orders of magnitude (S1 x8 at 2 ps: 23x); a factor 3-10 persists until 8-12 ps.
2. The advantage decays to about 1x by 16-20 ps in every scenario, so for whole-domain observables zones buy only 1.1-1.2x at 20 ps, independent of x2/x4/x8; a uniform x2 run beats x8
   zones (S1: 0.55 s at 3.2e-3 against 3.6 s at 7.9e-3).
3. Zones are 4-30x cheaper than the matching fine run; an x8 stack costs 50-100x the base in fp64 and 10-13x in fp32. The gain is largest on an under-resolved base (S1c).
4. A run on a `zero` boundary is batched: x2/x4/x8 are 1.1x / 3.1x / 8.7x faster than fine (S1, fp32), the x8 run dominated by plan re-records on a 20 ps run (with `nobatch` 0.69 s, about 16x).

### Larger zones (S1)

`--zone auto x<f> min <cells>` gives finest zones of 4.4 um (standard), 10.1 um (`min 32`) and 18.0 um (`min 57`, 45 % of the domain). Relative L2 error of psi in the fixed central region
(the standard footprint, 196 base cells) against the fine run of the same factor:

| Variant | 2 ps | 4 ps | 8 ps | 12 ps | 16 ps | 20 ps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| x4 standard | 2.6e-4 | 5.9e-4 | 1.05e-3 | 4.2e-3 | 7.8e-3 | 1.11e-2 |
| x4, 10 um | 2.4e-4 | 2.0e-4 | 1.04e-3 | 4.8e-3 | 6.7e-3 | 9.2e-3 |
| x4, 18 um | 1.4e-5 | 1.4e-4 | 9.2e-4 | 4.3e-3 | 5.1e-3 | 6.7e-3 |
| x8 standard | 2.5e-4 | 2.9e-4 | 1.07e-3 | 4.4e-3 | 7.5e-3 | 1.08e-2 |
| x8, 10 um | 1.5e-4 | 1.6e-4 | 9.7e-4 | 4.7e-3 | 6.4e-3 | 9.0e-3 |
| uniform base | 5.5e-3 | 4.7e-3 | 5.8e-3 | 5.3e-3 | 9.7e-3 | 1.2e-2 |

Runtime (fp64, 20 ps, a slower machine state than the table above): x4 standard 1.2 s, 10 um 3.0 s, 18 um 6.3 s, fine x4 17.4 s.

![Larger zones, error](assets/refinement-zones/S1L_error.png)
![Larger zones, error maps](assets/refinement-zones/S1L_maps.png)

The late error does not come from the zones being too small: it grows from about 1e-3 at 8 ps to 4e-3 at 12 ps for every zone size, and even the 18 um zone cuts the late error by only about 40 %
at 5x the cost of the standard zone. The error maps show a short-wavelength pattern (2-4 base cells) over the whole periodic domain, of similar amplitude inside and outside the zones and without
features at their edges. Whether it is radiation that the base under-resolves and that returns through the periodic domain, or an amplifying instability seeded by the base discretization, is not
isolated (an absorbing boundary or a larger domain would separate the two).

## Caveats

* Runs end one step late when the accumulated time of T/dt steps falls just short of T (20 ps at 0.04 ps ended at 20.04 ps); this also happens without zones and is about 1 % in complex psi,
  as large as the zone errors above, so the B3 end and dump times are requested slightly early.
* B3 covers 20 ps and gpscalar only; no nlse2d norm scenario. S2's footprint error jumps between 2 and 4 ps (x8: 5e-4 to 4.5e-3) for a reason that is not investigated.
