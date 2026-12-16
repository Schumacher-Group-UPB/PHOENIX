---
type: Architecture
title: Compute backends
description: The backend-neutral Dispatcher contract, its CUDA-graph and Vulkan-command-buffer realisations, buffers, device FFT and RNG, capability negotiation and autotuning.
resource: include/backend/dispatcher.hpp
tags: [backend, cuda, vulkan, dispatcher, buffers, fft, rng, autotuning]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

`PHOENIX::Dispatcher` (`include/backend/dispatcher.hpp`) is the seam between the
solver and the two compute backends. It is one abstract class with two concrete
implementations — `DispatcherCUDA` (CUDA-graph plan) and `DispatcherVulkan` (one
reusable command buffer) — plus a body of backend-neutral code that both reuse
unchanged: the RK step verbs in `dispatcher_steps.hpp`, the reduction verbs in
`source/backend/dispatcher.cpp`, the JIT kernel runtime in
`source/backend/kernel_runtime.cpp` (with its emission, compile-worker and debug-dump
units listed in [the kernel DSL](/architecture/dsl.md#how-the-runtime-is-split)),
and the host/device `Buffer` contract in
`include/backend/buffer.hpp`.

Above it sits [the solver](/architecture/solver.md) and
[the integrators](/architecture/integrators.md); below it sit the DSL kernels of
[the kernel DSL](/architecture/dsl.md) and the vendor libraries (CUDA runtime,
cuFFT, cuRAND, NVRTC; Vulkan, VMA, VkFFT). This concept describes that layer only.

# How

## The architectural rule and the seam that enforces it

Backend-neutral code must not acquire a backend-specific dependency: no
`cuda_runtime.h`, no `thrust`, no `vulkan.hpp`, no `solver/solver.hpp`. The seam
is three things, and only three:

1. **The protected plan-primitive block** of `Dispatcher`
   (`beginPlanRecord`, `endPlanRecord`, `replayPlan`, `teardownPlan`,
   `planStream`, `planRecorded`). It is `protected` on purpose: the recording
   protocol is sealed, so no code outside the dispatcher can leave a
   half-recorded plan behind. `Dispatcher::solverSequence` and
   `Dispatcher::timeBatched` are its only two callers.
2. **`include/solver/solver_access.hpp`** — the complete `Solver` surface the
   neutral `KernelRuntime` is allowed to touch (`solverSystem`,
   `solverHaloMapSize`, `solverPumpCount`, `solverMarkParametersDirty`, …),
   defined out of line in `source/solver/solver.cpp` which alone sees the real
   `Solver`.
3. **`source/backend/dispatcher_factory.cpp`** — the single translation unit that
   includes a concrete backend header, and the only place where a `--backend`
   string becomes an object. `cmake/sources.cmake` mirrors the rule: the CUDA
   tree is compiled only under `PHOENIX_BACKEND_CUDA`, the Vulkan tree only under
   `PHOENIX_BACKEND_VULKAN`.

Consequences visible in the code: `dispatcher.hpp` forward-declares `Solver` and
`DeviceMatrix`; `KernelRuntime` names `SystemParameters` (host-safe) rather than
`Solver`; `LaunchShape`, `StreamHandle` and `DeviceAddress`
(`include/backend/launch_types.hpp`) replace `dim3`, `cudaStream_t` and raw
pointers so one argument layout serves both backends.

## The contract

| Member | Kind | Backend supplies |
| --- | --- | --- |
| `solverSequence(content)` | neutral | nothing — records, or replays |
| `launchInPlan(key, bindings, subgrid, shape, label)`, `transformFFT(fft, in, out, n0, n1, dir)` | neutral | nothing — the step verbs for an iterator with no RK stages (SSFM) |
| `reduceErrorNorms()`, `fetchErrorNorms()`, `commitCandidate()` | neutral | nothing — the adaptive controller's reductions, readback and accept copy |
| `setPlanBatchSteps(k)` / `planBatchSteps()` | neutral | nothing |
| `invalidate()` | virtual | mark dirty so the next sequence re-records |
| `getBuffer(bytes, flags, name)` | virtual | `BufferCUDA` / `BufferVulkan` |
| `getFFT()` | virtual | cuFFT / VkFFT handle |
| `getRNG()` | virtual | `RngCUDA` / `RngPhilox` |
| `makeAutotuner()` | virtual | `AutotunerCUDA` / `AutotunerVulkan`, or null |
| `fusedSharedMemoryBudget()`, `deviceMultiprocessorCount()` | virtual with defaults | device limits for the fused tile probe |
| `parameters()`, `createParameter()`, `setParameter()`, `getParameter()` | neutral | `DeviceArguments`, lazily built |
| reduction verbs (`reduceNorm`, `reduceExtrema`, `reduceAbs`, `reduceSum`, `reduceStats`) | neutral | only `Buffer` and `getBuffer()` |
| `gatherRegion`, `gatherSamples` | neutral | one staging buffer and a readback |
| `haloToFullGrid`, `fullGridToHalos` | virtual | both call the neutral `launchHaloGridTransfer` |
| step verbs, `synchronizeHalos`, `launchFusedRK` | neutral, in `dispatcher_steps.hpp` | nothing |
| `timeBatched`, `recordTimestamp`, `resolveTimestampPairs` | neutral + virtual | timestamps inside the plan |
| `synchronizeDevice()` | virtual | `cudaDeviceSynchronize` / `queue.waitIdle` |

`transformFFT` takes the same three passes as a kernel launch: the prefetch sweep
returns, the prepare pass calls `FFT::prepare_2d` (plan creation allocates, which a
capture forbids), and the recording or an eager call runs `FFT::transform_2d` with
`planStream()`. On CUDA that sets the stream on the cached cuFFT plan, so the
transform is a graph node; on Vulkan it appends VkFFT's dispatches to the plan
command buffer behind its own barriers (compute-to-compute, or
compute-to-transfer-to-compute around the out-of-place copy VkFFT needs) and does not
submit.

`reduceErrorNorms` shows the reduction family recorded rather than run eagerly:
it enqueues the norm of every counted component's candidate and the sum of
`rk_error` (one `Reduce::Job` each, built by `DeviceMatrix::reduceJob()`) into the
plan, into a dedicated `error_scratch_` — the shared reduction scratch can be
reallocated by an unrelated reduction while the graph still addresses it — and
`fetchErrorNorms` reads all slices with one `copyOut` and combines them in the
same subgrid-then-component order as the eager verbs.

The reduction family is the clearest illustration of the rule: `Reduce::makePlan`
(`include/backend/reduce_plan.hpp`) derives the block count, both launch shapes,
the partials size and the two `KernelRuntime::Key`s; `Dispatcher::runReducePasses`
launches them; a backend contributes nothing reduction-specific. Every verb takes
`regions` and `region_stride`: a matrix with several subgrids reduces each
interior with its own launch pair into its own scratch slice, reads all slices
back with one `copyOut`, and combines them on the host in subgrid order — the
same arithmetic as one call per subgrid, with one device sync instead of one per
subgrid.

## The step verbs

This is the exact set defined in `include/backend/dispatcher_steps.hpp`.

| Verb | Signature | Launch domain | `Key` fields set |
| --- | --- | --- | --- |
| `calculateK<Index>` | `(Type::real w, BufferRole input_role)` | `subgrid_N_c + 2*ch` × `subgrid_N_r + 2*ch`, `ch = currentHaloFor(halo_size, Index*stencil_radius)` | `family=Physics`, `stage=Index`, `ch`, `w`, `components` |
| `intermediateSumK<Index>` | `(const std::vector<double>& weights)` | `summationLaunchShape(...)` — `kSummationElementsPerThread = 2` elements per thread | `family=SumToInput`, `stage`, `ch`, `weights`, `hook_target`, `complex_dt` |
| `finalSumK<Index>` | `(const std::vector<double>& weights)` | as above | `family=AddToInput`, same fields |
| `errorK` | `(const std::vector<double>& weights)` (not templated) | full halo, `ch = p.halo_size` | `family=Error`, `ch`, `weights`, `reset`, `complex_dt` |
| `launchFusedRK` | `(const StepPlan&)` → `bool` | `blocks_c * blocks_r` blocks over the interior tile | `family=FusedRK`, `fused_plan`, `fused_tile_c/r`, `complex_dt` |
| `synchronizeHalos` | `(StreamHandle, void** subgrids, DSL::VectorType elem)` | one thread per copied element (`halo_map_host.size() / kHaloCopyStride`) | `family=HaloSync`, `elem` |

Two helpers decide the halo the verbs use. `fixedGhostHalos()` returns true for a
single non-periodic subgrid, and the three K verbs then launch on `ch = 0` because
the ghost rings are filled once at plan head and no stage rewrites them;
`staticGhostHalos()` is the stricter case (`zero` on both axes) where even that
fill is skipped. `errorK` always uses the full `p.halo_size`, and
`synchronizeHalos` is not halo-scoped at all — it copies the map's entries.

`bindEnvelopeInputs` binds every `& envelope` matrix, each
temporal slot as `<slot>_amp` / `<slot>_amp_next` sliced by
`Solver::batch_index_`, the `phx_env_origin` pair, and every `regen` slot (null
when inactive). `bindSummationHookInputs` adds every state component as
`in_<name>` for the summation hook. Both are called once per launch and their
results are then cached as an argument list, so there is no per-launch string
lookup on the hot path.

`launchFusedRK` launches the tiled kernel on a read buffer and a write buffer
that must not alias, because neighbouring tiles overlap by the halo. An
un-batched plan first snapshots each component's `current` into its `buffer`
through the `BandwidthProbe` copy kernel and reads `buffer`, writing `current`.
A batched plan (`plan_batch_steps_ > 1`, which only happens with one subgrid and
a halo that is fixed for the whole plan, so both buffers hold the same halo
ring) ping-pongs instead: even steps read `current` and write `buffer`, odd
steps the reverse, with no copy. The ping-pong run has even length so the
newest state ends in `current`; an odd batch takes the snapshot path for its
first step and ping-pongs the rest. A refined level always ping-pongs, its `4^level`
steps per superstep being an even run, and `Dispatcher::newestStateInBuffer()` tells the level
transfers which buffer holds the newest state (see
[refinement zones runtime](refinement-zones-runtime.md#step-buffers-of-the-levels)). It returns false — once, latched in
the level's `FusedLevelState::unavailable` — when the plan is adaptive or no tile fits
`fusedSharedMemoryBudget()`, and the strategy falls back to the sequential path.

The fused path keeps its state per refinement level (`Dispatcher::FusedLevelState`: tile,
tile guards, `unavailable`, no-fit note), indexed by `current_level_`. A run without
refinement only ever uses level 0.

## Plan primitives: graph versus command buffer

| | `DispatcherCUDA` (`source/backend/cuda/dispatcher_cuda.cu`) | `DispatcherVulkan` (`source/backend/vulkan/dispatcher_vulkan.cpp`) |
| --- | --- | --- |
| Plan object | `cudaGraph_t` + `cudaGraphExec_t` | one primary `vk::raii::CommandBuffer` from its own pool (`eResetCommandBuffer`) |
| Record | `cudaStreamBeginCapture(stream, Global)` → submissions → `cudaStreamEndCapture` → `cudaGraphInstantiate` | `command.reset()` → `begin` → dispatches → `end` |
| Replay | `cudaGraphLaunch(instance_, stream_)`, asynchronous | `submitPlan` + `waitForPlan()` — **blocking**, because the single-buffered host-visible parameter buffers are rewritten immediately after |
| Teardown | destroys graph and instance | `waitIdle()`, keeps the buffer for reuse |
| Ordering inside the plan | free: one stream is already a dependency chain | explicit `pipelineBarrier2` compute→compute before *every* dispatch |
| Header cost | includes `cuda_runtime.h` and `solver/solver.hpp` | header is Vulkan-free: `VK::Context`, command buffer and kernel runtime live behind `struct Impl` |

The Vulkan barrier is the semantic bridge between the two: it deliberately
reproduces CUDA's single-stream linearisation, because a Vulkan command buffer
gives no ordering between dispatches and the RK stages would otherwise race.

Per-kernel timestamps are recorded *into* the plan, not around it. CUDA records
`cudaEventRecordWithFlags(..., cudaEventRecordExternal)` on the capture stream so
the event survives instantiation; Vulkan writes `vkCmdWriteTimestamp2` into the
recording buffer and resets the query pool once per re-record. Either way a
replay re-timestamps itself, so the runtime `--benchmark` observer needs no
bypass around the plan; `--benchmark kernels` is the separate mode that times
whole batches instead of plan timestamps. A backend without timestamp support
reports `supportsTimestamps() == false` rather than zeros.

## Buffers

`Buffer` (`include/backend/buffer.hpp`) is one contiguous device region plus an
optional host side, with persistence flags: `PersistentDevice`, `PersistentHost`
or `PersistentBoth`. At least one flag is mandatory, which is how a headless run
avoids host mirrors. `BufferBase` implements the neutral half — host allocation,
`get()`, `set()`, the persistence predicates, `sizeBytes()` — so the contract
exists once; a backend supplies only `devicePtr`, `deviceAddress`,
`copyIn`/`copyOut`, `zeroDevice`, `freeDevice` and `deviceAllocated`.

- `BufferCUDA` owns one `cudaMalloc` region; `deviceAddress()` *is* the device
  pointer. `copyIn` is a blocking `cudaMemcpy` except for repeated copies into a
  buffer of at most 64 KiB (the per-step parameter and envelope-amplitude
  uploads): from the second copy on they go through a ring of four pinned host
  slots with `cudaMemcpyAsync` on the default stream, so the host does not wait
  for the running graph. The plan stream is a blocking stream, which is what
  orders those copies, the eager reductions and `copyOut` against the graph; it
  must not be created non-blocking while any of them uses the default stream.
- `BufferVulkan` owns one VMA allocation. Allocations at or below
  `kMappedThreshold = 64 KiB` request host-visible device-local memory and stay
  permanently mapped, so `copyIn` is a memcpy plus flush; larger ones stage
  through a per-call buffer and a blocking submit. `devicePtr()` always returns
  nullptr — a `VkBuffer` is a handle — and `deviceAddress()` publishes the
  `VK_KHR_buffer_device_address` to `VK::AllocationRegistry`, the only way back
  from an address to a handle.

That registry is what makes the descriptor path possible: kernels bind buffers by
device address, never by pointer. `VK::Context::placeholderBuffer()` supplies a
real buffer for descriptors the kernel declares but never reads, because Vulkan
requires a complete descriptor set and `VK_EXT_robustness2` null descriptors are
not universal.

## Device enumeration and capability negotiation

`include/compute/device.hpp` answers `count`/`info`/`selected`/`select` per
backend name, before any `Dispatcher` exists, because `printCapabilities()` runs
first. `BackendRegistry` (`include/backend/backend.hpp`) is the compile-time
table: name, display name, fp16/fp32/fp64 support, the `rng_engines` list in
preference order, an accent colour, live-instrumentation support, and the
auto-subgrid sizing hints. Its flags describe what the backend can *express*; a
per-device refusal happens where the real answer is known —
`VK::refuseFp64Message()` for a device without `shaderFloat64`,
`VK::selectDevice()` for the `bufferDeviceAddress` requirement the halo kernels
impose (`Ptr<Ptr<T>>` becomes an 8-byte address in a uniform).

Precision is a run-wide ceiling (`--precision`) carried as
`DSL::PrecisionCeiling`; each declaration lists accepted types highest-first and
the emitter picks the highest one the ceiling permits. The same ceiling selects
`CUFFT_Z2Z` vs `CUFFT_C2C`, VkFFT's `doublePrecision`, the reduce accumulator
type and the host unpack width. fp16 exists in the DSL catalog but not for
complex, so an fp16 ceiling still stores single-precision complex.

Two capabilities are negotiated per backend rather than per build:
`supportsFusedStats()` (a backend without the fused stats kernel falls back to
separate reductions) and `fusedSharedMemoryBudget()` — `cudaDevAttrMaxSharedMemoryPerBlock`
on CUDA (the static limit, not the larger opt-in one, since the fused emitter
requests static `groupshared`), `maxComputeSharedMemorySize` on Vulkan, with a
conservative 48 KiB floor when the probe returns 0.

## FFT and RNG

`Compute::Device::FFT` is three methods (`transform_1d`, `transform_2d`, both
directions); the backend owns its plan cache and destroys its own plans.
`transform_2d` takes an optional `StreamHandle` (null: eager and blocking; the plan
stream: enqueue only) and `prepare_2d` builds the plan without transforming.
`FFTCUDA` keys `cufftHandle`s per shape and calls `cufftSetStream` on every
transform, because the plan is shared between the eager path and the captured one;
`FFTVulkan` keys `Plan` objects on
`{rank, n0, n1, double_precision, buffer_bytes, target}` and keeps two alternating buffer
slots, because `VkFFTCheckUpdateBufferSet` compares the launch-parameter
*pointer*, not the handle behind it. `target` is the destination `VkBuffer` for a
recorded transform and null for an eager one: VkFFT rewrites a plan's descriptor
set when the bound buffer changes, which would invalidate every recorded command
that uses it, so a recorded transform owns a plan bound to one buffer for good. Both use the forward convention
`exp(-i…)`, which is why no conjugation is needed to keep them interchangeable.

The interface has no DST or DCT entry. cuFFT has none, and VkFFT's `performDST` /
`performDCT` run on a real buffer with one transform kind on every axis, so they
cannot take the complex field or a grid that is periodic in one axis and walled in the
other. A zero or zero-flux wall is therefore realised **above** the FFT: the SSFM
reflects the field into a periodic box of length `2 (n + 1)` (odd) or `2 n` (even)
with a DSL kernel, runs the ordinary complex `transform_2d` on that shape, and
restricts the result with a second kernel, so CUDA and Vulkan execute the same code
and agree to rounding (see [Walls in SSFM](/architecture/integrators.md#walls-in-ssfm)).
A transform of the extended shape is just another cached plan; on Vulkan the two
spectral buffers each get their own recorded plan.

`Compute::Device::RNG` exists in two flavours. `RngPhilox`
(`include/backend/rng_philox.hpp`) is expressed entirely in DSL kernels and is
available on every backend; a `(seed, step)` pair fully determines the stream, so
a saved project restores the mid-run position exactly (`deviceStep()` /
`setDeviceStep()`). `RngCUDA` subclasses it and adds a cuRAND engine whose device
state cannot be expressed as a DSL kernel; `--noise engine <philox|curand>`
selects it, and `BackendRegistry::rngEnginesFor()` is the list every consumer
reads. Correlated noise is shared code: white fill → horizontal convolve →
vertical convolve → `noise_scale`, with a one-pixel floor on the correlation
length. Noise runs outside the recorded plan and is regenerated once per step.

## Autotuning

`Autotuner` (`include/backend/autotuner.hpp`) is backend-agnostic; a subclass
supplies `maxThreadsPerBlock()` and `backendTag()`. `apply()` sweeps the cross
product of block sizes and subgrid layouts, ranking each candidate by the
per-step proxy `t_halo + subgrids * k_max * (t_physics + t_sum)` measured through
`Dispatcher::timeBatched`. It runs *before* the subgrid geometry is derived, so
the winning layout flows into the real allocation, and only changes launch shape,
so results stay bit-identical. `applyExecutionMode()` then times every fitting
fused tile and decides fused vs sequential in `auto` mode. Results are cached in
the JIT disk cache as text blobs under a key that includes `backendTag()`,
preventing a CUDA block size from being applied to a Vulkan run.

`timeBatched` is the only timing path in PHOENIX: teardown of any live plan,
prepare pass outside the recording, warm-up, one plan holding `batch` copies,
`reps` timed replays with the synchronise inside the measurement, then teardown
again. The median is the summary statistic because one clock-boost outlier would
otherwise flip a ranking.

## Cost accounting

Each compile counts static ops from the IR it produced — `countPtxOps` on CUDA,
`VK::countSpirvOps` on Vulkan — and carries them in `CompileOutcome::cost`. On
the first launch of a compiled variant, `recordLaunchCost` adds compulsory
traffic derived from the argument list that was really bound (not from declared
bindings, so a `#if`-compiled-out matrix is absent by construction), skipping
pointer-array parameters and charging a summation only for the non-zero weights
its body reads. The result goes to `KernelCostStore`, the peer of the timing
sink, which is what turns a per-kernel time into an achieved bandwidth.

## Teardown order

`~DispatcherVulkan` releases everything that allocated from the context —
`teardownPlan()`, `kernels_.reset()`, `params_`, `reduce_scratch_`,
`gather_staging_` — *before* `impl_`, which owns `VK::Context` and the VMA
allocator. The default order would destroy `impl_` first (it is a member of the
derived class) and free pipelines against a dead device. `DispatcherCUDA` has the
CUDA-shaped equivalent: the timestamp event pool outlives individual plans and is
released in the destructor, not in `teardownPlan()`.

# Why

The rule has a mechanical cause: solver-side and host-side translation units are
compiled by the host compiler and link without CUDA or Vulkan, so a single
`#include <cuda_runtime.h>` in the neutral layer would make the host-only build
impossible and the GUI/CLI unable to share the solver. Everything that *must*
differ — the plan object, the allocation model, the FFT library, the native
generator — is therefore behind a virtual or a factory, and everything that does
not need to differ stays neutral so it is written and debugged once.

Recording is coarse-grained for the same reason batching exists: the per-iteration
cost of a plan is one virtual call, while the per-submission cost is tens of
microseconds of driver work. Moving the loop body into a recorded graph or
command buffer is the only way a small grid uses the device at all — and it is
why anything that must happen every step (time upload, envelope re-evaluation,
output) deliberately lives outside the recorded lambda.

# Related

- [Solver](/architecture/solver.md) — owns the dispatcher and drives it.
- [Integrators](/architecture/integrators.md) — the plans the step verbs execute.
- [Kernel DSL](/architecture/dsl.md) — what the verbs actually launch.
- [Benchmarks](/benchmarks/harness.md) — the other consumer of `timeBatched`.
- [Command line](/usage/cli.md) — `--backend`, `--gpu`, `--precision`,
  `--noise`, `--autotune`.
