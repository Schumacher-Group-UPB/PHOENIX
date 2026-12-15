---
type: Architecture
title: Solver
description: The Solver's ownership of device state and halos, its step loop and batching, and the pause handshake with the GUI thread.
resource: include/solver/solver.hpp
tags: [solver, device-state, halo, batching, threading]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

`PHOENIX::Solver` (`include/solver/solver.hpp`) is the host-compiler-safe owner of
a run's device state and the driver of its time stepping. It holds the matrices,
the backend `Dispatcher`, the device FFT and RNG, and it advances the state by
calling the selected iterator's `step()`. It contains no physics: the equations
are the JIT-compiled kernels generated from the system document, and the scheme is
the iterator compiled into `source/solver/iterator/` (see
[integrators](/architecture/integrators.md)).

# How

## Ownership

| Member | Owns |
| --- | --- |
| `Dispatcher dispatcher_` | The backend device itself (VkDevice and allocator on Vulkan), the execution-plan state, the RK step verbs, the JIT `KernelRuntime` |
| `MatrixContainer matrix` | Every compute matrix of the run, keyed by declared name |
| `fft_` / `rng_` | One backend device FFT, one device RNG — both created by the dispatcher |
| `host_rng_` | Host-side Philox for initial-state noise |
| `dev_temporal_amplitudes` | One batch-sliced `TaggedDeviceBuffer` pair per declared temporal envelope slot |
| `env_origin` | Per-subgrid padded-cell origins bound to generated envelope helpers |
| `fixed_plan_`, `adaptive_plan_`, `execution_strategy_` | The generated stage sequences and the strategy that runs them |
| `cache_map_scalar` | The `scalar.txt` column store, one `vector<Type::real>` per column |

`system` and `filehandler` are references, not copies: the solver reads the run's
configuration directly and the `FileHandler` is `system.filehandler`.

The matrix layer is generic over the document. `MatrixContainer::constructAll()`
walks the `MatrixRegistry` and gives each slot exactly one storage family:

- a `state` slot becomes a `StateComponent` with `current`, `buffer`, a `kstage`
  matrix of `k_max_` groups, and a host `initial` vector;
- an `& envelope` slot becomes a grid matrix with the envelope's group count;
- a synthesized `<m>_fft` slot becomes a full-grid `TaggedDeviceBuffer` plus a
  display mirror;
- a mask named by `& fft mask` becomes a tagged buffer, allocated only while its
  envelope is non-empty;
- a `regen` + `init random` slot gets a grid matrix and a full-grid staging matrix;
- a slot feeding a state's `& init envelope` / `& init copy` gets no grid storage
  at all — it is a host initial-condition source.

The adaptive-step error matrix `rk_error` is constructed unconditionally, because
every Runge-Kutta iterator expects it even when the system document does not
declare it.

The hot path reads the precomputed typed handles (`components()`,
`envelopeBindings()`, `regenFields()`), never a name lookup.

## Subgrids, halos and the geometry contract

A `DeviceMatrix<T>` is not one buffer. It is `subgrids_columns × subgrids_rows`
padded subgrids of `(subgrid_N + 2*halo)` cells each, allocated through
`Dispatcher::getBuffer()`, while the host side is the plain `N_c × N_r` grid.
`deriveSubgridGeometry()` (`include/solver/subgrid_geometry.hpp`) fills the derived
dimensions from the grid, the layout and the halo; `buildHaloMap()` describes the
exchange as row spans `{dir, src_off, dst_off, len}` and `buildHaloCopies()`
expands them to one entry per copied element with the target subgrid, which is the
list the `halo_sync` kernel consumes.

`DeviceMatrix<T>` is declared and documented in `include/solver/device_matrix.hpp`;
its out-of-class definitions are grouped by concern in `include/solver/detail/`:
`device_matrix_mirror.inl` (allocation, memory accounting, host/device syncs,
`construct()`), `device_matrix_convert.inl` (host/device element conversion),
`device_matrix_halo.inl` (subgrid/full-grid transfer and pointer tables),
`device_matrix_reduce.inl` (norm, extrema, mean, stats, sum) and
`device_matrix_extract.inl` (region, point and line extraction).

The halo depth is set by the iterator, not by the user:

```
p.halo_size = halo_size_ > 0 ? max( halo_size_, k_max_ * stencil_radius ) : 0
```

so the dispatch of stage `s` uses `halo_size - s * stencil_radius` valid rings
(`currentHaloFor()` is called with `Index * stencil_radius`). `currentHaloFor()` in
`include/backend/dispatcher.hpp` throws when a stage index exceeds the declared
halo, which is the only check that catches an iterator whose `k_max_`/`halo_size_`
do not cover what its plan dispatches. SSFM has `halo_size_ == 0` and no RK
stages.

The ghost values of a non-periodic axis are filled by `halo_sync` (one rule per axis,
`BoundarySpec` in `include/system/boundary.hpp`, baked as `PHOENIX_WALL_{X,Y}` by
`KernelEmitter::bakeBoundary()`); a wall axis is a copy of the neighbouring subgrid
only at interior seams:

| Spelling | Ghost cell at depth `d` (1 = next to the interior) |
| --- | --- |
| `zero` | `0` |
| `absorber c` | `(1 - c) *` the adjacent interior cell, `0 <= c <= 1` (`c = 0` a mirror like `neumann 0`, `c = 1` the `zero` wall) |
| `dirichlet v` | `v` |
| `neumann g` | the interior cell `d - 1` cells inside the wall (its mirror image across the wall face) `+ g * h * (2 d - 1)`, `h` the cell size on that axis |

Every wall ghost is a function of the state it surrounds, so it is rewritten for every
Runge-Kutta stage input, not only at the head of the step. With one subgrid and no periodic
axis the ghost cells are fixed for the step (`fixedGhostHalos()`): the ghost is written at the
head of every step (`staticGhostHalos()` stays false unless both axes are `zero`), and a ghost
that depends on the interior (Neumann, a lossy absorber) is refilled by
`Dispatcher::intermediateSumK()` from every stage input (`stageGhostsFollowInterior()`), which
is what keeps a zero-flux wall conserving the norm (without it RK4 lost 0.17 % over 20 000
steps). A zero ghost is always 0 and a Dirichlet ghost a constant, so those stay as the head
wrote them. A batched plan records the head refill again before each folded step
(`Dispatcher::solverSequence()`), so batching is allowed and bit-identical to `batch nobatch`
whenever the output landing is aligned (the two can otherwise land one step apart).

With a periodic axis or several subgrids the stage launches evolve a ring of ghost cells
redundantly (that is what lets a subgrid run a whole step alone). The ring that lies outside
the domain must not evolve: after every stage sum `intermediateSumK()` runs `halo_sync` with
`PHOENIX_HALO_WALLS_ONLY` (`KernelKey::halo_walls_only`), which rewrites only the ghosts of
physical wall edges and leaves periodic and inter-subgrid ghosts as the redundant stage
launches computed them. A corner next to such a copied edge reads the evolved ghost row (column)
of its own subgrid, so every subgrid stays at its own stage; the full sync at the head of the
step, where all subgrids are at the same time, reads the neighbour's interior row instead.

The absorber is defined like a Neumann wall: the ghost is `(1 - c)` times the adjacent interior cell of
the stage state the stencil reads, in every layout (earlier versions held it at its value from the
start of the step on one subgrid and mixed in a stale step buffer elsewhere). The boundary relation
is thereby the same for every stage, matches the semi-discrete system `d psi / dt = F(psi, ghosts(psi))`
and does not depend on the subgrid count. The coefficient scales the ghost continuously (no threshold, no special case: `c = 0` is a pure mirror, `c = 1` a zero ghost) and
`--boundary` rejects a `c` outside `[0, 1]`. The kept fraction `1 - c` is computed once on the host in double and baked as `PHOENIX_KEEP_{X,Y}`, spelled exactly in
the run's precision (an fp64 literal at the FP64 ceiling, the rounded float otherwise); the fused wall fill spells the same constant, so both paths multiply by the identical value.

The fused kernel applies the same rules to its stage inputs (`wallFill()` in
`source/dsl/fused_emitter.cpp`, after each stage input is formed and before the stencil reads it;
only for its `groupshared`-tiled components, since a point-local component's ghost cells are read by
no other cell and never written back). The fill acts only on the edges of a subgrid that lie on a
physical wall (`fusedWallEdges()`, `KernelKey::fused_wall_edges`, one emitted variant per edge set),
so periodic axes and inner seams keep their evolved values and a run with no wall edge emits no fill.
`zero` writes 0, Dirichlet `v`; Neumann and absorber ghosts are rewritten from the stage interior.
A Dirichlet or Neumann axis next to a periodic or absorber axis, or on several subgrids, makes
`SolverFactory::create()` fall back to sequential. The value applies to every state component, so a
reservoir sees the same `v`. A corner ghost where both axes are walls takes the x rule with the
nearest interior row; a corner next to a copied edge takes the rule of its wall axis applied to the
ghost row or column of that edge. Only 9-point stencils read corners.

Fused and sequential agree bit for bit for every boundary combination, subgrid layout, stencil
and scheme, and both match an independent RK4 with the ghosts applied to every stage
(`PHOENIX_fused_wall_test`).

`subgridLayoutError()` is shared by the CLI and the GUI validator, so an invalid
`--solver subgrid` fails identically in both. Fused and `auto` execution tile
internally and default to `1×1`, with the layout used only to keep the halo map
sense.

## Device/host mirror

`DeviceMatrix` keeps a host mirror only when its persistence flags ask for one
(`PersistentBoth` for the display group while rendering, host-only or device-only
otherwise). Mirrors are generation-cached: `DeviceMatrixBase::state_generation` is
a process-wide counter bumped once per completed `iterate()` batch, and
`HostMirrorSync` (`include/solver/host_mirror_sync.hpp`) records the generation
each mirror last matched. `ensureHostCurrent()` therefore downloads at most once
per generation, no matter how many consumers ask.

`syncDisplayMatrices()` is the display path: it walks active slots, gathers tagged
FFT buffers into their mirrors and calls `syncDisplayAggregate()` for multi-group
matrices, so one panel shows the group sum. Output and history never depend on the
mirrors: `Solver::outputMatrices()` gathers the requested region **on device**
(`DeviceMatrix::extractRegion`) and queues only those elements.

## The step loop

`Solver::iterate(force_fixed_time_step)` does, in order:

1. advance `system.p.dt` through any due `system.dt_schedule` entry (an entry is due within a float tolerance of its trigger, because the session lands a step exactly on it);
2. warn and clear `use_adaptive_timestep` when the scheme is fixed-step;
3. return `false` when `t >= t_max` (this is the run's termination condition);
4. install/clear the benchmark sink for this step and reset its cursors;
5. `regenerateRegenMatrices()` — re-evaluate `& regen` init layers *outside* the
   recorded plan, so the kernels read a freshly regenerated buffer;
6. `computeBatchSteps()`; if the length changed, `setPlanBatchSteps()` and
   `parameters_are_dirty = true` so the plan re-records;
7. `updateKernelTime()` — push `t`, `dt`, `t_max` and the batch-sliced envelope
   amplitudes (`t` and `t+dt` per slice) as runtime parameters, no re-bake. `t` is the
   step-start time: the kernels read it when the plan replays inside `step()`, before
   `t` advances (see [stage time](#stage-time)). The amplitudes of a level are evaluated for
   all its slices on the host and uploaded once per slot and kind (`uploadTemporalSlices()`),
   and an upload equal to what the device holds is skipped;
8. `updateEnvelopeMotion()` (adaptive move-layer caching) and
   `refreshHostEnvelopeChains()`, which re-evaluates on the host only the rare operator
   chain that can neither be factored nor inlined (see
   [operator chains](/usage/cli.md#operator-chains)); every other envelope is uploaded
   once and reaches the kernel through its temporal amplitude or its inline helper;
9. `step(use_adaptive_timestep && !force_fixed_time_step)`;
10. `system.p.t = t_start + step_dt_ * batch_steps_`, where `step_dt_` is the `dt` the
    step ran with (`step()` updates it per adaptive attempt, so a rejected attempt no
    longer leaves `t` advanced by the discarded `dt`);
11. imaginary-time renormalization when `imag_time_amplitude != 0`;
12. `system.iteration += batch_steps_`;
13. the FFT filter cadence (`--fft every <X>` in iterations, ps or walltime), with
    the `once` latch (with refinement zones the filter's change on the base is then added to the refined levels);
14. `benchFlush()`;
15. one `state_generation` increment.

On each `stability` tick the solver thread calls `Solver::checkStability()`: a
finiteness check of the state components and the evaluation of
the system's `stability_omega` (see
[integrators](/architecture/integrators.md#the-nonlinear-frequency)). A non-finite
state ends the run and `SimulationSession` reports it as a divergence. Both run only on the
`stability` processing channel and at the end of the run, never per iteration.

Adaptive retries live inside `step()`: it records the adaptive plan (stages, error
accumulation and the two error reductions), replays it, calls
`adaptTimeStep(power, false)` on the one readback, and repeats until the error
estimate is accepted, copying buffer over current only on acceptance. The error metric, step factor and the
scheme-aware default `dt` / `dt_max` are in
[integrators](/architecture/integrators.md#stability-and-the-default-timestep).

### Stage time

Every kernel's `t` scalar holds the step-start time `t_n`. A Runge-Kutta stage body (the
`-- Kernel --` compute block, sequential or fused) is emitted with
`EmitConfig::stage_time`, which rewrites each read of `t` — the body's own and the
`phx_env_<slot>(..., t)` calls of inline envelopes — to `(t + w * dt)`, with `w` the stage
node `c_i` (baked per stage kernel as an `lf` literal at fp64, a per-stage `var w` in the
fused kernel). Inline moving envelopes, inline temporal chains and custom bodies therefore
sample `t_n + c_i dt` in every stage, which is the time the cached envelopes' temporal
amplitudes are interpolated to (`amp * (1 - w) + w * amp_next`). This holds for every
tableau scheme (fixed and adaptive, where each attempt reads its own `dt`). The kernels
without a stage node read `t_n` itself: the summation kernels and the fused summation hook
(declared with `w = 0`), the SSFM blocks (whose envelope amplitudes are also sampled at the
step start), and the envelope fill kernel.

The recorded sequence is `dispatcher().solverSequence(content)`. While
the plan **records**, `content` runs once per subgrid; afterwards the recorded
graph or command buffer is replayed and `content` is never called. That is the
rule that keeps per-iteration host work cheap — and the reason anything that must
happen every step (regen, time upload, envelope re-evaluation, output) sits
outside the lambda.

## Batching

`--solver batch` folds up to `kMaxBatchSteps = 16` fixed steps into one recorded
plan, so one submission advances the state `k` steps and amortizes the per-submit
driver latency. The default is `batch auto`. `computeBatchSteps()` returns 1 (and warns once if the user asked
for a fixed size) for every case where folding would be wrong: adaptive stepping
actually engaged, a scheme that does not fold (`batchesFixedSteps() == false`; none
of the shipped schemes), a non-positive `dt`, imaginary time, stochastic noise, benchmarking, more than one subgrid (halos are exchanged once per plan), a
periodic boundary on a scheme that carries halo rings (the wrap is realised by the
halo exchange; SSFM has no halos and realises its walls inside the FFT step, so it
batches under any boundary), a kernel body that references `t`,
a time-dependent inline envelope layer (a moving layer, or the layer of a temporal
operator chain), or a host-refreshed operator chain. A separable chain batches like an
additive envelope.

Otherwise it takes the nearest boundary in steps — `t_max`, the next exact event
(an `exactly` output or `at` time, or a dt-schedule change) set by the session via
`setNextBoundaryTime()`, an iteration boundary via `setNextBoundaryIteration()`, the next FFT
boundary, and the next `--timeline` event —
and picks one length per interval, held until the boundary changes. A time
boundary is landed (floor) for exact events and `t_max` and crossed (ceil) for the ps
FFT cadence; an iteration boundary is always landed exactly. The next approximate event
(`setNextApproximateTime()`) is crossed (ceil) like the FFT cadence: the batch ends on the first
step at or past it and no step is shortened. Auto mode picks the
largest divisor of the interval up to the cap when it is at least half the cap, so no tail batch is
needed, and otherwise the cap itself with a shorter tail batch (a poor divisor such as 2 would cost more
submissions than the tail re-record). A dt schedule batches: every change time is an exact boundary that the session
lands on with one shortened step, and the length of each segment is chosen from that
segment's own dt. `dt` is a runtime parameter, so a change of dt re-records nothing; only a
change of the batch length does. `finalize()` logs, at debug level, how many times the batch
length changed (each re-recording the plan) and how many iterations were forced to a single
shortened step.

## Refined levels

A refined level `l > 0` is one dense atlas grid with its own `KernelParameters`
(`Solver::refined_levels_`: `dx_l = dx_0 / 2^l`, `dt_l = dt_0 / 4^l`, one subgrid, `zero`
boundary) and its own `MatrixContainer` (`Solver::refined_matrices_`: state components, stage
buffers, k-stages and `rk_error`, sized to the atlas). `Solver::levelMatrix( level )` returns the
container; level 0 is `Solver::matrix`, unchanged. The step verbs read it through
`Dispatcher::current_level_`.

`Solver::step()` records a *superstep* with `recordSuperstep()`: the next finer level is filled from the current one
(`LevelTransfer::fill()`), the level steps, each finer level `l` runs four times per step of its parent, and the
finer level is restricted back (`LevelTransfer::restrictToParent()`); depth first, `1 + 4 + 16 + 64` level steps up to x8. All
of it, transfers included, goes into the one plan, so the CUDA graph or Vulkan command buffer is replayed once per base step, fused or
sequential. A level-`l` launch uses scalar slot = its substep index (`0 .. 4^l - 1`), so `t = t_0 + s * dt_l` and `dt = dt_l`.
`syncRefinedLevelTimes()` sets the levels' `t` and `dt` from level 0 before each step.

Batching works with refined levels under the same rules and limits as without (`computeBatchSteps()` has no zone-specific refusal): a batch of `K` base steps records
`K` supersteps one after another in the one plan, so one replay advances `K` base steps and every level `K * 4^l` steps. The substeps of a superstep share their
scalar slots across the folded supersteps (only `dt`-level constants are read from them; a kernel that reads `t` or an inline envelope refuses batching anyway).
Temporal amplitudes are sliced for the whole batch: level `l` binds slice `b * 4^l + j` for substep `j` of folded superstep `b`
(`bindEnvelopeInputs()`), the base level slice `b`. The state of every level is back in `current` at the end of each superstep for refined levels (an even run of steps)
and at the end of the batch for the base level (the base ping-pong parity of the batched path), so the display, output and the atlas dump, which run between plans, read `current`.

The levels come from the run's `--zone` list: `Solver::initializeZoneLevels()` builds them from the packed
hierarchy of [refinement zones](/architecture/refinement-zones-runtime.md), uploads the transfer tables, evaluates the
envelopes on every level (cell map `phx_env_cells`, per-substep temporal amplitudes) and initializes the cores from the base state.
A host-refreshed envelope chain, noise, SSFM, adaptive stepping, imaginary time and a multi-subgrid base grid are refused with an error. The FFT mask filter runs on the base composite and `applyFFTFilter()` adds its change to every level ([FFT mask filter](/architecture/refinement-zones-runtime.md#fft-mask-filter)). At `finalize()` the atlases are written as `level<l>_<name>.npy` with
`level<l>_blocks.txt`; every state matrix written in full also gets its zone cores as a `.patches.npz` / `.patches.txt` file ([output](/architecture/refinement-zones-runtime.md#output)). The earlier developer hook `PHOENIX_DEBUG_LEVELS` is gone; a trivial zone replaces it.

`Solver::setZones( list )` changes the zones of a running simulation between plans and keeps the state (see [changing zones during a run](/architecture/refinement-zones-runtime.md#changing-zones-during-a-run)): it validates, rebuilds the levels
(`createZoneLevels()`, shared with the initialization), carries every state component over (`LevelTransfer::carryOver()`), resets the fused-path state of the refined levels and invalidates the plan. Call it on the solver thread between `iterate()` calls or under `ScopedSolverPause`;
a `--timeline` event with the key `--zone` does that during a headless run.

Every system and every fixed-step Runge-Kutta scheme runs on refined levels, in both execution modes; the support matrix and its verification are in [refinement zones runtime](/architecture/refinement-zones-runtime.md#systems-schemes-and-execution-paths).

## The threading contract with the GUI

The solver runs on its own thread (`SimulationSession::solverThreadFunc`). The GUI
may touch solver state **only** inside
`Gui::ScopedSolverPause` (`include/gui/core/solver_control.hpp`), which requests a
pause through `SolverThreadState::paused` and spins until the solver thread parks
and sets `solver_actually_paused`, with a 2000 ms budget. Callers that are about
to mutate device storage must check `ScopedSolverPause::confirmed()` and abort
otherwise.

Three locks and flags carry the rest:

- `display_mutex` guards the host mirrors: the solver holds it across
  `syncDisplayMatrices()`, `cacheValues()`, `cacheMatrices()` and the analysis
  sampling; the GUI holds it while reading a panel or copying a snapshot.
- `parameters_are_dirty` (atomic) makes the next `solverSequence` tear down and
  re-record the plan. It is set on real parameter changes only, never per step.
- `structural_reconcile_requested` is the deferral channel for a guard flip: a
  timeline event can enable a matrix, which reallocates device storage, so when
  rendering the solver thread only raises the flag and the GUI frame loop performs
  `refreshGuardsAndReconcile()` under a pause. Headless runs reconcile inline. The same call allocates the FFT
  spectrum and mask buffers when the FFT is scheduled after start-up (`MatrixContainer::ensureFft()`): their gate
  does not change, so the guard reconcile alone would leave them unallocated and unlisted in the GUI.

The worker also honours a pause request between steps and between output passes,
not just at the top of a pass: a single pass can otherwise run for a whole output
cadence and starve the handshake.

### The device context is per thread, not per process

CUDA's driver API (`cuModuleLoadData`, `cuLaunchKernel`, …) only acts on the
context that is current on the **calling** thread, so a run spans three kinds of
device threads: the solver thread, the JIT compile workers, and the GUI frame loop,
which compiles and launches from
`refreshGuardsAndReconcile()`/`reinitializeEnvelopeMatrices()` when a guard flip,
a snapshot restore or an envelope edit reallocates a matrix. Each one calls
`Compute::Device::bindCurrentThread(backend, device)` before its first device call;
the frame loop calls it once per frame, which is one `cuCtxGetCurrent` when the
thread is already bound.

`backend/cuda/primary_context.hpp` retains that context once per device for the
process lifetime. Neither the runtime API's lazy creation nor its per-thread
current context is enough on its own: a context that only one thread ever
referenced dies when that thread exits, which is why a session built on the GUI's
short-lived launch thread used to leave the frame loop with an
`invalid device context`.

## Destruction order

`dispatcher_` is declared **first** among the device-owning members, so reverse
member destruction destroys it **last**. Everything allocated from it — matrices,
envelope amplitude buffers, the FFT, the RNG — is destroyed before the device and
its allocator go away. Declaring it later frees buffers against a dead allocator.
`solver.hpp` says not to move it, and the member order is the whole enforcement.

`~Solver()` additionally calls `DeviceMatrix<T>::releaseSharedStaging()` for both
element types: the full-grid staging buffers live in a static cache that belongs
to no member and would otherwise be destroyed at program exit, after the
dispatcher has taken the device with it.

Outside the solver, `SimulationSession::stop()` stops the analysis worker and
joins the solver thread **before** `solver_.reset()`, because the worker's handler
dereferences `solver_->cache_map_scalar` and the matrices. The JIT compile workers
need no separate drain: the runtime's destructor joins them, and it is destroyed
with the dispatcher.

## Start-up order

`Solver::initialize()` is load-bearing in its order: temporal amplitudes, the
halo/`k_max_` check, the stencil radius, launch-shape autotuning (which may change
`block_size` and the subgrid layout), `deriveSubgridGeometry()`, envelope origins,
fused-execution tuning (which may resolve `auto` and swap the strategy),
`initializeMatricesFromSystem()`, the initial output dump, and finally
`jit().prewarm()` — last because the geometry it bakes exists only once the
matrices are built.

# Why

The device is authoritative and the host mirror is a cache, because a full
download per output channel per step would dominate a run: the generation counter
makes N consumers of one step share one transfer. Batching exists because a step's
kernels can take microseconds while a submission costs tens, so folding is the
only way a small grid uses the device at all — and every case listed above is a
case where folding would silently change the answer rather than just the timing.

# Examples

```bash
PHOENIX --system gpscalar --solver RK4 fused batch 32 --time 100 --process output final psi
PHOENIX --system gpscalar --solver DP45 adaptive tol 1e-6 --time 20 --process output final psi
```

The next layer down is [integrators](/architecture/integrators.md); the loop that
drives this class and the files it produces is
[sessions and output](/architecture/session-and-output.md).
