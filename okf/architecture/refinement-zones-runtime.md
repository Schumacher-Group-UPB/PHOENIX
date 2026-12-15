---
type: Architecture
title: Refinement zones runtime
description: How the solver runs refinement zones - refined levels, the transfer kernel, the superstep plan, envelopes and temporal amplitudes on levels, and the memory they cost.
resource: source/solver/solver_initialization.cpp
tags: [zones, refinement, solver, envelopes, level-transfer, experimental]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-12-08T00:00:00Z }
---

# What

The solver side of [refinement zones](refinement-zones.md): `Solver::initializeZoneLevels()` builds the refined levels from the validated hierarchy,
`Solver::recordSuperstep()` records the substeps into the one plan, and the envelopes (pump, pulse, potential, any user slot) are evaluated on every level.

# How

## Levels and the superstep

`Solver::initializeZoneLevels()` (called from `initialize()` after the base matrices) turns `SystemParameters::zone_hierarchy` into
levels. It rebuilds the hierarchy with the halos the solver chose (`HierarchyConfig::base_halo`/`atlas_halo` = `system.p.halo_size`),
creates for every level `l >= 1` its `KernelParameters` (`Solver::refined_levels_`: atlas `width x height`, one subgrid, `zero` boundary,
`dx_l`, `dt_l = dt_0 / 4^l`) and its `MatrixContainer` (`refined_matrices_`), and constructs a `LevelTransfer`, which uploads the tables once into
persistent device buffers. The base grid must be one subgrid; with zones the automatic subgrid layout and the autotuner's layout sweep are
fixed to 1x1, an explicit larger layout is an error.

The `level_transfer` kernel (one thread per table entry, `PHOENIX_TRANSFER_MODE` selects the transfer) performs

| Mode | Table | Operation |
| --- | --- | --- |
| fill | `fill`: the zero, interpolate and copy entries of the level joined in this order (their cells are disjoint, a copy reads an owner cell no entry writes) | zero entries: `dst = 0`; interpolate entries: `dst = sum_j src[16 e + j] * w[16 type + j]`; copy entries: `dst = dst[src]` (same atlas) |
| restrict | `restrict_dst/src` | `dst = sum_j src[T i + j] * w[j]` (`T = taps^2`) |
| add, diff | `dst_idx` (one cell index in both matrices) | `dst += src`, `dst = src - dst`: carry an FFT filter's change into the levels ([FFT mask filter](#fft-mask-filter)) |
| copy | `dst_idx`, `src_idx` (one source per entry) | `dst = src[src_idx]` between two atlases of one level: the cells a zone change keeps ([changing zones](#changing-zones-during-a-run)) |

with the weights in the run's real precision. One launch transfers every state component of the level (`LevelTransfer::kMaxTransferComponents` = 4 component
pairs `src<k>` / `dst<k>` per launch; one thread per (entry, component), the component picked by a select on loads and stores, so the arithmetic of each component matches the one-component kernel bit for bit; a fifth component would take a second launch).
An empty table launches nothing. Kernel and tables are specific to a table (the entry counts and the component count are baked), so every level compiles a few small variants.
The core initialization uses the fill kernel with a table of interpolate entries only.

`Solver::recordSuperstep(level, substep)` records, for a level that has a finer one: `fill(level+1)` (zero, interpolate the ring from the parent's
current state, copy overlaps), the step of `level`, four recursive supersteps of `level+1`, `restrictToParent(level+1)` (into every atlas copy of
the covered parent cells). Everything goes through `Dispatcher::launchInPlan()` into the one plan (CUDA graph or Vulkan command buffer), in fused
and sequential mode alike. A superstep of level `l` therefore costs one fill launch and one restriction launch per step of its finer level, not one per
table kind and component. The atlas is a static zero-ghost subgrid, so transfers write interior cells only; the base halo is refreshed by the plan head as
before. This is `Hierarchy.superstep` of the NumPy reference step for step.

Initialization: after the base state exists, a state component whose initial state comes from envelopes (see below) is evaluated on every cell of every level, and every
other component is interpolated: the core cells of level 1, 2, ... from the parent (`LevelTransfer::initializeFromParent()`, `PatchHierarchy::coreInterpolation()`, a table built on demand
because it has an entry per core cell, not built when no component needs it), then every level is filled once. Like `Hierarchy.set_base`, the base is not restricted at start: it keeps the
user's state until the first superstep.

### Initial state

`Solver::initializeZoneLevels()` evaluates the same envelope sums that build the base's initial state (`uploadEnvelopeSlot()`: registry order, the first envelope of a component replaces,
later ones add, no temporal profile) with the level's cell map (`evaluateLevelInitialState()`, the machinery of `fillLevelEnvelopes()`) into the level's initial-condition host vector. Every used
atlas cell, ring included, then holds the analytic value at its own position, an unused cell zero, and the atlas is uploaded like any other initial state. Such a component is excluded from the core
interpolation and the first fill (`initializeFromParent( skip_components )`); the first superstep refills the ring from the parent as always. A component keeps the interpolation of the base
state (cores bicubic, ring and copies by the fill) when
* `--initRandom` is on: the base value is the envelope plus noise that exists on the base grid only, and splitting the two parts is not worth the complexity, so the whole component is interpolated;
* one of its init envelopes has a file-loaded term: a file is known on the base grid only, and the level evaluation would resample it bilinearly, which is worse than the bicubic interpolation;
* no envelope feeds it (the state is zero anyway).

Refused with an error naming the feature: a host-refreshed envelope chain, stochastic noise, adaptive stepping,
imaginary time, SSFM, a multi-subgrid base. At `finalize()` every atlas is dumped as `level<l>_<name>.npy`
(rings included, `[row, column]`) with `level<l>_blocks.txt` listing atlas size, ring and blocks (`zone ox oy w h gx0 gy0`).

### Output

The base output is the composite. Next to every state matrix written in full the solver also writes the zone cores at their own resolution:
`Solver::queueZonePatches()` reads the current state of every refined level (between plans, when every state is back in `current`), cuts the core of every block
out of the atlas (`PatchBlock`: level, zone, base rectangle, level-cell origin, size, spacing, physical origin) and hands the `PatchSet` to `FileHandler::queuePatches()`, the write queue of the matrices;
`FileHandler::outputPatchesToFile()` serialises it with `Output::serializePatchesNpz()` or `serializePatchesText()` (`misc/patch_io.hpp`; an NPZ is a stored ZIP of `.npy` members with a CRC-32) to `<matrix>.patches.npz` or `<matrix>.patches.txt`.
The hook sits in `outputMatrices()` (interval, history, `at`, final, GUI) and `outputInitialMatrices()`, so the output plan's format and precision apply; only whole-grid, stride-1 windows write patches, since a sub-window has no
well-defined zone cores. Layout and units: [output files](/usage/output-files.md#refinement-zone-patch-files); the run manifest lists the files and the zones. A run without zones takes none of these branches.
`dumpLevels()` still writes the whole atlases once at the end (`level<l>_<name>.npy`, `level<l>_blocks.txt`), which the gates compare the patches against. Snapshots and `.phoenix` projects carry the same cores, see [Capturing and restoring the level state](#capturing-and-restoring-the-level-state).

Verified by `tests/zones/` (`gate_a.py`: base composite and every core of nlse2d x2, x2/x4/x8, two overlapping x2 with an x4 across both and a
zone wrapping the periodic edge against the NumPy reference, 8e-15 relative; `gate_b.py`: fused equals sequential bit for bit, CUDA against Vulkan) and by
`PHOENIX_zone_runtime_test` (fixtures from `tests/zones/export_runtime_fixture.py`).

## Step buffers of the levels

A fused step reads and writes distinct buffers. The base level takes a snapshot copy of its state into the step buffer before the step (one step per superstep, so no
ping-pong is possible there; in a batched plan of `K` supersteps the base level ping-pongs across the plan like a run without zones, the transfers following the newest state, and ends the batch in `current`). A refined level does not copy: its `4^l` steps of one superstep are an even run, so `launchFusedRK()` uses the ping-pong of the batched base
path with the step index `current_substep_` (even steps read `current` and write `buffer`, odd steps the reverse) and the newest state is in `current` again at the
end of the superstep. Both buffers of an atlas carry the same static zero ghost ring (`uploadInitialState()`), which the step never writes. The transfers act between the
steps of a level, so they must find the newest state: `launchFusedRK()` records where it wrote in `FusedLevelState::state_in_buffer`
(`Dispatcher::newestStateInBuffer()`), and `LevelTransfer` reads and writes the step buffer of a level exactly when it holds the newest state (the parent's state
before its step in `fill`, after its step in `restrictToParent`). Sequential execution and a level whose fused path is unavailable never set the flag and keep the state in `current`.
The ping-pong changes no operation, only which buffer holds the data, so base and atlases are bit-identical to the snapshot formulation.

## Batching

`batch` (default auto, `batch N`, `nobatch`) acts as without zones, with the same rules and the same `kMaxBatchSteps` cap: `Solver::computeBatchSteps()` returns `K` base steps, and
`Dispatcher::solverSequence()` records the content, here `recordSuperstep()`, `K` times in one plan with `Solver::batch_index_` = 0..K-1. One replay is `K` supersteps
(fill, steps, restrictions for every level), which amortizes the host launch cost over `K` base steps. Everything that ends a batch for a run without zones (output and
timeline times, `t_max`, FFT cadence, dt changes, an explicit `batch` that does not divide the interval, a periodic axis, an inline envelope, ...) ends it here, so the GUI display, the
level display (`Solver::syncLevelDisplay()`) and the output dumps run between plans, when every state is back in `current`. A refined level's `4^l` steps per superstep are an even run, so it
returns to `current` inside the batch as well, and its temporal-amplitude slices of the folded supersteps follow each other (`b 4^l + j`). Batching changes no operation, so base and atlases are
bit-identical to the unbatched run.

A time-dependent inline envelope (a moving term, an operator chain, a `time iexp` pulse evaluated from `t` in the kernel) refuses batching with and without zones, because every folded step would see the batch-start `t`;
a separable temporal profile (`time gauss`, ...) is a temporal amplitude, is sliced per folded step as above, and batches.

Verified by `tests/zones/bitcmp.py` against a build that never batches zones: 33 cases x CUDA/Vulkan x fused/sequential x fp32/fp64 = 264 runs, all base and atlas arrays byte for byte equal. 16 cases must batch
(the run asserts from the debug log that a batch was recorded and no refusal was logged): zones x2/x4/x8 with default, `batch 8`, `batch 3`, `batch 16` ending mid-batch, a time-dependent pump on x2, x4 and x8, NLSE stacks and overlaps,
Neumann and Dirichlet walls, mid-run dumps at 0.13, 0.77 and 1.9 ps; `nobatch` must not batch and two pulse cases (inline `iexp`) must be refused. `PHOENIX_zone_runtime_test` (`testBatching()`) does the same for `nobatch`, `batch 4`, `batch 3` with a time-dependent pump on the x4 level, fused and sequential,
and asserts from the log that the batched runs batched. A batch length that does not land exactly on `t_max` can run one step more than the unbatched run (the batch start time accumulates as `t + K dt`), with and without zones. Timings are in [refinement-zone benchmarks](/benchmarks/refinement-zones.md).

## FFT mask filter

`--fft [every X] [once]` with an `& fft mask` slot (see [solver](solver.md)) works with zones. The FFT only exists for the periodic base grid (the level atlases are local and have no
periodic structure), so `Solver::applyFFTFilter()` filters the base composite exactly as without zones and then carries the change it made into the levels. Per filtered component
(a component with `& fft` but no mask is only transformed for display and changes nothing, so there is nothing to carry) it runs, between plans, when every state is in `current` and the step buffers are free:

1. `LevelTransfer::snapshotBase()` copies the base state into the base step buffer.
2. The unchanged filter (forward FFT, mask kernel, inverse FFT) rewrites the base `current`.
3. `LevelTransfer::propagateBaseChange()`: a `diff` launch turns the base step buffer into `delta_0 = filtered - snapshot` on the base cells the level 1 interpolation reads. Then for every level `l = 1, 2, ...`, coarsest first:
   `delta_l = I(delta_{l-1})` into the step buffer of level `l` (the `fill` mode, interpolating from the step buffer of level `l - 1`, over the core cells and the ring cells), `psi_l += delta_l` (the `add` mode over the same cells), and the
   non-owner copies of core cells (overlapping zones) are refreshed from their owners with the `fill` copy entries.

`I` is the interpolation the fill already uses (bicubic by child parity), so the correction of a level is exactly the interpolation of the change of its parent. Recursing on the correction added to the parent
(not on the parent's filtered state minus a snapshot of it) needs no snapshot of any level: the step buffers of the levels are dead between supersteps and hold the deltas. A ring cell reads only parent core cells (the nesting rule), so `delta_{l-1}`
is only ever read where it was written. The tables are the fill's ring entries joined with the core interpolation entries of the level (`PatchHierarchy::coreInterpolation()`), plus the copy entries, and
are built on the first filter application (they cost about 69 bytes per core cell, the memory of the core interpolation table) and kept; a run without zones or without `--fft` builds nothing and runs nothing new.

The base is left as filtered and is not restricted afterwards. `restrict(I(delta))` equals `delta` only up to the restriction error of the resolved modes, so restricting would perturb the exactly filtered base (the result "as without zones")
by a small amount, while skipping it costs nothing: the next superstep fills the level 1 ring from the filtered base and ends with a restriction that makes base and levels consistent again in the footprints. All steps are the same operations in
fused and sequential mode, so the result is deterministic and fused equals sequential.

Limitation: the filter acts on wavenumbers the base grid carries. Modes above the base Nyquist frequency, which only exist on the finer levels, are not filtered inside the zones (`delta_0` has no such content). A mask that cuts below the base
Nyquist (the usual case: a low pass that removes numerical noise or high-`k` content) is represented fully; a mask whose purpose is to cut the fine content of a zone is not. The mask is a function of the base k-grid
(`x = dx (m + 1/2)` for the mode index `m` in the formula coordinates); a uniform run at the zone resolution reproduces the same cut when its mask is the same function of `m`.

Batching: the cadence ends a batch as without zones, and the filter runs between plans like the output, so batched and unbatched runs filter the same states.

Verified by `tests/zones/gate_fft.py` and `PHOENIX_zone_runtime_test` (`testFft()`): an all-ones mask equals the run without `--fft` to `1.3e-15` (x2) / `3.2e-15` (x2/x4/x8 stack) relative to the largest modulus on both backends, fused and sequential; a narrow Gaussian low pass (`exp(-r^2/100)` of the mode index, once) gives a zoned base composite `0.16` (x2) / `0.18` (x2/x4 stack) times the error of the filtered base grid against the filtered uniform fine run at the same physical cut (`9e-4` against `5.7e-3`; the zoned run without the filter is `0.18` off), the wide mask `0.011` (x2) / `0.12` (stack), and the narrow mask changes the zone core by `21` percent of its maximum, so the filter does act inside the zones; fused equals sequential bit for bit on Vulkan and to `2e-15` on CUDA (gpscalar, as without the filter), CUDA equals Vulkan to `3e-15`; `batch 4`, `batch 3` and the default equal `nobatch` byte for byte with cadences `every 3`, `every 7 once` and `every 4` (36 runs, both backends and execution modes). A ps cadence lands on the step where a float comparison first holds, which can differ between a batched and an unbatched run with and without zones, so batching is asserted with iteration cadences.

## Envelopes on levels

An envelope slot acts on the levels when the compute kernel reads it (`Solver::levelEnvelopeSlot()`: the slot has components and its name is an
identifier of the `-- Kernel --` body). A slot that only supplies a state's `init envelope` / `init copy` and is not read by the kernel stays on the base; a slot used for
both is evaluated on the levels as well. Level `l` cell `g` has its centre at `-L/2 - dx0/2 + (g + 1/2) dx0 / 2^l`, which every evaluator writes as the
fractional base node index `(g + 1/2) / 2^l - 1/2` (`local` terms and `x`, `y` of formulas follow from it). The global cell of every atlas cell
is `LevelAtlas::cell_gx` / `cell_gy` (wrapped on periodic axes, `-1` for an unused cell).

| Path | How it reaches a level |
| --- | --- |
| Cached layers (static analytic terms, formulas, file-loaded terms, forced-cached moving layers) | `Solver::fillLevelEnvelopes()` evaluates every group on the host with `Envelope::calculate()` and a cell map (`Envelope::Dimensions::cell_gx/gy`, `level`, base `grid_N_c/r`) into the level's matrices, at the current time. Analytic terms and formulas are exact at the fine coordinates; a file-loaded matrix is interpolated **bilinearly** from the base matrix (clamped at the edges). Unused atlas cells hold 0. Called once at start and again by `materializeEnvelopeMatrix()` when the adaptive detector caches a layer. |
| Inline layers (moving terms, temporal operator chains, `compute device`) | The emitted helper `phx_env_<slot>` gets `EnvGeometry::level > 0`: it reads the global cell from the `phx_env_cells` binding (`Solver::levelEnvelopeCells()`, two `int32` per padded atlas cell, bound by `bindEnvelopeInputs()`), returns zero for an unused cell and computes the same coordinates as the host. The time is the kernel scalar `t` of the level's slot (`t + substep * dt_l`), so a moving envelope moves with the substeps. |
| Temporal amplitudes (`<slot>_amp`, `<slot>_amp_next`) | `TemporalAmplitude::levels[l]` holds `K 4^l` slices (`K` = batch length, 1 unbatched; allocated for `kMaxBatchSteps`), refilled by `updateKernelTime()`: slice `s` has the amplitudes at `t + s dt_l` and `t + (s+1) dt_l`; `bindEnvelopeInputs()` binds slice `b 4^l + j` for substep `j` of folded superstep `b`. `Solver::uploadTemporalSlices()` evaluates all slices of a level into one host staging array per kind and uploads it once per slot, level and kind (not once per substep); a kind whose values are bit-equal to the ones already on the device (a `time constant` envelope) is not uploaded again. |
| Host-refreshed chains (`Envelope::chainNeedsHost()`) | Refused with an error naming the feature. |

Moving envelopes follow the base's rules, including the adaptive switch to cached reads. The reservoir is an ordinary state component: it is zeroed, interpolated, copied and restricted
with `psi`, so a pump into it works on levels (gate F, test `PHOENIX_zone_runtime_test`).

## Systems, schemes and execution paths

Nothing in the level runtime is specific to a system or a scheme: a level owns the same `MatrixContainer` as the base (state components, stage buffers, `rk_error`),
the transfers act on every `& state` component by name, and the kernel, its stage plan and the stage count come from the scheme spec. The support matrix, all with
zones, deterministic, fixed step:

| | Supported |
| --- | --- |
| Systems | `gpscalar` (`psi`, with the reservoir `n` when pumped), `nlse2d` (`psi`), `gptetm` (`psi_plus`, `psi_minus`, with `n_plus`, `n_minus` when pumped; the TE/TM mixed derivative reads the diagonal neighbours, inside the ring), any `.system` file with any number of state components |
| Schemes | every Runge-Kutta scheme: `RK4`, `RK3`, `SSPRK3`, `Heun2`, `Heun3`, `MP`, `Ralston`, `Ralston3`, `Ralston4`, `Rule38`, `HW`, `Newton`, `Nystroem`, and the embedded pairs `BoSha`, `CashKarp`, `DP45`, `DP85`, `Fehlberg2`, `Fehlberg5`, `NSRK78` run as fixed-step schemes. The stage count sets the ring and the wall / nesting distance (`4 * stages * radius + 2` level cells), so `DP85` needs 27 and `NSRK78` 29 base cells of clearance from a wall |
| Stencils | `hamilton 5cell`, `9cell`, `9cell4th` (the radius enters the ring) |
| Paths | fused and sequential, CUDA and Vulkan, batched and unbatched, fp32 and fp64 |
| Time | a piecewise `--time ... at <T> step <DT>` schedule, moving envelopes (`move linear` ...), `time` profiles |
| FFT filter | `--fft` with an `& fft mask` slot, once or at any cadence ([FFT mask filter](#fft-mask-filter)); modes above the base Nyquist are not filtered inside zones |
| Refused | stochastic noise, adaptive stepping (`adaptive`), imaginary time, a host-refreshed envelope chain, a multi-subgrid base, SSFM (its global FFT step cannot run on an atlas) |

Before this was verified, `gptetm` and non-RK4 schemes were untested, not refused. The level transfer carries four components per launch
(`LevelTransfer::kMaxTransferComponents`); a system with more state components takes `ceil(n / 4)` launches per fill and per restriction, the chunks
being independent per component. No built-in system has more than four components, so the loop is exercised by the test system
`tests/solver/zone_runtime_fixtures/multicomp.system` (three coupled NLSE components and three local reservoirs, six components, two launches per transfer).

Fused and sequential execution give the same bits for `nlse2d` (20 of 20 schemes on both backends) and for most schemes of `multicomp`; `gpscalar` on CUDA (17 of 20 schemes, the potential term)
and `gptetm` on Vulkan (17 of 20) differ in the last bits, exactly as the same runs do without zones (`1e-16` relative to the largest modulus, up to `1e-15` with zones). Over the 92 gate
configurations per backend the largest fused / sequential difference is `3.3e-15` (CUDA) and `4.2e-15` (Vulkan), reached by the 64-substep x8 stacks; the gate fails a pair that is bit-identical
without zones but not with them, or that exceeds `1e-12`. CUDA and Vulkan agree to `4.2e-15`.

Accuracy is measured against a uniform run at the zone resolution (node-aligned: `N f` nodes, `L_f = dx_0 (N f - 1) / f`, `dt / f^2`, restricted to the base with the fourth-order kernel):
the zoned base error is `1e-8` to `1e-3` of the base grid's error at x2 (`nlse2d` about `2e-8`, `gpscalar` `6e-5` to `5e-4`, `gptetm` and the six-component system about `1e-3`; the vortex test state, an
analytic initial state evaluated on every level) and 0.03 to 0.13 for the x2/x4/x8 stack. The residual of the multi-component systems is the pump, potential and pulse terms, which are not smooth on the fine grid like the initial state. With the
fourth-order stencil `9cell4th`, whose base error (`4.3e-4` for `gpscalar`) used to be below the error floor of an interpolated initial state, a zone at x2 now improves every system (`gpscalar`: zoned error `2.0e-7`
against `4.3e-4` without zones), and the gate enforces the stencil cases like all others. A state seeded with `--initRandom` or from a file term is interpolated from the base and keeps the interpolation error of the base state.

Overlapping zones give the same result as the single zone covering their union (errors agree to the printed precision), and two separated zones give a bit-identical base composite
for either list order, i.e. for any position in the atlas.

Verified by `tests/zones/gate_p4.py` (4 systems x 20 schemes x fused/sequential x CUDA/Vulkan, the x2/x4/x8 stack, the stencils, geometry) and `PHOENIX_zone_runtime_test` (`testSystems()`, `testRefusals()`).

## Changing zones during a run

`Solver::setZones( list )` replaces the zone list of a running simulation and keeps its state; `Zones::moveZone()` computes the list of "move zone `i` by `(dx, dy)` base cells with the zones inside it".
Both are host and solver API only; a timeline event with the key `--zone` and the zone lines (the text form of `formatZoneLines()`) as value calls `setZones()` from the session loop, which is
how a headless run (and the tests) change zones at a time. A change that fails is logged as `zone change rejected` and nothing changes.

| Piece | Role |
| --- | --- |
| `Zones::moveZone( zones, i, dx, dy, grid, rules )` | The moved set is zone `i` plus, recursively, every zone of the next finer level that lies completely inside a moved zone (`zoneContains()`, modulo the period on periodic axes). All of them shift by the same whole number of base cells (`snapToBaseCells()` rounds a drag); a periodic range is normalized to start in `[0, N)`. The result is checked with `validateZones()`, so a collision with a wall, a violated nesting distance or a ring that crosses a wall throws a `ZoneError` ("Cannot move zone ..." plus the rule's message, `ZoneError::zone` = offending zone of the moved list). The input is never modified. |
| `Solver::setZones( list )` | Validates (`validateZones()`, then `checkZoneSupport()`), rebuilds the levels, carries the state over, invalidates the plan. A list equal to the current one returns at once (bit-identical continuation). |
| `LevelTransfer::carryOver()` | The state transfer below. |

The GUI calls it through `SetupWindow::commitZones()` ([GUI windows](gui-windows.md#editing-refinement-zones)): a zone dragged or edited in Properties is applied on release or when the edit is committed, `moveZone()` computes the move, the state is kept, the change is recorded as a `--zone` timeline event and a refusal is shown to the user.

Threading: `setZones()` runs between plans only: on the solver thread between two `iterate()` calls, or from another thread while the solver thread is parked by `ScopedSolverPause`. It must not run concurrently with
`iterate()`, the display and output syncs, or readers of `zoneHierarchy()` / `levelDisplayData()`. An exception leaves the simulation untouched (validation happens first; a failure while building or transferring restores the previous levels).

### State transfer

The new levels are built next to the old ones (`createZoneLevels()`, the code the initialization uses: parameters, containers, halo maps, cell maps, temporal-amplitude slots, `fillLevelEnvelopes()` at the current time), then per level, coarsest first
(`PatchHierarchy::coreTransfer()`, tables built and freed one level at a time):

1. an owner core cell whose global cell was an owner core cell of the same level before is copied from the old atlas (`level_transfer` mode `copy`, all state components, reservoirs included);
2. every other owner core cell is interpolated from the new parent level with the bicubic fill interpolation (the parent is already final; level 1 reads the base);
3. then every level is filled once (ring, overlap copies, unused cells) and restricted into its parent, finest first, so the base holds the restriction of the levels in the footprints as after a superstep.

The base keeps its values everywhere else. Ring cells of the old levels are not carried over: they are interpolated from the parent anyway at the first fill of the next superstep. Envelopes are evaluated afresh on the new atlases, temporal amplitudes are
re-uploaded by the next `updateKernelTime()` (levels that survive keep their buffers), the level display copy is dropped, the base display generation is bumped. The old level buffers are freed when the transfer is done (peak memory: old and new levels together, plus the tables of one level).
The fused-path state of the refined levels is reset (`Dispatcher::resetRefinedLevels()`), the plan is invalidated (`Dispatcher::invalidate()`) and the kernel runtime forgets its argument lists (the matrices moved), so the next `iterate()` records a new plan. Batching state,
the FFT correction tables (they live in the replaced `LevelTransfer`) and the FFT cadence need nothing.

Removing every zone frees the levels and returns to the path of a run without zones (`recordSuperstep()` with no finer level); adding zones to a run without them interpolates every level from the base (the envelope-evaluated initial state is for `t = 0` only).
Adding zones needs a single-subgrid base grid and none of the refused features, exactly like a run started with zones, so it is refused (with the message of the initialization) when the autotuner chose several subgrids.

Invariants: unchanged cells keep their bits (copy mode is an exact copy); a translation by `d` base cells interpolates only the strip the zone newly covers; the restriction makes `base == restrict(levels)` in the footprints, which the next superstep keeps;
fused equals sequential and batched equals unbatched with changes, because the transfer is the same sequence of launches in every mode.

Cost: host work is one pass over the core cells of every level (owner lookup per cell, about the cost of the initialization tables), device work one copy and one interpolation launch per level plus a fill and a restriction, then the allocation of the new levels and a plan re-record. The `level_transfer` kernel bakes the
table sizes, so the first change of a new shape compiles a few small variants; a pure translation by the same distance reuses them. Level step kernels are reused when the atlas size is unchanged.

Verified by `PHOENIX_zone_test` (`testMoveZone()`: the move rule, rejections, the kept / new split) and `PHOENIX_zone_runtime_test` (`testZoneChange()`, CUDA and Vulkan, identical to the printed digits; nlse2d, 96 x 96, a travelling wave packet, `--timeline` events with the key `--zone`):

| Case | Result |
| --- | --- |
| Same list mid-run | base and atlas bit-identical to the uninterrupted run, fused and sequential; no rebuild logged |
| Move by (3, -2) after step 40, back after step 41 | base differs from the unmoved run by `3.3e-3` relative L2, while the zone itself changes the base by `1.2e-1`: the state is kept, the error is the interpolation of the strips that were uncovered for one step |
| Parent with its child moved together | `1.0e-2` from the unmoved run; a move that takes the child out of its parent is rejected (`zone change rejected`), the run is bit-identical to one without the event |
| Packet drifting 8.1 x 2.9 cells in 150 steps, 36 x 36 zone moved every 5 steps (29 moves) | base error against the uniform fine run `1.8e-3`, base grid alone `2.1e-1`, a static 44 x 39 zone covering the whole path `5.5e-4` |
| The same zone moved after every step (149 changes) | `1.7e-3` |
| Zones removed after step 40 | final base bit-identical to a zone-free run restarted from the dumped base state (the zone changes the result by `1.0e-1`) |
| Moves at steps 5, 6, 11 with an x2 / x4 stack, zero boundary | fused equals sequential, `nobatch` equals `batch 4` equals the default, base and atlas bit for bit; the batched run batched |

The moved zone loses accuracy against a static one because every uncovered strip is interpolated from the base (bicubic of the base state) instead of carrying the fine solution; the tracking error is a few times the static error, two orders below the base grid's.

## Capturing and restoring the level state

The base holds the restricted composite, so the base alone cannot reproduce a zoned run: the refined levels have to be saved with it. One host-side pair on the solver does it for snapshots, projects and resume.

| Piece | Role |
| --- | --- |
| `Solver::capturePatchSet( name )` | The owner cores of one state component over every level, as a `PatchSet` ([patch files](/usage/output-files.md#refinement-zone-patch-files)); `queueZonePatches()` writes the same set to disk. |
| `Solver::captureLevelCores()` | `capturePatchSet()` of every state component: the level state of the run, by component name. Between plans only. |
| `Solver::applyLevelCores( cores )` | Checks that the blocks (level, zone, base rectangle, level-cell origin, size) are those of the run's hierarchy and throws `std::runtime_error` otherwise, changing nothing. Then it places the cores into zeroed atlases, uploads them to `current` and the step buffer of every level and runs `LevelTransfer::fillLevels()` (zero unused cells, interpolate rings from the parent, copy the non-owner overlap cells from the owners), the cells a superstep refills before it reads them. The base is not read as a source of the cores and not changed, but the level 1 ring is interpolated from it, so the base is restored first. No restriction runs, so a base that is not the restriction of the levels (after an FFT filter, before the next superstep) is kept as it is. |
| `Solver::reinterpolateLevels()` | The fallback without cores: `LevelTransfer::initializeFromParent()` from the current base. |
| `Solver::initialZones()`, `Solver::restoreInitialLevels()` | The zone list and level cores captured after the initialization, for the reset to the initial state. |

Applying what was captured on the same zones continues bit for bit: the cores are exact fp64 host copies of the device values (converted back at the upload), and rings, overlap copies and unused cells are refilled from them as the next superstep would.

* **Snapshots** (`SnapshotManager`): a snapshot stores `zones` and `levels` (`captureLevelCores()`) next to the base vectors, in RAM; a `Disk` or `Both` snapshot also writes `snap_<label>_<component>.patches.npz` and reads it back in `loadToRam()`. A restore first sets the snapshot's zone list (`Solver::setZones()`, a no-op when it equals the run's, otherwise a rebuild while the base still holds the state the old levels belong to), then restores the base as before, then `applyLevelCores()`. A snapshot without cores falls back to `reinterpolateLevels()` with an info line. Reset to initial returns to `initialZones()` first, resets the base, then `restoreInitialLevels()`: the levels are what the initialization produced, evaluated on their own cells, not interpolated from the initial base.
* **Projects** (`.phoenix`): `PhoenixSaveData::patches` / `PhoenixLoadData::patches` hold one `PhoenixPatches` per state component, stored as `patches/<name>.patches.npz` (the patch NPZ, whatever the project's matrix format) and listed in the manifest member `patches`; a project snapshot stores its zones as `zones` (zone lines) in `snapshots/<id>.json` and its cores as `snapshots/<id>_<name>.patches.npz`. The zone list of the project itself is the `--zone` clause of its `config.runstring`. `buildProjectSaveData()` captures the cores of every state component (config-only saves none).
* **Resume** (`--project import <file> resume`): after the base matrices are restored, the cores are applied to the run's hierarchy (`restoreLevelCores()` in `phoenix_resume.cpp`). The zone list comes from the project's runstring, with the command line appended, so an extra `--zone` makes the lists differ; cores that do not match the run's zones are refused before the run starts (`--project import failed: ... were written for other refinement zones than the run's`), as are cores for a run without zones; `exclude matrices` resumes without them. A project without cores (written without zones or by an older build) resumed into a zoned run warns `holds no refinement-zone level cores; the levels are interpolated from the restored base` and uses `reinterpolateLevels()`; a project resumed onto another grid drops its cores the same way (the cores belong to the saved grid). An initial state loaded with an `initial_state load <file>` term is not a resume: its levels are interpolated from the base, and the `<field>.patches.npz` next to the file is not read.

Verified by `PHOENIX_phoenix_project_test` (`testPatches()`: NPZ reader against the writer, project and snapshot cores and zones through save and load, config-only without cores) and `PHOENIX_zone_runtime_test` (`testResume()`, CUDA and Vulkan: 40 steps against 20 steps, export, 20 resumed steps, base, level atlas with rings and patch file byte-identical; other zones refused, no-core fallback).
The snapshot paths (`capture()`, `restoreSelected()`, `restoreInitial()`) need a GUI session and have no automated test; they use the functions above.

## Display in the GUI

The 2D matrix view shows the zones (see [GUI windows](gui-windows.md#refinement-zones-in-the-matrix-view)). The solver side is `Solver::syncLevelDisplay()`: right after
`syncDisplayMatrices()`, under the same display lock and at the same GUI cadence, it copies every state component's atlas of every level device -> host
(`Solver::levelDisplayData( level, name )`, whole atlas, rings included) into `level_display_`. It runs only while `SolverThreadState::level_display_wanted` is true,
which the GUI sets each frame from `PanelManager::wantsLevelData()` (a visible, unfrozen 2D panel with Fine levels on), and never without zones. The block layout is
read from `Solver::zoneHierarchy()` (immutable while the run lives). Only state components have level data; envelope matrices (pump, potential) show the base only.
Each copy carries the display mirror serial of its refresh and `levelDisplayData()` hands it out only for that serial, so levels older than the base mirror (Fine levels was off for some refreshes) are never shown or sampled; switching Fine levels on at a standstill shows the levels from the next refresh on.

Everything else reads the base grid, which holds the composite: point, cut and topology trackers, kymographs, matrix statistics, spectra and the 3D view. A cut or a kymograph therefore keeps one uniform spacing, so its FFT and window options work as without zones; the fine data is available through the 2D view and the patch files.

## `--zone auto` options

`auto x<2^l>` takes `core <f>`, `margin <cells>`, `min <cells>` and `max <cells>` (see [refinement zones](refinement-zones.md#auto-stacks)). They only change the
resolved `cells`; the run is reproduced from the written-back zones.

# Why

Level kernels reuse the base's kernels, so the only thing that has to change per level is where a cell is. Putting the cell map in one buffer
(`phx_env_cells`) keeps one generated helper per level shape and lets the same coordinates serve the host evaluation, so cached and inline layers cannot disagree.
Host evaluation of the cached layers is the simplest way to cover formulas and files without a second device implementation; moving layers stay inline because they
change every substep. Temporal amplitudes are sliced per substep (not interpolated from the base) because a level step samples the temporal profile at its own times.
The initial state is evaluated per level, not interpolated, because interpolating the base state carries the base's interpolation error (about `1e-3` for the vortex test state) into the levels from step 0, a floor the finer
steps cannot remove and which made a zone worse than none for the fourth-order stencil. The same envelope code as the base gives a level cell the value the base would have at that position, so the zoned run starts from the state of the uniform fine run
(up to restriction). Random and file-loaded parts stay interpolated because they have no analytic form on a fine grid.
Tables and cell maps are uploaded once per zone set; changing zones builds a new set and re-records the plan.
The amplitudes are uploaded in bulk because on CUDA every host-to-device copy is stream-ordered behind the previous plan replay: 42 small copies per superstep left the GPU idle for
most of the wall time (measurements in [refinement-zone benchmarks](/benchmarks/refinement-zones.md)). Refined levels ping-pong and fuse their transfers because every launch of these tiny
kernels costs about a microsecond of GPU time regardless of its work.
