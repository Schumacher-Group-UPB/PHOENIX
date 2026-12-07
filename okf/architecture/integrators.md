---
type: Architecture
title: Integrators
description: The data-driven Runge-Kutta scheme set, its tableau and step plans, the SSFM exception, and how --solver selects one.
resource: include/solver/iterator/step_plan.hpp
tags: [integrators, runge-kutta, tableau, ssfm, solver-selection]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

An *iterator* is a concrete `Solver` subclass that replaces the body of
`step(bool variable_time_step)`. All but one are Runge-Kutta schemes described by
data rather than hand-written stage sequences: a `ButcherTableau`
(`include/solver/iterator/butcher_tableau.hpp`), a small `SchemeSpec`
(`step_plan.hpp`), and a generated `StepPlan` that an `ExecutionStrategy` runs.
`SSFM` (Split-Step Fourier) has no tableau and overrides `step()` outright.

The schemes themselves drive the backend; how their launches are recorded and
destroyed is [the solver](/architecture/solver.md), and the CLI clause that picks
one is [the command line](/usage/cli.md).

# How

## The data model

`RKTableau` holds `order`, `embedded_order`, the node times `c`, the stage rows
`a` (with `a[stage]` the row of `stage - 1` entries that builds the input of
stage `stage`, 1-based; `a[0]` and `a[1]` are empty), the solution weights `b` and
the optional embedded weights `b_hat`. `errorRow()` returns `b - b_hat`, which is
the adaptive error estimate; `format()` renders the aligned tableau printed in the
start-up banner, so the displayed coefficients are the ones that run.

Two checks live on the tableau itself. `validate(scheme)` throws a
`std::runtime_error` naming the scheme when the row lengths disagree, `c[0] != 0`,
a row sum of `a` differs from its `c`, `b` or `b_hat` does not sum to 1, or
`b_hat` is present without `embedded_order > 0` (or vice versa); the tolerance is
`1e-9`, which the 11-digit DP85 and NSRK78 coefficients need.
`imaginaryStabilityLimit()` evaluates the stability polynomial
`R(z) = 1 + z bT (I - zA)^-1 1` of the propagated weights `b` along `z = iy` and
returns the first `y` (scan step `1e-3`, up to 12) with `|R(iy)| > 1 + 5e-4`,
cached on first use. The `5e-4` allowance matters because the embedded pairs have
`|R(iy)|` just above 1 from the origin on; it then reports where the growth
becomes material (a per-step growth of 5e-4 compounds to a divergence over a few
ten thousand steps, which a looser allowance let `Fehlberg2` reach).

| Scheme | `y_lim` |
| --- | --- |
| `RK4` | 2.83 |
| `DP45` / `CashKarp` / `Fehlberg5` | 1.25 / 1.13 / 0.95 |
| `BoSha` | 1.73 |
| `Fehlberg2` | 0.25 |
| `NSRK78` | 2.85 |
| `DP85` | 5.96 |

`SchemeSpec` adds the policy the tableau cannot express:

| Field | Meaning |
| --- | --- |
| `tableau` | The coefficients |
| `shape` | `None`, `ExtraStage`, `NoExtraStage` — how an embedded pair places its error stage |
| `adaptive` | True for an embedded pair |
| `adaptive_power` | The exponent `adaptTimeStep` scales by; `0` (the default every scheme uses) derives `1/(embedded_order + 1)` |
| `fixed_stages`, `fixed_weights` | Optional override of the fixed-step solution row |

`solutionStages()` returns the row length (`stages - 1` for `ExtraStage`),
`maxStage()` returns the highest K index the scheme dispatches, and
`solutionWeights()` falls back to `RKTableau::firstN(b, solutionStages())`.

## Generating a plan

`buildPlan(spec, adaptive)` produces a `StepPlan`: a `vector<StageAction>` over
four verbs.

| Verb | Effect |
| --- | --- |
| `CalculateK` | Evaluate the RHS into k-stage `index` at abscissa `w`, reading `Current` for stage 1 and `Buffer` otherwise; the body's `t` is the stage time `t + w * dt` ([stage time](/architecture/solver.md#stage-time)) |
| `IntermediateSum` | `buffer = current + dt * Σ weights·k` for the next stage |
| `FinalSum` | `current += dt * Σ weights·k`, completing the step |
| `Error` | Accumulate the embedded error estimate |

The fixed sequence is: for `i` in `1..S-1`, `CalculateK{i}` then
`IntermediateSum{i}`; then `CalculateK{S}`; then `FinalSum{S}` with the solution
weights. The adaptive sequences extend that prefix:

- `NoExtraStage` (Cash-Karp, Fehlberg, NSRK78): the fixed prefix, then
  `IntermediateSum{S}`, then `Error{errorRow()}`.
- `ExtraStage` (Dormand-Prince, Bogacki-Shampine): the fixed prefix, then
  `IntermediateSum{S}` with the solution weights, `CalculateK{maxStage}`,
  `Error{errorRow()}`, and the same `IntermediateSum{S}` again.

`buildPlan` throws `std::invalid_argument` for a malformed tableau or a scheme
needing more than `kMaxStagesSupported = 16` stages, so an unsupported scheme
fails at construction instead of mis-launching.

`configureScheme()` (in `source/solver/iterator/integrator.cpp`) is the single
consumer: it validates the tableau, stores it, records `is_adaptive_` and
`adaptive_power_`, builds both plans and pre-renders the banner. The plans are
built once in the constructor and never touched again, so replaying a step costs
nothing. The coefficient data itself lives in the host-only catalog
`source/solver/iterator/scheme_specs.cpp` (`schemeSpec( "RK4" )`,
`schemeKeys()`), which the constructors read and `PHOENIX_tableau_test` walks
without a device.

## Stability and the default timestep

The kinetic term of the GP equation has purely imaginary eigenvalues up to
`omega_max = |m_eff_scaled| * one_over_h_bar_s * 4 (1/dx^2 + 1/dy^2)`
(`SystemParameters::kineticOmegaMax()`, times 4/3 for the `9cell4th` stencil). The
nonlinear phase rotation `g |psi|^2 / hbar` adds to it where the field is strong; a
system declares that term as `stability_omega` (see below). A step is stable for
`dt * omega_max` below the scheme's `y_lim`. The magic step `0.5 dx dy` gives
`dt * omega_max` of about 2.3 for the built-in systems, below RK4's 2.83 but above
every embedded 5(4) pair, which therefore diverged to NaN at the default.

`Solver::resolveSchemeTimestep()` (first thing in `Solver::initialize()`) applies
`dt = min(magic, 0.85 y_lim / omega_max)` when no `--time ... step` was given, so
RK4 and SSFM keep the magic step bit for bit; the lowered value is logged at info
level, and `base_dt` and any dt-schedule entry equal to the old `base_dt` follow. An
explicit `step` is honoured and only draws a warning when `dt * omega_max` exceeds
`y_lim`. Unless `--solver ... max` was given, `dt_max` becomes the smaller of its
default and `0.85 y_lim / omega_max`. A system that declares no `m_eff_scaled` /
`one_over_h_bar_s` (`nlse2d`) uses the nonlinear frequency alone when it declares
`stability_omega`, and keeps the magic step otherwise (a debug line says so). SSFM has
no tableau and is skipped.

### The nonlinear frequency

The kinetic bound alone leaves about 15 % margin and ignores `g |psi|^2 / hbar`
(about 2.6 / ps at `|psi|` = 24 for `gpscalar`), a term that does not shrink with the
grid. Because `dt` scales as `dx^2`, the product `dt * omega_nl` is negligible on
fine grids and fatal on coarse ones: `gpscalar` pulse at N=128 and `gptetm` at N=256
diverged at the default step. A system therefore declares the term as a key of its `-- System --` header section, in the
same `key : value` form as `name` and `title`:

```
stability_omega : (g_c * abs2(in(psi)) + g_r * abs(in(n))) * one_over_h_bar_s
```

It is a pointwise expression in the observable grammar
([custom kernel](/usage/custom-kernel.md#observables)) giving the local nonlinear
angular frequency in 1/ps; the solver takes its largest magnitude over the grid and
uses `omega = omega_kin + omega_nl` in `Solver::limitTimestep()`, which applies
`dt_stable = RKTableau::stableTimestep( omega, 0.85 )` exactly as above. A matrix the
expression names that is inactive (`n` without a reservoir) reads as zero; a system
without the line behaves as before. The expression is evaluated on the host over the
current state by `Analysis::reduceExpression()` (the evaluator behind
`-- Observables --`). A grid above 32 x 32 cells is first reduced to the block
maximum of each matrix's magnitude, so a narrow peak still counts; write the
expression so that it grows with those magnitudes. An expression that names no
matrix is constant and is applied once.

`Solver::checkStability()` re-evaluates it during the run, but only on the `stability`
processing channel (default `--process stability at 5% 10% 50% 100%`, approximate, independent
of the global cadence; `every <X>` or another `at` list changes it) and once at
the end of the run; the 100% tick is the end-of-run call. `initialize()` evaluates the host initial
conditions once, without touching the device, so the default dt is capped before the
first step. There is no per-iteration check and no extra batching boundary; with
`--process stability never` a run has only the initial evaluation and the final check.
The finiteness test of a tick is a device reduction (`DeviceMatrix::norm()` per state
component: a few launches and one small readback, no download of the state). The expression
needs host mirrors, one download of each named matrix plus one pass over a reduced grid, so
it runs on a tick only while the default dt may still be tightened (`do_overwrite_dt`); with an explicit
`step` it runs once, in the end-of-run call, where it only warns. Only increases of `omega_nl` act, so the bound tightens
monotonically. A default dt (`do_overwrite_dt`) is lowered silently while the run
develops and `finalize()` logs the net change once (`Default dt lowered from ... to ...`);
an adaptive run also clamps `dt_max`; an explicit `--time ... step` is never changed and
draws a warning that names the stable step.

The field a pump or pulse has not yet built up is invisible to the start-time
evaluation, and a blow-up that takes a handful of steps can pass between two ticks, so
the default step is a bound, not a guarantee.

### Non-finite guard

On each `stability` tick, and once more when the run reaches `t_max`, `checkStability()`
sums the squared magnitudes of each state component's host mirror (the download another
channel already made in the same state generation is reused). A non-finite result stops the run: `Solver::divergence()` records the time of
the failing check, the last passing check and the iteration, and the session reports
`state became non-finite at t = ... ps (iteration ..., last finite check at t = ...
ps); the step dt = ... is too large for this run. Reduce it with --time <END> step
<DT>`, where `<DT>` is the smaller of half the current dt and the stable step for the
largest frequency seen (`Solver::suggestedTimestep()`). The headless run exits with status 3; see [the CLI](/usage/cli.md#exit-status)
and [the GUI](/architecture/gui.md#launch-and-stop).

## Executing a plan

`Solver::step()` (`source/solver/iterator/integrator.cpp`) is shared by every
tableau scheme:

```cpp
if ( !adaptive ) {
    dispatcher().solverSequence( [this] {
        execution_strategy_->executeStep( fixed_plan_, false );
    } );
    return;
}
bool accept = false;
do {
    dispatcher().solverSequence( [this] {
        execution_strategy_->executeStep( adaptive_plan_, true );
        dispatcher().reduceErrorNorms();
    } );
    accept = !variable_time_step || adaptTimeStep( adaptive_power_, false );
    if ( accept ) dispatcher().commitCandidate();
} while ( !accept );
```

`adaptive` is `use_adaptive_timestep && is_adaptive_`, so a fixed-step run of an
embedded pair still takes the plain branch. When adaptive stepping is on but the
caller forces a fixed step (an exact output boundary, `variable_time_step == false`),
the adaptive plan is replayed once at the current `dt` and committed without the
accept test, so no re-record happens at a boundary. The two branches share the one
recorded plan, so `step()` raises `parameters_are_dirty` when the run switches
between them (`recorded_adaptive_`) and the next `solverSequence` re-records. One adaptive attempt is therefore one replay: the stage kernels
(sequential, never fused), the embedded error accumulation into `rk_error`, and two
reductions recorded by `Dispatcher::reduceErrorNorms()` — `sum |candidate|^2` per
counted component and `sum rk_error` — followed by one readback
(`fetchErrorNorms()`). The accept/reject decision and the new `dt` stay on the host;
`dt` reaches the device through the per-step parameter upload, which is why a retry
needs no re-record. A rejected attempt leaves `current` untouched because the plan
writes only the step `buffer`, so the retry starts from the pre-step state. An
accepted one is committed by `commitCandidate()`, which copies `buffer` over
`current` in eager launches after the replay; the recorded plan addresses its
buffers by device address, so the old pointer swap is gone. For one subgrid with an
absorbing boundary, whose ghost ring is rebuilt from the interior at the head of
every attempt, the commit exchanges the two states through the K-stage storage so
the step buffer keeps the previous state exactly as the swap did. Reduction order
and kernels are those of `DeviceMatrix::norm()` / `sum()`, so results are bit-identical
to the eager implementation.
`adaptTimeStep()` forms the relative
RMS error `err = sqrt(sum |e|^2 / sum |psi|^2)` from `rk_error` and the state norm,
accepts the step when `err <= tol`, rescales `dt` by `0.9 (tol/err)^power` with
the factor clamped to `[0.2, 5]` and `dt` to `[dt_min, dt_max]`, and pushes the new
`dt` to the device. `power` is `1/(q+1)` with `q` the embedded (lower) order. A
non-finite error is a divergence: it takes the minimum factor, is rejected and
warns once; a step at the `dt_min` floor is always accepted, with one warning. `Solver::finalize()` logs the number of rejected steps of an adaptive run.

`ExecutionStrategy` (`include/solver/execution_strategy.hpp`) is the seam between
the plan and the backend. `GlobalIntermediateStrategy` calls
`dispatchPlan(dispatcher, plan)` (`include/backend/step_dispatch.hpp`), the
runtime-index bridge that turns each `StageAction` into a call to the dispatcher's
`calculateK<Index>`, `intermediateSumK<Index>` or `finalSumK<Index>` verb, which
read and write the global-memory K-stage matrices.
`FusedTiledStrategy` runs a whole fixed-step plan as one tiled kernel per subgrid
and falls back to the sequential path for an adaptive plan, or when no tile fits
the backend's `fusedSharedMemoryBudget()`. Both cases print a one-time warning;
the no-fit verdict is cached on the dispatcher and the adaptive check is
process-global, so neither repeats per step. The tile is chosen once
(`KernelRuntime::chooseFusedTile()`: the largest candidate that fits and still
yields at least one block per SM), unless the autotuner or `--solver ... tile`
preset it. Guards decide which state components the fused kernel holds in
`groupshared` tiles, so when the guard state differs from the one the tile was
chosen or last checked under (an envelope switched on in the GUI or by a
`--timeline` event), `Dispatcher::launchFusedRK()` re-checks the tile with
`fusedTileFits()`. A tile that no longer fits is re-chosen with a warning naming the
old and new tile (and saying so when it was the pinned `--solver` tile); with no
fitting tile the run falls back to the sequential path like the initial no-fit
case. The tile is never grown back when components deactivate. The re-emitted
kernel cannot be confused with the old one: the emit memo is validated against a
context fingerprint that includes the guard map, and the compiled-kernel key
hashes the emitted source.
`makeExecutionStrategy(mode, dispatcher)` maps `sequential`/`fused` (and `auto`,
already resolved by then) to one of them.

Because the strategy is called only while the plan **records** — once per subgrid
— the virtual dispatch costs nothing per iteration.

## What an iterator must declare

A concrete iterator's constructor sets exactly these before calling
`configureScheme()`:

- `name_` and `description_` — the `--solver` key's human form and the banner
  text;
- `k_max_` — the highest K stage the scheme uses. It sizes the K-stage matrix
  groups, so it must cover `SchemeSpec::maxStage()`;
- `halo_size_` — the halo rings the subgrids carry. Each dispatched stage index
  consumes one ring, so it must be at least that same highest stage;
  `Solver::initialize()` rejects `halo_size_ < k_max_`, and
  `currentHaloFor()` throws at dispatch time when a stage exceeds it;
- the `SchemeSpec` (tableau + shape + adaptivity).

The solver then derives the real device halo as
`max(halo_size_, k_max_ * stencil_radius)` from the system's built-in stencil
calls, so a radius-2 `9cell4th` Laplacian doubles the rings without the iterator
knowing.

## The scheme set

| `--solver` key | Class | Stages (`k_max_`) | Order | Kind |
| --- | --- | --- | --- | --- |
| `RK4` | `RungeKutta4` | 4 | 4 | fixed |
| `RK3` | `RungeKutta3` | 3 | 3 | fixed |
| `Heun2` / `Heun3` | `Heun2`, `Heun3` | 2 / 3 | 2 / 3 | fixed |
| `MP` | `MidPoint` | 3 | 2 | fixed |
| `Ralston` / `Ralston3` / `Ralston4` | `Ralston`, `Ralston3`, `Ralston4` | 2 / 3 / 4 | 2 / 3 / 4 | fixed |
| `Rule38` | `Rule38` | 4 | 3 | fixed |
| `SSPRK3` | `SSPRK3` | 3 | 3 | fixed |
| `HW` | `HouwenWray` | 3 | 3 | fixed |
| `Nystroem` | `Nystroem` | 6 | 5 | fixed |
| `Newton` | `Newton` | 1 | 1 | fixed, single stage |
| `DP45` | `DormandPrince45` | 7 | 5(4) | embedded, extra stage |
| `DP85` | `DormandPrince85` | 12 | 8(5) | embedded |
| `BoSha` | `BogackiShampine` | 4 | 3(2) | embedded, extra stage |
| `CashKarp` | `CashKarp` | 6 | 5(4) | embedded |
| `Fehlberg2` / `Fehlberg5` | `Fehlberg2`, `Fehlberg5` | 3 / 6 | 2(1) / 5(4) | embedded |
| `NSRK78` | `NSRK78` | 13 | 8(7) | embedded |
| `SSFM` | `SSFM` | 0 | — | operator splitting |

## SSFM

`SSFM::step()` (`source/solver/iterator/split_step_fourier_method.cpp`) has no
`StepPlan`, but it records its own sequence through the same
`solverSequence( content )` as the tableau schemes, so the step is a replayed
graph or command buffer rather than a sequence of eager launches. `recordStep()`
runs once per recording pass (it builds the kernel keys and bindings there and
nowhere else) and, per step:

1. forward-FFT every declared state component that has an FFT scratch buffer (a wall
   axis first reflects it into the extended grid, see [Walls in SSFM](#walls-in-ssfm));
2. launch the `LinearFourier` kernel (the exact half step in k space);
3. inverse-FFT;
4. launch the `Nonlinear` kernel (full step, current → buffer);
5. forward-FFT, launch `LinearFourier` again, inverse-FFT;
6. launch the `Independent` kernel (pulses, stochastic term, reservoir swap,
   buffer → current).

The three bodies come from the system document's `-- Kernel SSFM * --` blocks and
are bound per component as `in_<name>` / `out_<name>`. The kernels launch through
`Dispatcher::launchInPlan()` and the FFTs through `Dispatcher::transformFFT()`, which
the prefetch sweep skips, the prepare pass turns into plan creation
(`FFT::prepare_2d`, since cuFFT and VkFFT allocate) and the recording enqueues into
the plan stream: a cuFFT call captured into the CUDA graph, VkFFT commands appended
to the plan command buffer. `k_max_` and `halo_size_` are 0, `batchesFixedSteps()` is
the default `true`, so a batch of fixed steps folds into one replay under the same
rules as the tableau schemes, and the banner reads "Not a Runge-Kutta method". Each
`recordStep()` pass re-reads `batch_index_`, so folded steps bind their own envelope
amplitudes. Batching does not depend on the boundary: no halo is exchanged, and the
refusal for periodic boundaries applies to schemes with `halo_size_ > 0` (see [the solver](/architecture/solver.md#batching)).

### Walls in SSFM

A periodic axis is transformed as it is. A `zero` (Dirichlet) or `neumann 0` axis is
realised by transforming a **reflected copy** of the grid, which keeps the whole
transform inside the existing `FFT::transform_2d`, so CUDA and Vulkan share one path
that records into the plan like the periodic one:

| Axis | Extension of `n` cells | Length | The FFT of the extension is | Wave numbers |
| --- | --- | --- | --- | --- |
| periodic | none | `n` | the DFT | `2 pi m / (n dx)` |
| `zero` | odd about the wall nodes: `ext[0] = ext[n+1] = 0`, `ext[e] = f[e-1]`, `ext[e] = -f[2n+1-e]` beyond | `2 (n + 1)` | the DST-I of `f` | `pi m / ((n + 1) dx)` |
| `neumann 0` | even about the wall faces: `ext[e] = f[2n-1-e]` beyond `n` | `2 n` | the half-sample DCT of `f` | `pi m / (n dx)` |

The geometry follows the RK halo fill. The zero wall of the RK schemes is a ghost
cell held at 0, so the wall node sits one cell outside the interior, `n + 1` cells
between nodes, exactly the odd extension; the zero-flux ghost is the mirror image of
the interior cell across the wall face (`ghost[-d] = f[d-1]`), exactly the even
extension. Both are periodic boxes of the extended length, so the existing
`ssfm_kx` / `ssfm_ky` (`2 pi n / (N dx)` of the *extended* length `N`) and the
`/ stage_stride` normalisation of the linear block give the right DST/DCT symbol with
no change to a system file. The two axes are independent, so `--boundary zero
periodic` extends only x.

A reflected run adds three launches per FFT pair around the unchanged FFTs
(`recordStep()` in `split_step_fourier_method.cpp`):

1. `SpectralExtend` (`kernels/dsl/spectral_extend.dsl`) writes the component, reflected
   per axis, into the first of two complex ping-pong buffers
   (`StateComponent::spectral`, allocated by `MatrixContainer::constructSpectralScratch()`
   at `2 (n + 1)` x `2 (m + 1)` samples);
2. the FFT runs out of place into the second buffer, the linear kernel runs over the
   extended grid (`LinearFourier` geometry from `spectralGrid()`) back into the first,
   and the inverse FFT returns to the second;
3. a `Gather` (the same kernel the sampling path uses) copies the interior, at the odd
   axis' offset of one, into the compact `& fft` scratch the nonlinear and independent
   kernels already read.

The extended grid is up to four times the field, and `2 (n + 1)` is rarely a friendly
FFT size (400 gives 802 = 2 * 401), so a wall costs several times a periodic step.
That prime factor also costs single-precision accuracy: cuFFT and VkFFT transform
such lengths through a Bluestein-type algorithm whose round-off is biased, and an fp32
run at `n = 400` loses about `8e-7` (CUDA) or `2e-7` (Vulkan) of its norm per step,
against `2e-8` for a periodic or smooth length (`n = 404` gives 810 = 2 * 3^4 * 5).
fp64 conserves the norm to rounding. Pick `n + 1` with small prime factors, or
`--precision fp64`, for long wall runs. `SolverFactory::create()` warns for an fp32
wall whose extended length has a prime factor above 7 and prints the nearest smaller
and larger even `n` with a smooth length. An
absorber, a non-zero `dirichlet` value or a non-zero `neumann` flux has no FFT
diagonalisation, so `SolverFactory::create()` throws for them instead of ignoring them.
The 4th-order stencil reads two ghost cells, which the RK zero wall holds at 0 (an
even continuation, not the odd one), so SSFM and RK agree to the stencil's own error
there rather than to rounding.

## Selection

Every scheme registers itself at static-initialization time with

```cpp
REGISTER_SOLVER( "DP45", DormandPrince45, true, "Dormand–Prince 5(4) ..." );
```

which fills `SolverFactory::register_solver()` (key → description, adaptivity,
creator) and mirrors the metadata into `IteratorInfoRegistry` so host-only
code can list schemes without device headers.
`SolverFactory::create(system)` then instantiates `system.iterator`
(`source/session/simulation_session.cpp`), with three gates:

- `fused` and `auto` collapse to `sequential` for `SSFM` and for an embedded pair
  whose adaptive stepping is actually on; the note naming the reason is printed
  when the mode was explicitly `fused` (`auto` resolves silently);
- `--solver SSFM` throws when the active document's `hasSsfm()` is false, listing
  the available keys;
- `--solver SSFM` throws for an axis that is not periodic, `zero` or zero-flux
  (an absorber, a non-zero `dirichlet` value or `neumann` flux), see
  [Walls in SSFM](#walls-in-ssfm); a Dirichlet or Neumann wall forces
  `sequential` only next to a periodic or absorber axis or on several subgrids,
  where the fused kernel does not implement it (zero and absorber walls stay fused
  in every layout, see [solver](solver.md)).

`available_solvers()` is the same registry minus an unavailable `SSFM`, and is
what the start-up banner and `--help` enumerate.

## Adding a scheme

Write a `.cuh` declaring the subclass, a `.cpp` setting `name_`, `description_`,
`k_max_`, `halo_size_`, add its `SchemeSpec` to `scheme_specs.cpp`, call
`configureScheme( schemeSpec( "KEY" ) )`, and end the file with
`REGISTER_SOLVER(...)`; `PHOENIX_tableau_test` then checks the new tableau. Nothing else needs editing: the plan, the
banner, `--solver` parsing and the help listing all derive from that.

# Why

Schemes are data because the alternative — one hand-unrolled stage sequence per
method — is where sign errors and off-by-one stage indices live, and because the
same tableau has to serve both the fixed and the embedded-adaptive step. Keeping
`k_max_`/`halo_size_` an explicit declaration is what lets the solver size the
K-stage matrices and the halo map before any plan exists; the runtime check in
`currentHaloFor()` exists because that declaration cannot be verified statically.

# Examples

```bash
PHOENIX --system gpscalar --solver RK4 sequential --time 10 --process output final psi
PHOENIX --system gpscalar --solver BoSha adaptive tol 1e-5 --time 10 --process output final psi
PHOENIX --system nlse2d --solver SSFM --boundary periodic --time 10 --process output final psi
```

The adaptive retry loop's effect on `dt`, together with the batching rules that
can switch it off, is in [the solver](/architecture/solver.md).
