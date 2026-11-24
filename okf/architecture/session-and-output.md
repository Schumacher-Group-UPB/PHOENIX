---
type: Architecture
title: Sessions and output
description: How a run is driven from argv through the session and solver thread to the output worker, the write queue and the files on disk.
resource: source/session/simulation_session.cpp
tags: [session, threading, output, filehandler, formats]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

A *session* is one run: the `SystemParameters` that describe it, an optional
`Solver`, the thread that advances it, the analysis engine and its worker, and the
`FileHandler` that writes the result. `SimulationSession`
(`include/session/simulation_session.hpp`) owns all of it, and
`source/session/simulation_session.cpp` is the loop.

The file layout, grid convention, `--output` phases and CSV columns are in
[output files](/usage/output-files.md); this concept is the path a run takes to
them.

# How

## From argv to a solver

```
main()
  readConfigFromFile(argc, argv)          -- expand --config
  applyProjectDirective(...)              -- --project import prepends its runstring
  SystemParameters(argv)                  -- system, registry, grid, guards, envelopes
  dispatch on the run mode:
      benchmark.kernels.enabled -> BenchKernels::run
      harness.spec              -> BenchHarness::run
      runs.spec                 -> BenchRuns::run
      !disableRender            -> GuiMode::run
      otherwise                 -> Harness::runSimulation
```

`SystemParameters`' constructor (`source/system/system.cpp`) is where a run string
becomes a configuration: console policy, `resolveActiveSystem()`, the unit table,
`init()` (which applies the inline system parameters, then the registry rows, then the
clause parsers of [the parameter registry](/architecture/parameter-registry.md#grouped-clause-parsers)),
`calculateAuto()` for `dx`/`dy`/`dV`, `evaluateDerivedFormulas()`,
`resolveTimestep()`, `evaluateSystemGuards()`, the envelope-derived `dt`
schedule, `validateInputs()`, then `FileHandler::init()` and the default container.
`--help`, `--list-devices` and `--capabilities-json` branch out before any of the
device work.

`Harness::runSimulation` (`source/harness.cpp`) is the headless driver and the
shortest complete example of the lifecycle:

```cpp
SimulationSession session( system );
session.initializeSolver();     // device select, solver build, analysis, worker, manifest
// ... optional backend-migration round-trip, --project import, timeline load
session.startThread();
session.join();
session.finish();               // worker drain, finalize, manifests, summary
```

`SimulationSession::initializeSolver()` does, in order: create the per-run output
subdirectory when the run mode asked for one, `Compute::Device::select(backend,
device)`, clear the process-global instrument stores (`TimeIt::clear()`,
`KernelCostStore::clear()`), `SolverFactory::create(system)` +
`Solver::initialize()`, build the `SolverMatrixSource` and configure the
`AnalysisEngine`, install the worker handler and start `OutputAnalysisWorker`, and
write the identity half of `manifest.json`. Failure at any point resets the solver
and returns `false`, so the caller only ever sees "no solver".

## The thread lifecycle

| Call | Effect |
| --- | --- |
| `startThread()` | `state_ = Running`, `print::begincli()`, spawn `solverThreadFunc` |
| `halt()` | raise `thread_state_.stop`, notify the pause CV, `join()` — keeps the solver alive |
| `finish()` | `worker_.drain()`, benchmark export, `printCMD`, `solver_->finalize()`, analysis export, final manifest, summary, `times.txt`, optional `.phoenix` write |
| `stop()` | `halt()`, `worker_.stop()`, `solver_.reset()`, `print::endcli()` |

The order is a correctness requirement, not a style choice:

- `finish()` needs a live solver for `finalize()` (final dump, scalar table) and
  for gathering the archive, so `stop()` must not precede it;
- `worker_.stop()` must precede `solver_.reset()`, because the worker's handler
  dereferences `solver_->cache_map_scalar` and the matrices;
- `SimulationSession::~SimulationSession` calls `stop()`, which joins before it
  destroys, so no thread can touch a half-torn session.

`state_` is a plain member written only by the owning thread; the worker sets the
atomics `thread_done_` / `thread_failed_` and `join()` folds them into
`Finished` / `Failed`. A device failure on the worker therefore exits non-zero.

## Cadence and scheduling

Two structures describe output. `OutputSchedule`
(`include/system/output_schedule.hpp`) holds, per channel — `Gui`, `Points`, `Cuts`,
`Stats`, `History`, `Series`, `Stability` — a `Cadence` and an `at` list (`AtTime`:
a time in ps or a percentage of the run, plus its `exact` flag; `include/system/cadence.hpp`),
with a global default and per-channel overrides resolved by `effective(ch)`. An explicit
`--process <channel>` clause replaces the channel's default (`takeOver()`), so an `at`
list alone disables the inherited cadence; `stability` starts with the list
`5% 10% 50% 100%` and no cadence.

`OutputPlan` (`include/system/output_plan.hpp`) holds the WHAT-first phases
`initial`, `final`, `interval`, `matrices` and `at`, each an `OutputRule` with its own key
list, optional cadence, format and precision, plus the `matrices/<batch>` name and the
`at` times of the file dumps (`at_times`, filtered by `SystemParameters::atDumpTimes()`
so a dump at 0% or 100% that the initial or final dump already writes is dropped).
A `type` or `precision` clause outside any phase is held in
`OutputPlan::global_format` / `global_precision` and applies to every phase that
does not override it.

### Event timeline

`EventTimeline` (`include/system/event_timeline.hpp`) is the only place where
simulation-time events are resolved. It holds entries `{t, exact, consumers}` for the
`at` lists (percentages resolved against `t_max`), the file-output `at` dumps and the
`dt_schedule` changes, plus a lazy tick grid for every channel whose cadence is in `ps`
(anchored at the start of the run, or at the time of the last edit of that cadence;
nothing is materialised). `consumers` is a bit mask: one bit per channel, one for the
`at` dumps, one for a dt change. Walltime and iteration cadences and adaptive dt stay
dynamic and are not part of it. The session builds the timeline when the solver thread
starts and calls `sync()` once per outer pass, which rebuilds it when the schedule, the
`at` lists, the dt schedule or `t_max` changed (live edits from the GUI included).

An event is approximate unless it carries `exact`:

- an **approximate** event fires at the first step at or past its time (within a
  float tolerance) and changes no timestep. For a fixed dt its step index is known, so
  `nextApproximateTime()` gives the solver a boundary rounded up to a whole step: a batch ends
  on that step, at most one dt late, and no step is shortened;
- an **exact** event is reported by `nextExactTime()`: the session passes it to the solver
  as the next boundary, and shortens the step that would cross it to land on it
  (one single step, `force_fixed_time_step`). A dt-schedule change is always exact, so the
  new dt starts at its trigger time;
- exact events closer than a hundredth of dt merge into one (the session warns), equal times
  merge silently.

The solver thread keeps one clock per channel (`last_iter`, `last_active`) for the
iteration and wall-clock cadences and a mask of timeline consumers that fired but are not
served yet. Each outer pass:

1. calls `sync()` and hands the next iteration boundary to the solver with
   `setNextBoundaryIteration()`;
2. iterates until a channel or the `at` dump is due, a pause is requested, `t >= t_max`,
   or `iterate()` reports the end. Before every step it asks the timeline for the next
   exact time, re-reading it so a boundary that was just served is never reused, hands
   it to the solver with `setNextBoundaryTime()` and shortens the step that would cross it;
   after every step `advance(t)` moves the cursors and sets the bits of the events that fired;
3. services the `at` dumps (`Solver::outputMatrices` with the `at` rule's selection and
   format) and then the due channels under `display_mutex`, in a fixed order so later
   channels read fresh data: `Gui` (`syncDisplayMatrices`) → `Stats`
   (`cacheValues`, `sampleStats`, snapshot collection) → `Points` → `Cuts` →
   `History` (`cacheMatrices`) → `Series` (`outputIntervalMatrices`) → `Stability`
   (`Solver::checkStability()`, which reuses the host mirrors the earlier channels
   downloaded; the end-of-run check is skipped when a tick already ran at the final time);
4. submits the analysis batch to the worker **outside** the lock.

A wall-clock (`walltime`) cadence cannot be predicted, so it sets no boundary and
is checked once per batch: it can overshoot by at most one batch. Events that only the
`stability` channel waits for set no boundary at all. An event at `t_max` fires only once the
run has ended, so an `at 100%` dump is taken on the final step, together with the `final` dump. A collection
event from `--timeline` is applied between steps; a change that may have flipped a
guard either reconciles inline (headless) or sets
`structural_reconcile_requested` for the GUI thread to handle under a pause.

## Selection and paths

`Solver::outputMatrices(...)` is the single writer for every phase. It walks
`matrix.registry().slots()`, keeps a slot only when it is `active`, allowed by its
guard, and selected, and resolves the selection through `MatrixRegistry`'s token
evaluator: `all`, `mat`, a matrix name or on-disk name, a glob, and `not <pat>`
evaluated left to right, with `never` clearing everything selected before it.
Phase key lists come from `initialOutputKeys()` / `finalOutputKeys()` /
`intervalOutputKeys()` / `historyOutputKeys()`, each falling back to the global
`output_keys` when the phase names none.

Frames go through `FileHandler` (`include/system/filehandler.hpp`), which keeps two
paths: `workspacePath` (where the run lives) and `outputPath` (where files land).
`--path`/`--workspace`/`--outputPath` sets both, defaulting to `data/`; the GUI's
per-launch suffixing calls `useRunSubdirectory()`, which creates the first free
`run_NNN/` and moves `outputPath` into it before anything is written. Headless runs
never do this.

History and series frames use the per-invocation batch:

```
matricesOutputPrefix("history") -> "matrices/<batch>/"
matricesOutputPrefix("series")  -> "matrices/<batch>/series/"
```

`matricesBatch()` resolves `batch_000`, `batch_001`, … once per run by scanning
the directory, and `--process output matrices batch <name>` pins it through
`setMatricesBatch()`, which rejects anything that is not a single path component.
The point of the folder is that a rerun with a different grid or cadence appends a
new batch instead of mixing incompatible files.

## The write queue

Matrix writes are asynchronous. `queueComplexMatrix()` / `queueRealMatrix()` take
ownership of a host buffer, block the producer while more than
`kMaxPendingBytes` (1 GiB) is outstanding, and hand the item to a pool of
`workerThreads`. Each item carries the region, the increment, the `Header`, the
resolved format and precision, and the destination path, so a worker needs no
solver state.

`waitForCompletion()` waits for the queue **and** the in-flight counter: an empty
queue only means the items were handed out. A failed open, write or close goes
through `recordFailure()`, which logs once per file, remembers the first reason,
and sets `writeFailed_`; `finish()` turns `hadWriteError()` into
`State::Failed`, so a 0-byte output file cannot be reported as a successful run.

`OutputAnalysisWorker` (`include/session/output_worker.hpp`) is the second
background thread and a different contract: bounded by a count (`capacity`, 64)
and a byte budget (256 MiB), and when either is exceeded it **coalesces the
oldest** pending batch rather than blocking the solver. That is deliberate — a
topology pass that cannot keep up must lose samples, not stall the device — and it
is logged once with a `dropped()` count reported in `finish()`.

Reads are separate again: `requestMatrixLoad()` returns a
`shared_future<shared_ptr<const LoadResult>>` served by a small read pool with a
2 GiB LRU (`--filehandler lru`), so several consumers of the same history frame
share one load and the GUI never blocks on a saturated write queue.
`clearMatrixCache()` bumps an epoch so a read that overlapped the clear is not
cached.

## Formats and the files a run leaves

`include/misc/matrix_io.hpp` is the single host-side hub: `MatrixFormat` is `Txt`,
`Npy` or `Ash`; `formatFromPath()` / `extensionFor()` map extensions;
`serializeMatrix()` / `parseMatrix()` dispatch on the format; `probeMatrixBytes()`
reads only a header, so indexing a large history directory never loads the
payload. `include/misc/simple_binary.hpp` writes the NumPy v1.0 header (magic
`\x93NUMPY`) and its PHOENIX sibling (`\x93PHOENIX`), with `fortran_order: False`
and `f8` / `c16` dtypes; the host side is always fp64, so a device element type is
converted at the boundary.

Two further details belong to the writer: the default container
(`FileHandler::resolveDefaultFiletype`) and the on-disk shape of an FFT
spectrum. Both are stated once, with the rest of the format rules, in
[output files](/usage/output-files.md).

`RunManifest::writeRunManifest()` writes `<outputPath>/manifest.json` twice — the
identity half at solver init and the output half at `finish()` — and returns false
rather than failing the run. `--process output never` short-circuits it, as it does
`times.txt` and the analysis export.

# Why

The queue is bounded and the analysis queue coalesces because the two have
opposite failure modes: dropping a matrix frame loses data the user asked for, so
the writer blocks the producer; dropping an analysis sample loses a measurement
the user can recompute, so the worker drops the oldest instead of stalling the
solver. Keeping device reads on the solver thread and file writes on workers is
what lets a run stay device-bound: neither the disk nor the CPU analysis passes
sit between two steps.

# Examples

A complete headless run and what it produces:

```bash
PHOENIX --system gpscalar --N 256 256 --L 40 40 --time 100 \
  --process output final psi --process output interval every 5ps psi --path out
```

```
out/
  psi.txt
  scalar.txt
  times.txt
  manifest.json
  matrices/batch_000/series/psi_5.000000.txt
```

`scalar.txt` comes from `Solver::cacheValues()` + `cacheToFiles()`, `times.txt`
from `TimeIt::toFile()`, and the batch folder from `FileHandler::matricesBatch()`.
Frame naming and the column meanings are in
[output files](/usage/output-files.md); the step loop that services the channels
is [the solver](/architecture/solver.md).
