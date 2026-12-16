#pragma once

/**
 * @file solver.hpp
 * @brief Owner of the device state and driver of the time stepping.
 *
 * Host-compiler safe: the state is backend-neutral and the step verbs live on
 * the Dispatcher, so nothing here pulls in a CUDA or Vulkan header.
 */

#include <iostream>
#include <map>
#include <functional>
#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include "analysis/observable_expr.hpp"
#include "core/types.hpp"
#include "solver/device_matrix.hpp"
#include "system/system_parameters.hpp"
#include "system/filehandler.hpp"
#include "solver/matrix_container.cuh"
#include "solver/level_transfer.hpp"
#include "backend/dispatcher.hpp"
#include "compute/device/fft.hpp"
#include "compute/device/rng.hpp"
#include "compute/host/rng.hpp"
#include "misc/bench_sink.hpp"
#include "misc/escape_sequences.hpp"
#include "solver/iterator/butcher_tableau.hpp"
#include "solver/iterator/step_plan.hpp"
#include "solver/execution_strategy.hpp"

namespace PHOENIX {

/**
 * @brief Base solver: owns the device state and drives the selected time-stepping scheme.
 *
 * The schemes themselves register via REGISTER_SOLVER. The solver holds no
 * physics: the iterators drive the Dispatcher's step verbs, which launch the
 * JIT-compiled DSL kernels.
 * @par Threading
 * The solver runs on the solver thread; the GUI may touch it only inside a ScopedSolverPause.
 * @par Subclassing
 * An iterator sets name_/description_/k_max_/halo_size_ in its constructor and installs its
 * tableau plus SchemeSpec via configureScheme(). Only a scheme that is not a Butcher tableau
 * (SSFM) overrides step().
 */
class Solver : public PHOENIX::Bench::Sink {
   public:
    PHOENIX::SystemParameters& system; ///< The run's parameter set.
    PHOENIX::FileHandler& filehandler; ///< The output writer, i.e. system.filehandler.

    std::unique_ptr<Dispatcher> dispatcher_; ///< Backend execution-plan dispatcher; owns the backend device and the RK step verbs. Declared before every other device-owning member on purpose: destruction runs in reverse declaration order, and the matrices, envelope buffers, FFT and RNG all allocate from the device this owns. Releasing them after it would hit a dead allocator.

    /**
     * @brief One declared temporal envelope slot's amplitude vectors.
     *
     * Bound by the kernels as `<slot>_amp` (at t) and `<slot>_amp_next` (at t+dt); both are
     * refilled every step by updateKernelTime(), one upload per level and kind.
     * @note A recorded plan may hold K step-blocks (supersteps with refinement zones); block `b` binds slice `b` on the base level
     * and slices `b * 4^l .. (b + 1) * 4^l - 1` on level `l`, so K steps run under one submission without re-uploading between them.
     */
    struct TemporalAmplitude {
        /**
         * @brief The amplitude buffers of one refinement level.
         * @note Each level steps with its own dt, so its amplitudes are sampled at its own times.
         */
        struct Slices {
            PHOENIX::TaggedDeviceBuffer amp;      ///< amplitudes, sliced per step of the recorded plan
            PHOENIX::TaggedDeviceBuffer amp_next; ///< amplitudes at t + dt, sliced per step of the recorded plan
            std::vector<Type::complex> amp_host;      ///< host copy of what `amp` holds on the device (empty until the first upload); an unchanged refill is not uploaded again
            std::vector<Type::complex> amp_next_host; ///< host copy of what `amp_next` holds on the device, like `amp_host`
        };
        std::vector<Slices> levels = std::vector<Slices>( 1 ); ///< Amplitude buffers per refinement level, indexed by level; level 0 always exists and is the only one filled for a run without refinement.
        std::vector<Type::complex> stage;      ///< scratch: the `amp` values of all slices of the level being filled
        std::vector<Type::complex> stage_next; ///< scratch: the `amp_next` values of all slices of the level being filled
        std::size_t group_count = 0;          ///< elements per slice (envelope groups)
        std::string slot;                     ///< declared envelope slot name (binding key)
        Envelope* envelope = nullptr;         ///< resolved source (no per-step name lookup)
    };
    std::vector<TemporalAmplitude> dev_temporal_amplitudes; ///< one entry per declared temporal slot

    PHOENIX::TaggedDeviceBuffer env_origin; ///< Per-subgrid padded-cell origin for the generated envelope helpers. Two int32 per subgrid, bound as `phx_env_origin` so one compiled envelope kernel serves every subgrid and graph replay stays correct.

    /**
     * @brief Build env_origin from the final subgrid geometry (once, in initialize).
     * Subgrid `s = row * columns + column` stores its origin as (column offset, row offset) in grid cells, the order the helper reads as (`ox`, `oy`).
     * The generated helper subtracts the halo and the origin to recover a global coordinate, so one
     * compiled kernel serves every subgrid and a graph replay stays correct.
     */
    void initializeEnvelopeOrigins();

    /**
     * @brief Adaptive-caching detector state (Auto slots only).
     *
     * A moving layer whose motion signature is unchanged for `cache_after_steps` steps is
     * switched to a cached matrix read.
     */
    struct EnvelopeMotionLayer {
        std::string last_sig;              ///< motion signature at the previous step
        int         stable_steps = 0;      ///< consecutive steps with an unchanged signature
        bool        forced_cached = false; ///< switched to the cached read
    };
    /**
     * @brief Per-envelope-slot motion state: one entry per layer of the envelope.
     */
    struct EnvelopeMotion {
        std::vector<EnvelopeMotionLayer> layers; ///< parallel to the envelope's layers
        int cache_after = 10;                    ///< threshold (from the envelope)
    };
    std::map<std::string, EnvelopeMotion> env_motion_;          ///< per declared slot
    std::map<std::string, std::vector<bool>> env_forced_cache_; ///< per slot/layer override

    /**
     * @brief Decides, per auto-compute envelope layer, whether it can stop being evaluated inline.
     * Only ComputeMode::Auto slots participate; an explicit mode, or one already normalised to device
     * because the slot moves, is decided elsewhere. A layer is eligible for caching only when its
     * motion signature is identical across the whole recorded batch, because the fill uses the
     * batch-start time while the batch executes every step in between. The streak counter then has
     * to reach the envelope's cache_after_steps before the flag flips, and each flip materializes
     * the matrix and marks the parameters dirty so the emitted kernel is re-recorded.
     */
    void updateEnvelopeMotion();

    /**
     * @brief Per-slot/per-layer forced-cached flags (empty when none).
     * @return [const std::map<std::string, std::vector<bool>>&] Forced-cached flags per slot name, one bool per layer.
     */
    const std::map<std::string, std::vector<bool>>& forcedCachedLayers() const { return env_forced_cache_; }

    /**
     * @brief True while any envelope still has a time-dependent inline layer.
     *
     * A moving layer that the adaptive detector has not switched to a cached read counts, and so
     * does the inline layer of a temporal operator chain, whose temporal factors are evaluated from
     * `t` inside the helper. The inline helper uses the batch-start `t`, so batching falls back to
     * one step while this holds.
     * @return [bool] `true` when at least one time-dependent envelope layer is evaluated inline.
     * @note Such a layer reads the batch-start `t`, so a batched plan would freeze its movement
     * or its temporal factors.
     */
    bool anyEnvelopeInline() const;

    /**
     * @brief True while any slot is a host-refreshed operator chain, which a batched plan would freeze.
     * @return [bool] `true` when at least one slot's chain satisfies `Envelope::chainNeedsHost()`.
     * @note Such a chain is evaluated on the host once per step, which rules out folding several
     * steps into one plan. Separable and inline chains are not counted.
     */
    bool anyHostEnvelopeChain() const;

    /**
     * @brief Re-evaluate every host-refreshed operator chain at the current simulation time and upload it.
     * Only chains satisfying `Envelope::chainNeedsHost()` are visited: their time dependence neither
     * factors out nor can be inlined into the kernel. Every other slot is uploaded once and never
     * touched per step. A fresh cleared set per slot keeps `replace` / `multiply` semantics
     * independent of the order the slots are visited in, because each chain writes only its own matrix.
     */
    void refreshHostEnvelopeChains();

    /**
     * @brief Fills a declared slot's device matrix, or returns false when it is not expressible.
     * @param[in] slot_name [const std::string&] The declared envelope slot name.
     * @return [bool] false when the slot is not a declared envelope slot.
     */
    bool materializeEnvelopeMatrix( const std::string& slot_name );

    /**
     * @brief Creates one amplitude slot pair per declared temporal envelope.
     * The envelope is resolved once here so no per-step name lookup happens, and the group count is
     * captured as the starting point for updateKernelTime()'s live-edit detection. Every buffer is
     * tagged with the run's complex ceiling even when the slot is empty: the emitted kernel still
     * declares its `<slot>_amp` bindings, and the KernelArgList cross-check rejects a binding whose
     * element size disagrees with the kernel's resolved type.
     */
    void initializeTemporalAmplitudes();

    /**
     * @brief The amplitude buffer of a declared temporal slot.
     * @param[in] slot [const std::string&] The declared envelope slot name.
     * @return [const PHOENIX::TaggedDeviceBuffer*] The slot's level-0 amplitude buffer, or nullptr when it is not a temporal envelope.
     */
    const PHOENIX::TaggedDeviceBuffer* temporalAmplitude( const std::string& slot ) const;

    /**
     * @brief The number of amplitudes of a declared temporal slot.
     * @param[in] slot [const std::string&] The declared envelope slot name.
     * @return [std::size_t] The group count, not the batch-sliced buffer length; 0 for an unknown slot.
     */
    std::size_t temporalAmplitudeCount( const std::string& slot ) const;

    static constexpr int kMaxBatchSteps = 16; ///< Maximum number of fixed steps folded into one recorded plan and submission. Each folded step amortizes the ~50-70 us per-submission latency. The cap keeps re-records cheap and the per-slot amplitude slice buffers small.

    int batch_index_ = 0; ///< Batch slice index the dispatcher is recording (0..batch_steps_-1).

    int batch_steps_ = 1; ///< Batch length the current plan was recorded with; slices filled.

    Type::real step_dt_ = 0; ///< The dt the current step runs with: set by iterate() before step() and by each adaptive attempt, so iterate() advances `t` by the dt of the accepted attempt rather than the one adaptTimeStep() chose for the next step.

    double next_boundary_time_ = 0.0; ///< Caller-set output boundary (0 = none), so no sample is skipped.

    double next_approximate_time_ = 0.0; ///< Caller-set time of the next approximate event (0 = none): the batch ends at the first step at or past it, and the timestep is not changed.

    long long next_boundary_iteration_ = -1; ///< Caller-set output boundary in iterations (-1 = none).

    /**
     * @brief Batch length for the next iterate: min(kMaxBatchSteps, steps to the nearest boundary), or 1.
     * Boundaries are t_max, the FFT-filter cadence, the caller's output boundary and the next
     * timeline event. Batching is also refused for adaptive stepping, imaginary time, stochastic
     * noise, an active benchmark, multiple subgrids, a kernel body referencing `t`,
     * and an inline envelope. A dt schedule batches: each change time is an exact boundary the
     * session lands on, and the batch length is chosen per segment from that segment's dt. The next
     * approximate event is a boundary rounded up to a whole step, so a batch ends on the first step at
     * or past it without any step being shortened. A periodic boundary also refuses it, but only for a scheme that carries
     * halo rings (`halo_size_ > 0`): the wrap is realised by the halo exchange, which runs once per
     * plan. An absorber, Dirichlet or Neumann wall batches: Dispatcher::solverSequence() records the
     * ghost refill at the head of every folded step, so a batched run is bit-identical to an
     * unbatched one. A halo-free scheme such as SSFM realises its walls inside the FFT step.
     *
     * Every refusal names its reason, but the warning is only emitted for an explicit
     * `--solver batch N` and only once, so a forced fixed step stays silent. A boundary closer than
     * one step is honoured as a single step rather than batched past. Time boundaries are floored
     * when they must be landed (output, t_max, timeline) and ceiled for the FFT cadence, which fires
     * once t passes it; an iteration boundary is always landed. The length itself is chosen once per
     * interval, when the boundary changes, and divides the full interval rather than the shrinking
     * remainder, so the plan's block count stays stable and is not re-recorded every step.
     * @param[in] force_fixed_time_step [bool] true when the caller needs an exact single step.
     * @return [int] A step count of at least 1.
     */
    int computeBatchSteps( bool force_fixed_time_step );

    bool batch_warning_emitted_ = false; ///< True once the "explicit batch cannot take effect" warning was emitted.

    bool adaptive_floor_warned_ = false; ///< True once the "accepted at the adaptive dt floor" warning was emitted.

    bool adaptive_nonfinite_warned_ = false; ///< True once the "error estimate is not finite" warning was emitted.

    std::uint64_t adaptive_rejected_steps_ = 0; ///< Adaptive steps rejected and retried so far; reported by finalize().

    double latched_batch_boundary_ = -1.0; ///< Boundary the latched batch length was chosen for (-1 = none yet).
    long long latched_batch_iter_boundary_ = -1; ///< Iteration boundary the latched batch length was chosen for (-1 = none).
    bool latched_batch_is_iter_ = false; ///< True when the latched interval is bounded by an iteration count.
    int latched_batch_steps_ = 1; ///< Batch length chosen for the current interval (see computeBatchSteps).

    /**
     * @brief Set the caller's next boundary time (output / analysis cadence).
     * @param[in] t [double] Boundary time in the solver's time unit.
     */
    void setNextBoundaryTime( double t ) { next_boundary_time_ = t; }

    /**
     * @brief Set the time of the next approximate event.
     * The step index of the event is known for a fixed dt, so the planner ends a batch at the first
     * step at or past @p t (rounded up, like the FFT cadence) without shortening any step; the batch
     * length is chosen as for an exact boundary, so a regular cadence does not re-record.
     * @param[in] t [double] Event time in ps; 0 for none.
     */
    void setNextApproximateTime( double t ) { next_approximate_time_ = t; }

    /**
     * @brief Set the caller's next boundary iteration (output / analysis cadence).
     * @param[in] it [long long] Boundary iteration index.
     */
    void setNextBoundaryIteration( long long it ) { next_boundary_iteration_ = it; }

    Type::real fft_cached_t_ = 0.0; ///< Last simulation time the FFT filter ran at (ps cadence path).
    Type::uint32 fft_cached_iter_ = 0; ///< Iteration the FFT filter last ran at (iteration cadence path).
    std::chrono::steady_clock::time_point fft_cached_wall_{}; ///< Wall-clock instant the FFT filter last ran at (walltime cadence path).
    bool fft_wall_initialized_ = false; ///< False until `fft_cached_wall_` has been seeded.
    bool fft_once_applied_ = false; ///< True once a `Cadence::once` FFT filter has been applied.

    MatrixContainer matrix; ///< All compute matrices of the base grid (level 0): device, plus host mirrors where persistence asks for them. Refined levels own theirs in refined_matrices_.

    std::vector<std::unique_ptr<MatrixContainer>> refined_matrices_; ///< The matrix containers of the refined levels 1, 2, ..., parallel to refined_levels_. Each holds the state components and RK stage buffers of one level's atlas, sized to its grid.

    /**
     * @brief The matrix container of one refinement level.
     * @param[in] level [int] Refinement level; 0 is the base grid.
     * @throws std::out_of_range When @p level is negative or no such level exists.
     * @return [MatrixContainer&] Level 0 is `matrix` itself; level `l > 0` is `*refined_matrices_[l - 1]`.
     * @note The step verbs operate on the container of the level they record for (Dispatcher::currentLevel()).
     */
    MatrixContainer& levelMatrix( int level );

    /**
     * @brief The matrix container of one refinement level.
     * @param[in] level [int] Refinement level; 0 is the base grid.
     * @throws std::out_of_range When @p level is negative or no such level exists.
     * @return [const MatrixContainer&] See the non-const overload.
     */
    const MatrixContainer& levelMatrix( int level ) const;

    /**
     * @brief Creates the refined levels of the run's refinement zones and initializes them from the base state.
     * The zone hierarchy parsed from `--zone` is rebuilt with the halos the solver chose. Level `l` gets one
     * zero-boundary atlas (`atlas.width x atlas.height` cells, one subgrid) with `dx_l = dx_0 / 2^l` and `dt_l = dt_0 / 4^l`, its
     * own matrix container and halo map. A state component fed by initial-state envelopes starts from the envelope sum evaluated on
     * the level's own cells (rings included); every other component (random `--initRandom` seeding, file-loaded terms, no envelope) has
     * its level cores interpolated from the parent, coarsest first, and is filled once (LevelTransfer::initializeFromParent()).
     * The base state is not changed. The zone list and the level cores after this initialization are kept (initialZones(), restoreInitialLevels()).
     * Every envelope slot that acts on the levels (levelEnvelopeSlot()) is evaluated on every level (fillLevelEnvelopes()) and the cell map
     * the inline envelope helpers read is uploaded.
     * @throws std::runtime_error When the run uses a feature the levels do not support (a host-refreshed envelope chain, stochastic noise,
     * adaptive stepping, imaginary time, SSFM, several base subgrids); the message names the feature. An FFT mask filter is supported: applyFFTFilter()
     * filters the base and carries the change into the levels.
     * @note No-op without zones. Called once from initialize(), after the base matrices and their initial state exist.
     */
    void initializeZoneLevels();

    /**
     * @brief Replaces the refinement zones of the running simulation by a new list and keeps the state.
     * The list is merged first (Zones::mergeContainedZones(): a zone inside a zone of the same level is absorbed, one info line says how many), then validated (Zones::validateZones(): every zone rule, the scheme's ring and nesting distance), then the features the levels do not support are
     * refused (checkZoneSupport()); an error leaves the simulation untouched. Then the refined levels are rebuilt for the new hierarchy (createZoneLevels(): atlases, envelopes
     * evaluated on the new cells at the current time, cell maps, transfer tables) and every state component of every level is carried over
     * (LevelTransfer::carryOver()): a core cell that was a core cell of the same level keeps its value, every other core cell is interpolated from the new parent level (bicubic,
     * coarsest first), rings and overlap copies are filled, and the levels are restricted into the base, so the base holds the restriction of the levels in the footprints as after a
     * superstep. The old level buffers are freed. Removing every zone leaves the base as it is and returns to the path of a run without zones; adding zones to a run without
     * them interpolates the new levels from the base (the envelope-evaluated initial state is only for t = 0). The recorded plan is invalidated, the kernel runtime forgets its
     * argument lists, and the next iterate() records the new plan; kernel variants that depend on the table sizes are compiled on first use (a pure translation of a zone away from
     * the walls reuses the variants of the previous change of the same distance).
     * @param[in] requested [const std::vector<Zones::Zone>&] Zones in priority order; empty removes all zones. A list whose merged form equals the current one is a no-op (bit-identical continuation).
     * @throws Zones::ZoneError When a zone rule is violated (`ZoneError::zone` names the zone of the merged list).
     * @throws std::runtime_error When the run uses a feature the levels do not support (see initializeZoneLevels()), or the base grid has several subgrids.
     * @throws std::exception Whatever the allocation or the transfer launches throw; the previous levels are restored, so the state of the simulation is unchanged.
     * @note Threading: only between plans, never concurrently with iterate(), the output or display syncs, or a reader of zoneHierarchy() and levelDisplayData(): call it on the
     * solver thread between two iterate() calls while holding the display mutex (the timeline replay does), or from another thread while the solver thread is parked by ScopedSolverPause. The caller computes a
     * moved zone list with Zones::moveZone() and passes it here. Needs a device allocation of the new levels next to the old ones (peak memory of both sets).
     */
    void setZones( const std::vector<Zones::Zone>& requested );

    /**
     * @brief Throws when the run uses a feature refined levels do not support.
     * @throws std::runtime_error Naming the feature (a host-refreshed envelope chain, stochastic noise, adaptive stepping, imaginary time, SSFM, several base subgrids).
     *         The several-subgrids message says whether the layout was given with `--solver ... subgrid` (drop it) or chosen by the autotuner (start with the zones or force `subgrid 1 1`).
     */
    void checkZoneSupport() const;

    /**
     * @brief Builds the refined levels of a hierarchy: parameters, matrix containers, halo maps, initial-state components evaluated on the levels' own cells, temporal-amplitude slots, the transfer tables, the cell maps and the envelopes of the levels.
     * @param[in] hierarchy [const std::shared_ptr<const Zones::PatchHierarchy>&] Hierarchy built with the solver's halos; at least one zone.
     * @param[in] envelope_initialized [const std::set<std::string>&] State components whose atlases start from the envelope evaluation (empty for a running state).
     * @note Expects the refined-level members to be empty. The state components not in @p envelope_initialized are zero afterwards; the caller fills them (LevelTransfer::initializeFromParent() or LevelTransfer::carryOver()).
     */
    void createZoneLevels( const std::shared_ptr<const Zones::PatchHierarchy>& hierarchy, const std::set<std::string>& envelope_initialized );

    /**
     * @brief Whether an envelope slot has to be evaluated on the refined levels.
     * A slot does unless its envelope is empty or it only supplies the initial state of a state component (`init envelope` /
     * `init copy`) and no kernel reads it: the initial state lives on the base and the cores are interpolated from it.
     * @param[in] slot [const System::EnvelopeSlot&] The declared slot.
     * @return [bool] true when a level kernel can read the slot.
     */
    bool levelEnvelopeSlot( const System::EnvelopeSlot& slot ) const;

    /**
     * @brief Evaluates the envelope slots that act on the levels into the matrices of every refined level, at the current time.
     * Every group of a slot is calculated on the host at the cell centres of the level's atlas cells (Envelope::Dimensions with the
     * hierarchy's cell map): analytic terms and formulas exactly at the fine coordinates, a file-loaded term interpolated bilinearly
     * from the base matrix. Layers the kernels compute inline ignore their matrix. A cell no zone uses holds zero.
     * @param[in] slot_name [const std::string&] Only this slot, or every slot acting on the levels when empty.
     * @note No-op without refined levels. Called once at initialization and again when an envelope layer is switched to a cached read.
     */
    void fillLevelEnvelopes( const std::string& slot_name = std::string() );

    /**
     * @brief The cell map of a refined level's atlas as the envelope helpers read it.
     * @param[in] level [int] Refinement level `>= 1`.
     * @throws std::out_of_range When the level does not exist.
     * @return [PHOENIX::TaggedDeviceBuffer&] Two int32 per padded atlas cell (global column and row, `-1` when unused), bound as `phx_env_cells`.
     */
    PHOENIX::TaggedDeviceBuffer& levelEnvelopeCells( int level ) { return level_env_cells_.at( std::size_t( level - 1 ) ); }

    /**
     * @brief Writes every refined level's atlas to the run's output path as `level<l>_<name>.npy` (the whole atlas, rings included)
     * and the block layout as `level<l>_blocks.txt`.
     * @note Whole-atlas dump of the final state for inspection and tests; the zone cores of every written matrix are
     * written by queueZonePatches(). No-op without refined levels.
     */
    void dumpLevels();

    /**
     * @brief Queues the patch file of one state matrix: the core of every zone of every refined level.
     * The cores come from the current state of the refined levels, so the call belongs between plans, where
     * every state is back in `current`. The file is `<file_name>.patches.npz` for the binary formats and
     * `<file_name>.patches.txt` for text (FileHandler::outputPatchesToFile()), next to the matrix file `file_name`. The set is capturePatchSet().
     * @param[in] matrix_name [const std::string&] Declared name of the state matrix.
     * @param[in] file_name [const std::string&] Name of the matrix file without extension, including prefix and suffix.
     * @param[in] format [const std::string&] Matrix container format token; empty selects the global output filetype.
     * @param[in] precision [int] Significant digits for text output; negative selects the global precision.
     * @note No-op without refined levels or when the refined levels hold no component @p matrix_name.
     */
    void queueZonePatches( const std::string& matrix_name, const std::string& file_name, const std::string& format, int precision );

    /**
     * @brief Reads the owner cores of one state component out of every refined level.
     * @param[in] matrix_name [const std::string&] Declared name of the state component.
     * @return [Output::PatchSet] One block per zone of the hierarchy (level, zone, base rectangle, level-cell origin, size, spacing, physical origin, core values) in zone-list order per level, stamped with the current time; no blocks when the run has no refined levels or they hold no such component.
     * @note Reads the current state of the levels, so the call belongs between plans, where every state is back in `current`. The cores are the same cells queueZonePatches() writes to the patch files.
     */
    Output::PatchSet capturePatchSet( const std::string& matrix_name );

    /**
     * @brief Reads the owner cores of every state component of the refined levels: the host-side level state that, with the base state and the zone list, reproduces the run.
     * @return [std::map<std::string, Output::PatchSet>] Cores by state-component name (capturePatchSet()); empty without refined levels.
     * @note Used by snapshots, `.phoenix` projects and resume. Between plans only.
     */
    std::map<std::string, Output::PatchSet> captureLevelCores();

    /**
     * @brief Writes captured owner cores into the refined levels and rebuilds everything that is derived from them.
     * Per component and level the cores are placed into an otherwise zero atlas, uploaded to the current and the step buffer, then every level is filled once, coarsest first (LevelTransfer::fillLevels():
     * rings interpolated from the parent, non-owner overlap copies taken from the owners, unused cells zeroed), exactly the cells a superstep refills before reading them. The base state is neither read as a source of
     * the cores nor changed, but the rings are interpolated from it, so call this after the base state has been restored. A component of the levels that @p cores does not mention keeps its values.
     * @param[in] cores [const std::map<std::string, Output::PatchSet>&] Cores by state-component name, as captureLevelCores() returns them.
     * @throws std::runtime_error When the run has no refined levels, or the blocks of a set (levels, zones, base rectangles, level-cell origins, sizes) are not those of the run's hierarchy; nothing is changed then.
     * @note Between plans only. Applying what captureLevelCores() returned on the same zones continues bit for bit.
     */
    void applyLevelCores( const std::map<std::string, Output::PatchSet>& cores );

    /**
     * @brief Re-derives every refined level from the current base state: the core cells are interpolated from the parent, coarsest first, and every level is filled once (LevelTransfer::initializeFromParent()).
     * @note The fallback for a base state restored without level cores. The base is not changed. Between plans only; no-op without refined levels.
     */
    void reinterpolateLevels();

    /**
     * @brief The zone list the run had after the initialization.
     * @return [const std::vector<Zones::Zone>&] The zones, empty for a run that started without zones.
     */
    const std::vector<Zones::Zone>& initialZones() const { return initial_zones_; }

    /**
     * @brief Writes the level cores captured after the initialization into the refined levels (applyLevelCores()).
     * @throws std::runtime_error When the current zone list is not initialZones().
     * @note The reset to the initial state: call setZones( initialZones() ) first, while the base still holds the state the levels belong to (the zone change restricts the levels into the base), then reset the base state, then call this. No-op without refined levels.
     */
    void restoreInitialLevels();

    /**
     * @brief Sets t and dt of every refined level from the base level, for the superstep about to be recorded or replayed.
     * Level `l` takes the base time `t` and `dt_l = dt / 4^l`, so the scalar slot `s` of a level-`l` launch
     * reads `t + s * dt_l`.
     */
    void syncRefinedLevelTimes();

    /**
     * @brief Records one superstep: the next finer level is filled from level @p level, @p level steps, the finer level advances four times (recursively) and is restricted back.
     * Each level-`l` step launches with scalar slot = its substep index within the base step, so a refined
     * level that steps `4^l` times per base step uses slots `0 .. 4^l - 1`; folded supersteps of a batched plan share these slots. The fill and restriction are LevelTransfer launches
     * in the same plan. Called inside the solverSequence content lambda only, never on replay.
     * @param[in] level [int] The level to step; 0 is the base grid.
     * @param[in] substep [Type::uint32] Index of this step among the level's steps of the superstep.
     * @note Finishes by resetting the dispatcher's recording level to 0.
     */
    void recordSuperstep( int level = 0, Type::uint32 substep = 0 );

    std::unique_ptr<Compute::Device::FFT> fft_; ///< Backend device FFT, created by the dispatcher; the host FFT is separate and for the GUI.

    std::unique_ptr<Compute::Device::RNG> rng_; ///< Backend device RNG for the stochastic noise, created by the dispatcher.

    Compute::Host::RNG host_rng_; ///< Host-side RNG for the random initial-state noise, shared with the GUI's envelope noise.

    /**
     * @brief Direction enum of the device FFT.
     */
    using FFTDirection = Compute::Device::FFT::Direction;

    /**
     * @brief The execution dispatcher: plan verbs, RK step verbs, kernel runtime.
     * @return [Dispatcher&] Dispatcher owned by this solver.
     */
    Dispatcher& dispatcher();

    /**
     * @brief The geometry and time parameters of one refinement level.
     * @param[in] level [int] Refinement level; 0 is the base grid.
     * @throws std::out_of_range When @p level is negative or no such level exists.
     * @return [const SystemParameters::KernelParameters&] Level 0 is `system.p` itself (a reference, so live edits and the
     * autotuner's re-layout stay visible); level `l > 0` is `refined_levels_[l - 1]`.
     * @note Kernel emission, scalar sync and launch shapes read the level of the kernel they serve through this
     * accessor instead of `system.p`.
     */
    const SystemParameters::KernelParameters& levelParameters( int level ) const;

    std::unique_ptr<LevelTransfer> level_transfer_; ///< Device transfer tables and launches of the refinement zones; null without refined levels.

    std::vector<PHOENIX::TaggedDeviceBuffer> level_env_cells_; ///< Cell map of every refined level's atlas (levelEnvelopeCells()), parallel to refined_levels_.

    std::vector<Zones::Zone> initial_zones_; ///< The zone list after the initialization (restoreInitialLevels()).
    std::map<std::string, Output::PatchSet> initial_level_cores_; ///< The level cores after the initialization, by state component (restoreInitialLevels()); empty without zones.
    std::size_t level_display_serial_ = 0; ///< Display mirror serial of the copies in level_display_ (syncLevelDisplay()).
    std::vector<std::map<std::string, Type::host_vector<Type::complex>>> level_display_; ///< Host copies of the refined levels' state atlases for the GUI (syncLevelDisplay()), parallel to refined_levels_; written on the solver thread and read under the display lock.

    std::vector<SystemParameters::KernelParameters> refined_levels_; ///< Parameters of the refined levels 1, 2, ...; empty while the run has no refinement zones.

    std::atomic<bool> parameters_are_dirty { false }; ///< Set when KernelParameters change at runtime, forcing the plan to be re-recorded. @note Re-recording is not free; set it on real parameter changes only. Atomic because the GUI thread sets it while the solver thread reads it.

    std::atomic<bool> structural_reconcile_requested { false }; ///< Set by the timeline replay when a change may have flipped a guard; consumed by the GUI. The GUI frame loop performs refreshGuardsAndReconcile() under ScopedSolverPause when this is set, because materializing a matrix reallocates storage and would dangle cached DeviceMatrix pointers. Headless runs reconcile inline.

    /**
     * @brief Re-initialize the noise RNG state with a new seed, effective on the next step.
     * @param[in] seed [Type::uint32] The new Philox/cuRAND seed.
     * @pre Must be called under ScopedSolverPause.
     */
    void reseedRandomNumberGenerator( Type::uint32 seed );

    /**
     * @brief Returns the RNG's device step counter, or 0 when no RNG is bound.
     * @return [std::uint64_t] The engine's per-step counter, or 0 for an engine that cannot be resumed mid-stream.
     */
    std::uint64_t rngStep() const;

    /**
     * @brief Restores the RNG's device step counter for a resumed run.
     * @param[in] step [std::uint64_t] The stream position previously returned by rngStep().
     * @note Call after reseedRandomNumberGenerator(), which resets the counter to 0.
     * @pre Must be called when no worker thread is iterating.
     */
    void setRngStep( std::uint64_t step );

    /**
     * @brief Zero the RNG noise buffer on device; no-op when noise was never allocated.
     * @pre Must be called under ScopedSolverPause.
     */
    void clearRandomNumberBuffer();

    /**
     * @brief Switch the stochastic-noise RNG engine live, restarting the stream from the current seed.
     * @param[in] engine [const std::string&] "philox" or "curand"; it must be listed by the backend's capabilities.
     * @pre Must be called under ScopedSolverPause.
     * @note The dispatcher rebuilds its RNG from system.rng_engine, so the member is updated before
     * the handle is re-fetched.
     */
    void setRngEngine( const std::string& engine );

    /**
     * @brief Migrate the live state between backends: pause, drain to host, re-record, resume.
     * @param[in] target_backend [const std::string&] A BackendRegistry CLI key.
     * @return [bool] false when the target is unavailable or not switchable; true once the round-trip
     * completed.
     * @pre Must be called under ScopedSolverPause.
     * @note Only the same-backend round trip exists in this phase; migrating to a different backend
     * would have to allocate on the new backend instead of invalidating the recorded plan.
     */
    bool migrateBackend( const std::string& target_backend );

    /**
     * @brief Copies every state component's current and buffer matrix to the host, then drains the
     * device.
     * The components are walked from the resolved state list so no matrix name is hard-coded.
     * synchronizeDevice() is used rather than a CUDA-specific call because drain/restore is the
     * backend-migration path and must run on whichever backend is live.
     */
    void drainMatricesToHost();

    /**
     * @brief Copy every state matrix host -> device, free the mirrors and re-synchronize the halos.
     * Each restored matrix synchronises its own halos, because the host copy carries only the owned
     * region.
     */
    void restoreMatricesFromHost();

    /**
     * @name Benchmark bookkeeping
     * The timestamps live in the Dispatcher, recorded into the execution plan itself; the Solver
     * owns only the timestamp-pair index to kernel-label mapping and the sampling cadence.
     *
     * The two slot ranges are independent because plan kernels are captured once and keep their
     * slots for the plan's lifetime, while kernels launched outside it (the output path's halo
     * gather, the FFT) are eager and re-labelled every time they run.
     * @{
     */

    static constexpr size_t kPlanSlotPairs = 2048; ///< Pairs [0, kPlanSlotPairs) belong to the plan; pairs from kPlanSlotPairs up are eager.
    std::vector<std::string> bench_plan_labels_;  ///< frozen at plan record time
    std::vector<std::string> bench_extra_labels_; ///< refilled every step

    size_t bench_plan_idx_ = 0;  ///< cursor into the plan range; reset at the start of every step
    size_t bench_extra_idx_ = 0; ///< cursor into the eager range; reset at the start of every step

    size_t bench_plan_pairs_ = 0; ///< Pairs captured by the last plan recording; a replayed step invokes no sink.

    size_t bench_since_read_ = 0; ///< Steps since the last timestamp readback (see --benchmark every).

    std::vector<double> bench_us_; ///< Scratch for resolveTimestampPairs, reused to keep the readback allocation-free.

    /**
     * @brief Open a timing pair for the kernel launch that follows, labelling it @p name.
     * Plan launches take slot pairs from the bottom of the timestamp array and eager (out-of-plan)
     * launches from kPlanSlotPairs upwards, so the two ranges never collide. Each start records the
     * even timestamp of its pair and benchStop() records the odd one, incrementing the shared cursor.
     * @param[in] name [const std::string&] The label the timing is reported under; launches sharing a label are summed per
     * step, so a kernel launched once per subgrid reports one number.
     * @note No-op when benchmarking is inactive or the slot range is exhausted.
     */
    void benchStart( const std::string& name );

    /**
     * @brief Closes the range benchStart() opened and advances the cursor for the next launch.
     * @note No-op when the pair index is past the timestamp capacity, which benchStart() also checks,
     * so a step that overflows silently stops timing instead of wrapping.
     */
    void benchStop();

    /**
     * @brief Drain the recorded timestamp pairs into TimeIt and clear the sink.
     * Called at the end of iterate(). The eager range is drained every step; the plan range only
     * every `--benchmark every` steps, because the readback needs a device sync.
     *
     * Eager launches happen on output steps only and are re-labelled each time, so they are drained
     * on the step they occur or their slots would be stale. The plan's timestamps are overwritten by
     * every replay and reading them needs a device sync, so the readback cadence is the sampling rate.
     * The counter advances by simulated steps, not calls, because a batched iterate() advances
     * batch_steps_ steps and counting calls would make `--benchmark every` wait that many times too
     * long.
     */
    void benchFlush();

    /**
     * @brief Bench sink entry point: opens a range around a launch.
     * @param[in] name [const std::string&] The kernel label.
     */
    void begin( const std::string& name ) override;

    /**
     * @brief Bench sink exit point: closes the range.
     */
    void end() override;
    /**
     * @}
     */

    std::map<std::string, std::vector<Type::real>> cache_map_scalar; ///< Time series of scalar observables, one column per name; every column stays the same length.

    /**
     * @brief Builds the dispatcher, FFT and RNG handles and selects the execution strategy.
     * The strategy is resolved in the body rather than the initializer list because it needs
     * dispatcher_, which the list has already constructed. An unsupported mode is rejected here as
     * well as in the factory, so a directly constructed solver cannot run a mode it cannot honour.
     * @param[in,out] system [PHOENIX::SystemParameters&] The run's parameters; the Solver stores a reference. Matrix allocation happens
     * later, in initialize().
     */
    Solver( PHOENIX::SystemParameters& system );

    /**
     * @brief Non-copyable: owns GPU resources (dispatcher, matrices).
     */
    Solver( const Solver& ) = delete;
    /**
     * @brief Non-copyable: owns GPU resources (dispatcher, matrices).
     * @return [Solver&] `*this`; deleted.
     */
    Solver& operator=( const Solver& ) = delete;

    /**
     * @brief Bring the solver up: autotune, derive the geometry, allocate and fill the matrices,
     * write the initial output, prewarm the JIT.
     * The scheme-aware timestep (resolveSchemeTimestep()) is settled first, before anything reads dt.
     * The order is load-bearing: autotuning may change the block size and subgrid layout, so it
     * runs before the geometry derivation; the JIT prewarm runs last because the geometry it
     * bakes only exists once the matrices are built.
     *
     * The execution mode is captured before the tuning section because the fused tuner may resolve
     * `auto` and update it, in which case the constructor's strategy is replaced. The FFT cadence
     * markers are per-Solver and seeded here so a relaunched GUI cannot inherit a previous run's.
     * The refined levels of the refinement zones (initializeZoneLevels()) are created right after the base matrices.
     * The halo must cover k_max stages times the stencil radius, since stage s is launched on
     * (halo - s*r) rings; rejecting the pair up front beats a throw mid-plan. Bandwidth is measured
     * after tuning so it runs at the block size the solver will use, and also when only the isolated
     * kernel benchmark is on, which deliberately leaves benchmark.enabled unset.
     * @throws std::runtime_error When the scheme's halo_size is smaller than its k_max.
     */
    void initialize();

    /**
     * @brief Evaluates the envelopes on the host and uploads them into the device matrices.
     * The RK buffer is seeded here only for a static halo, because that case skips the per-step
     * plan-head ghost exchange and the ring would otherwise hold uninitialised memory. For every
     * other boundary the plan head refills the ring from the buffer's last intermediate, which is
     * the long-standing behaviour; seeding it here as well would change the first step's ghost
     * sample and therefore an absorber run's results.
     */
    void initializeMatricesFromSystem();

    /**
     * @brief Allocate a declared matrix on demand (live envelope edit / replay).
     * The envelope binding list is rebuilt because it caches device addresses, and the plan is marked
     * dirty because it bound the old, absent storage.
     * @param[in] name [const std::string&] The declared matrix name.
     * @param[in] groups [int] Desired group count (<=0 uses the declared count).
     * @return [bool] false when the container declined to allocate.
     * @note A no-op when the matrix already exists with at least @p groups groups. Must be called
     * with the solver parked; marks the plan dirty so the kernels re-emit.
     */
    bool ensureMatrix( const std::string& name, int groups = 0 );

    /**
     * @brief Re-evaluate the system guards and materialize any matrix a flip just activated.
     * The order is load-bearing. Envelopes are re-evaluated on a guard flip as well as on a fresh
     * allocation, because storage allocated at start-up with zero groups becomes populated only when
     * its feature is switched on; that is what makes a mid-run envelope addition reach the device on
     * the headless timeline path, where no GUI editor uploads it. A state component that materialized
     * during this call is then seeded from its declared `& init` layers, exactly as at start-up, so a
     * reservoir is filled rather than left at zero. A regen field that only just appeared is zeroed,
     * since nothing has generated its first sample yet. When the FFT is scheduled, its spectrum and mask
     * buffers are allocated here too, so enabling the FFT at runtime makes its matrices selectable. Finally the kernels are re-emitted with the
     * new guard defines and the plan is marked dirty.
     * @return [bool] true when a guard value or the allocation set changed.
     * @note Materializing reallocates device storage, so this must be called with the solver
     * parked. A no-op when nothing changed.
     */
    bool refreshGuardsAndReconcile();

    /**
     * @brief Expands the subgrid halo copy list and uploads it as the int32 halo map.
     * The copy list is four ints per copied element, built by the geometry helper so the autotuner
     * can rebuild it per candidate layout. The span form describes it readably; this expansion is
     * the form the device kernel consumes. The host copy is kept because its size drives the launch
     * geometry.
     * @param[in] level [int] Refinement level whose container receives the map and whose geometry builds it; 0 is the base grid.
     */
    void initializeHaloMap( int level = 0 );

    /**
     * @brief Writes the selected matrix slots over an optional sub-window, prefix and suffix.
     * A slot is written under its resolved output_name (the declared `& file_name`, else the matrix
     * name) when System::selectedForRuntimeOutput matches it by name, on-disk alias, glob, `all` or
     * the `& output` flag, with `not <pattern>` exclusions; a guard-gated slot is skipped while its
     * guard is off. Format and precision fall back from the per-output rule to the legacy block to
     * the run-global settings. The window is gathered on the device into a compact buffer and only
     * that is downloaded, so a subsampled history window never pays for a full-grid host copy; the
     * compact buffer is then queued as a full w x h matrix with increment 1. Every spectrum is stored
     * shifted, DC centred, which is what the FFT-space header describes and every display shows, while
     * the in-memory tagged buffer stays in native FFT order for applyFFTFilter and the GUI blit.
     * @param[in] start_x [const Type::uint32] First column written.
     * @param[in] end_x [const Type::uint32] One past the last column written.
     * @param[in] start_y [const Type::uint32] First row written.
     * @param[in] end_y [const Type::uint32] One past the last row written.
     * @param[in] increment_x [const Type::uint32] Column stride of the window; 0 is treated as 1.
     * @param[in] increment_y [const Type::uint32] Row stride of the window; 0 is treated as 1.
     * @param[in] suffix [const std::string&] Appended to each file name.
     * @param[in] prefix [const std::string&] Prepended to each file name.
     * @param[in] keys [const std::vector<std::string>*] Selection override; nullptr uses the run's runtime output keys.
     * @param[in] rule [const OutputRule*] Per-output rule supplying format, precision and cadence overrides; nullptr uses the run-global settings.
     * @note The text header's `LX`/`LY` are the extent of the written window between its first and last sample, `(samples - 1) * spacing`, the same convention as the initial matrices (`L = (N - 1) dx`).
     * @note A run with refinement zones also writes the zone patch file of every written state matrix (queueZonePatches()), but only for a window
     * that covers the whole grid with strides of 1; a sub-window or subsampled output writes no patches.
     * @warning getFullMatrix(true) gathers through the shared static full-grid staging buffer, so two
     * matrices must never be gathered concurrently. Output is deliberately single-threaded here;
     * parallelising it would need one staging buffer per worker.
     */
    void outputMatrices( const Type::uint32 start_x, const Type::uint32 end_x, const Type::uint32 start_y, const Type::uint32 end_y, const Type::uint32 increment_x, const Type::uint32 increment_y, const std::string& suffix = "", const std::string& prefix = "", const std::vector<std::string>* keys = nullptr, const OutputRule* rule = nullptr );

    /**
     * @brief Writes one periodic snapshot over the whole grid, gated by the interval channel.
     * @note The `_<t>` suffix keeps successive snapshots apart.
     */
    void outputIntervalMatrices();

    /**
     * @brief Write the initial-state, pump, pulse and potential matrices, once, from initialize().
     * State components are written from their initial-condition host vector rather than from device
     * storage, so the dump reflects the declared `& init` layers. An input matrix is skipped when its
     * only init layer is a constant, and an input envelope matrix is written per group with the
     * envelope's oscillator header when it has one. A run with refinement zones writes the zone patch file of
     * every state component next to its `initial_<name>` file (queueZonePatches()). Formats fall back from the per-output rule to the
     * legacy block to the run-global settings, and the slot count is reported so an empty selection is
     * visible.
     */
    void outputInitialMatrices();

    /**
     * @brief Write the scalar time-series cache as a single table; call from finalize().
     * @note Writes and closes the `scalar` file on every call; the caller only reaches this from
     * finalize().
     */
    void cacheToFiles();

    /**
     * @brief Push t, dt, t_max and the temporal envelope amplitudes to the device for the next step.
     * These are named runtime parameters in DeviceArguments, vector-loaded rather than baked, so
     * updating them needs no plan re-record. `t` is the step-start time (iterate() advances it only
     * after step()); the amplitudes are uploaded at both t and t+dt because the RK stages evaluate in
     * between, interpolated with the stage abscissa `w`.
     *
     * The parameters are created on the first call, with a vector type chosen from the run's
     * precision ceiling. The amplitude buffers are allocated to kMaxBatchSteps slices and never
     * resized, because a reallocation would invalidate the addresses the recorded plan bound; only
     * the first batch_steps_ slices of each call are written. A live envelope edit that changes a
     * slot's group count sets parameters_are_dirty, since the emitted `n_<slot>` scalar changes with it.
     * The base level's amplitudes (`TemporalAmplitude::levels[0]`) are sampled at the batch's steps; a refined
     * level `l` has `batch_steps_ * 4^l` slices (`kMaxBatchSteps * 4^l` allocated), slice `s` holding the amplitudes at `t + s * dt_l` and `t + (s + 1) * dt_l`,
     * `dt_l = dt / 4^l`, so the substep `j` of the folded superstep `b` binds slice `b * 4^l + j`. Every level is filled on the host for all its slices and uploaded
     * once per kind (`amp`, `amp_next`) by uploadTemporalSlices(), not once per slice.
     */
    void updateKernelTime();

    /**
     * @brief Evaluates one level's temporal amplitudes for all its slices and uploads them in bulk.
     * Slice `s` receives the amplitudes at `t + s * @p dt_slice` (`amp`) and at `t + s * @p dt_slice + @p dt_slice` (`amp_next`),
     * `t` being `system.p.t`. The values of all slices are staged on the host and written with one upload per kind;
     * a kind whose values equal the ones already on the device (a slot with constant time dependence) is not uploaded again.
     * @param[in,out] ta [TemporalAmplitude&] Slot whose envelope is evaluated and whose scratch vectors are used.
     * @param[in,out] slices [TemporalAmplitude::Slices&] Level buffers; must already hold at least `@p count * ta.group_count` elements.
     * @param[in] count [size_t] Number of slices: the batch length on the base, the batch length times `4^l` on level `l`.
     * @param[in] dt_slice [Type::real] Time between consecutive slices: the base step or the level's step.
     * @note Leaves `ta.envelope->temporal_envelope` at the last evaluated time, as the per-slice evaluation did.
     */
    void uploadTemporalSlices( TemporalAmplitude& ta, TemporalAmplitude::Slices& slices, std::size_t count, Type::real dt_slice );

    /**
     * @brief End-of-run tear-down: wait for pending async I/O, write the final matrices and flush
     * the scalar cache.
     * Both waitForCompletion() calls are load-bearing. The first drains the asynchronous output
     * queued during the run before the final dump is enqueued; the second makes that dump final, so
     * a write failure surfaces to the caller instead of after finalize() has returned. An adaptive
     * run also reports its rejected-step count.
     */
    void finalize();

    /**
     * @brief Forward-FFT the wavefunctions into the fft matrices, optionally apply the k-space mask,
     * and transform back.
     * The forward transform runs unconditionally, even with apply_mask false, because the fft
     * scratch buffers are also the GUI's k-space display. The mask kernel is a DSL kernel keyed on
     * KernelRuntime::Family::FftMask, launched per component with the component name in its label.
     * A component without a mask, or whose named mask has an empty envelope, is left untouched in
     * real space: its forward transform was display-only, so no inverse runs for it.
     * @param[in] apply_mask [bool] false performs the visualization transform only and leaves the
     * wavefunctions untouched.
     * @note The forward transform always runs: the fft matrices are also the GUI's k-space display.
     * With refinement zones the filter acts on the base composite only (the level atlases are local and not periodic); the change it made
     * to every masked component is then added to the refined levels (LevelTransfer::snapshotBase(), LevelTransfer::propagateBaseChange()).
     * Spectral content above the base Nyquist frequency inside a zone is not filtered.
     */
    void applyFFTFilter( bool apply_mask = true );

    /**
     * @brief Appends one tick of time, per-component extrema and envelope amplitudes to the cache.
     * A column can first appear mid-run, when a live guard flip allocates a state component or a
     * pump arrives, so the tick loop backfills the missing earlier ticks with NaN. That keeps every
     * column the same length, which cacheToFiles() relies on when it writes rows. Series are named
     * `<component>_min`/`_max` and `<slot>_time_<g>_real`/`_imag`, driven by the declared state list
     * and the envelope registry rather than by hard-coded component names.
     * @note Involves device reductions, so it runs on the output cadence rather than every step.
     */
    void cacheValues();

    /**
     * @brief Writes a full history snapshot when the run's history output gate is open.
     * The write cadence itself belongs to the session, which calls this on the `history` channel;
     * this only applies the start/end time gate and hands the configured window, increment and key
     * selection to outputMatrices(). The `_<t>` suffix keeps successive snapshots apart.
     */
    void cacheMatrices();

    /**
     * @brief Copy the display set and the FFT display mirrors device -> host for the GUI.
     * Only matrices allocated with display persistence keep a host mirror, so compute-only scratch
     * is skipped rather than mirrored and discarded. A tagged slot (FFT spectrum or mask) is a
     * full-grid buffer and is gathered first; an envelope matrix holds one full grid per temporal
     * group, so it goes through syncDisplayAggregate() instead of a plain device-to-host copy, which
     * would refresh group 0 only.
     */
    void syncDisplayMatrices();

    /**
     * @brief Copies the state atlases of every refined level device -> host for the GUI, replacing the previous copy.
     * Whole atlases are copied (rings and unused cells included, `[row, column]`, no halo); the caller picks the block cores with
     * zoneHierarchy(). One copy per state component and level, so it is called only while a view shows the refined levels.
     * @param[in] serial [std::size_t] Display mirror serial the base mirrors get with this refresh; levelDisplayData() hands the copy out only for that serial, so a copy older than the base mirror is never shown.
     * @note Called from the solver thread under the display lock, right after syncDisplayMatrices(); no-op without refined levels.
     */
    void syncLevelDisplay( std::size_t serial );

    /**
     * @brief The zone hierarchy of the running refined levels.
     * @return [const Zones::PatchHierarchy*] Atlas layout of every level (immutable while the run lives), or nullptr without refined levels.
     */
    const Zones::PatchHierarchy* zoneHierarchy() const { return level_transfer_ ? &level_transfer_->hierarchy() : nullptr; }

    /**
     * @brief Host copy of one refined level's atlas of a state component, as left by the last syncLevelDisplay().
     * @param[in] level [int] Refinement level `>= 1`.
     * @param[in] name [const std::string&] Declared state matrix name (`psi_plus`).
     * @param[in] serial [std::size_t] Display mirror serial of the base mirrors the caller reads (SolverThreadState::display_mirror_serial, read under the display lock).
     * @return [const Type::host_vector<Type::complex>*] The atlas (`width * height` cells of `zoneHierarchy()->levels()[level]`), or nullptr when
     * the level or component has no copy yet or the copy belongs to another refresh than @p serial. Read it under the display lock.
     */
    const Type::host_vector<Type::complex>* levelDisplayData( int level, const std::string& name, std::size_t serial ) const;

    /**
     * @brief Renormalize wavefunction and reservoir to the target norm, for imaginary-time
     * propagation, which is not norm-preserving.
     * The annotation on the state component decides participation. A sum below 1e-10 is treated as
     * 1.0 so a still-empty component keeps a finite scale instead of dividing by zero.
     */
    void normalizeImaginaryTimePropagation();

    /**
     * @brief Scales dt from the embedded error estimate and reports whether the step is accepted.
     * The error is the relative RMS `err = sqrt(sum |e|^2 / sum |psi|^2)`, with the squared sums
     * taken over every non-excluded state component and read back from the reductions the
     * adaptive plan recorded (Dispatcher::fetchErrorNorms); a non-positive or NaN denominator becomes 1.
     * The step is accepted when `err <= tolerance`, and dt is scaled by
     * `0.9 * (tolerance / err)^power`, with the factor clamped to [0.2, 5] and the result to
     * [dt_min, dt_max]. When the step is rejected the new dt is pushed to the device before returning,
     * because the retry runs without an iterate(); an accepted step leaves the upload to the next iterate().
     *
     * A non-finite error means the step diverged: it is treated as a maximal error with the
     * smallest factor (0.2), rejected, and reported once with a warning. A step attempted at the dt
     * floor is always accepted, with one warning, because rejecting it would repeat the same dt and
     * error forever.
     * @param[in] power [const Type::real] The error-scaling exponent, 1/(q + 1) with q the embedded
     * (lower) order unless the scheme overrides it.
     * @param[in] use_discrete_update_steps [bool] Accepted for the documented intent; not read today.
     * @return [bool] true when the step may be committed; false asks the caller to retry with the new dt.
     */
    bool adaptTimeStep( const Type::real power, bool use_discrete_update_steps = true );

    /**
     * @brief Derive the launch geometry for an execution range from system.block_size.
     * @param[in] N_c [const Type::uint32] Number of columns in the execution range.
     * @param[in] N_r [const Type::uint32] Number of rows; 1 for a linear range.
     * @return [LaunchShape] The launch shape ({block, grid}).
     */
    LaunchShape getLaunchParameters( const Type::uint32 N_c, const Type::uint32 N_r = 1 ) {
        return defaultLaunchShape( system.block_size, N_c, N_r );
    }

   public:
    /**
     * @brief Advances the state by one step, retrying the adaptive path until the step is accepted.
     * Dispatches the generated `StepPlan` through the Dispatcher's step verbs inside a
     * solverSequence content lambda and contains no physics of its own. A fixed step records a whole
     * superstep (recordSuperstep()): the base level once, then every refined level `4^l` times. Every stage index a plan
     * dispatches must be covered by the k_max_/halo_size_ the iterator declares, or currentHaloFor()
     * throws.
     *
     * The plan is dispatched inside the solverSequence content lambda, which runs only while the
     * sequence records. On replay the recorded graph runs instead, so no per-iteration plan work or
     * strategy dispatch happens. The adaptive attempt records the stages, the embedded error and the
     * two error reductions as one plan; the loop replays it and copies the candidate over the current
     * state (Dispatcher::commitCandidate) only when adaptTimeStep() accepts the step. A rejected
     * attempt leaves the current state untouched, because the stages write only the step buffer.
     * Each attempt stores the dt it runs with in step_dt_, which iterate() advances `t` by.
     * A run with adaptive stepping on always replays the adaptive plan, so a step forced to the current
     * `dt` (an exact output boundary) needs no re-record: it takes one attempt and commits it without
     * the accept test, leaving `dt` untouched.
     * @param[in] variable_time_step [bool] true when the caller wants the adaptive path (error estimate and
     * adaptTimeStep retry loop); false forces one fixed-`dt` step. Fixed-step schemes ignore it.
     */
    virtual void step( bool variable_time_step );

    /**
     * @brief Whether `step()` executes the recorded plan's folded batch steps.
     * @return [bool] `true` when step() runs the plan's folded batch steps.
     * @note A scheme whose step() runs one step per call regardless of the recorded batch must return
     * false, or `t` would advance batch_steps_ * dt per dt of state. step() must therefore execute its
     * content through Dispatcher::solverSequence, which repeats it for every folded step.
     */
    virtual bool batchesFixedSteps() const { return true; }

    /**
     * @brief Releases the process-wide staging buffers while the backend device is still alive.
     * Order matters. Members are destroyed after this body runs, and dispatcher_ is declared first
     * so it dies last, but the static staging cache belongs to no member and would otherwise be
     * freed after the allocator it came from.
     * @note Not defaulted: the shared full-grid staging buffers live in a static cache that would
     * otherwise be destroyed at program exit, after the dispatcher has taken the device.
     */
    virtual ~Solver();

    /**
     * @brief Run one simulation step: dt schedule, noise, time push, step(), time advance,
     * imaginary-time normalization, FFT cadence, benchmark drain.
     * The dt schedule is consumed first, then the step is folded into the recorded plan, whose
     * length comes from computeBatchSteps() and forces a re-record when it changes. Time scalars,
     * envelope motion and chain slots are refreshed before the step. `system.p.t` holds the
     * step-start time while step() runs, so every kernel's `t` scalar (synced at replay) is the
     * step start and a stage body reads its stage time `t + w * dt`; afterwards `t` advances by
     * `step_dt_` per folded step, i.e. by the dt of the accepted attempt on an adaptive run. The
     * state generation counter is bumped after the step so host-mirror readers share one download per
     * batch. The FFT cadence is evaluated after advancing t, and a `once` cadence latches itself off.
     * @param[in] force_fixed_time_step [bool] Suppresses the adaptive path for this step even on an adaptive
     * scheme, where a step must land on an exact time.
     * @return [bool] false when t has reached t_max and the run is over; true while it should continue.
     */
    bool iterate( bool force_fixed_time_step = false);

    /**
     * @brief Where a run's state stopped being finite.
     */
    struct Divergence {
        bool         diverged = false;     ///< True once a check found a non-finite state component.
        double       t = 0.0;              ///< Simulation time of the check that found it, in ps.
        double       last_finite_t = 0.0;  ///< Simulation time of the last check that passed, in ps.
        Type::uint32 iteration = 0;        ///< Iteration of the check that found it.
    };

    /**
     * @brief Guards the run against divergence and keeps dt inside the nonlinear stability bound.
     * Call it from the solver thread on the `stability` channel's ticks and once at the end
     * of the run. It never runs per iteration; with `--process stability never` a run is checked only
     * by initializeStability() and the final call. The finiteness test is a device reduction of every
     * state component (DeviceMatrix::norm()), so a tick costs a few launches and one small readback,
     * not a download of the state. When the system declares `stability_omega`, the expression is
     * evaluated over the host mirrors (block maxima of the magnitudes, reduced to about
     * kStabilityEvalCells cells) and limitTimestep() applies the result; that needs the downloads, so it runs
     * on a tick only while the default dt may still be tightened (`do_overwrite_dt`), and for an explicit dt
     * only in the end-of-run call, which merely warns. An
     * expression that names no matrix is constant and was applied once by initializeStability(). A dt
     * the user gave is never changed, only warned about.
     * @param[in] end_of_run [bool] true for the call after the last step, which also evaluates `stability_omega` for an explicit dt.
     * @return [bool] false when a state component is not finite; divergence() then says when.
     * @note Does nothing for a run without a state (before initialize()).
     */
    bool checkStability( bool end_of_run = false );

    /**
     * @brief The divergence recorded by checkStability().
     * @return [const Divergence&] The record; `diverged` is false for a healthy run.
     */
    const Divergence& divergence() const { return divergence_; }

    /**
     * @brief The step to suggest after a divergence.
     * @return [double] The smaller of half the current dt and the stable step for the largest
     * frequency seen so far (kinetic plus nonlinear), in ps.
     */
    double suggestedTimestep() const;

    /**
     * @brief Re-evaluates every active `& regen` matrix before a step.
     * Regeneration is deliberately outside the recorded plan. The field list is resolved, so the
     * declared name is irrelevant. Noise is generated on the whole grid and then scattered into the
     * per-subgrid buffers: full-grid generation keeps correlated noise continuous across subgrid
     * boundaries, and the scatter gives each subgrid its share. Halos are then synchronised from the
     * neighbours exactly like the wavefunction. Each field's amplitude is its `scale <param>`
     * (1.0 without one) times sqrt(dt).
     * @note Stays outside the recorded execution plan so the kernels read the freshly regenerated
     * buffer; a slot whose guard is inactive is skipped entirely.
     */
    void regenerateRegenMatrices();

    /**
     * @brief Registered scheme name.
     * @return [std::string] the iterator's registered name, i.e. the --solver scheme key.
     */
    std::string name() const {
        return name_;
    }
    /**
     * @brief Scheme description.
     * @return [std::string] the human-readable description shown at startup and in --help.
     */
    std::string description() const {
        return description_;
    }
    /**
     * @brief Pre-rendered Butcher tableau.
     * @return [std::string] the scheme's Butcher tableau, pre-rendered for the startup banner.
     */
    std::string butcher_tableau_string() const {
        return butcher_tableau_;
    }
    /**
     * @brief Highest K stage used.
     * @return [uint32_t] the highest K stage this scheme uses; sizes the K stage matrices.
     */
    uint32_t maximum_k_used() const {
        return k_max_;
    }
    /**
     * @brief Halo ring count.
     * @return [uint32_t] the number of halo rings this scheme needs; sizes the halo map.
     */
    uint32_t halo_size() const {
        return halo_size_;
    }
    /**
     * @brief Fixed-step plan.
     * @return [const StepPlan&] the generated fixed-step plan; the launch-shape tuner times it.
     */
    const StepPlan& fixedStepPlan() const {
        return fixed_plan_;
    }

   protected:
    bool is_adaptive_{ false }; ///< If true, the solver .iterate() function provides adaptive time stepping.
    bool recorded_adaptive_{ false }; ///< Whether the recorded plan holds the adaptive sequence rather than the fixed one; step() re-records when the requested mode differs.
    std::string name_;            ///< --solver scheme key, set by the concrete iterator's constructor
    std::string description_;     ///< human-readable scheme description
    std::string butcher_tableau_; ///< pre-rendered tableau for the startup banner

    RKTableau tableau_; ///< The single numeric source of truth for the scheme's coefficients.

    StepPlan fixed_plan_; ///< The generated stage sequences, built once from the scheme's `SchemeSpec`. `fixed_plan_` is the fixed-step sequence, `adaptive_plan_` the embedded error-estimate one.
    StepPlan adaptive_plan_; ///< The embedded error-estimate stage sequence used on the adaptive path.

    std::unique_ptr<ExecutionStrategy> execution_strategy_; ///< How the generated plans are executed per subgrid. @note Installed once from `system.execution_mode`; step() hands the selected plan to it inside the solverSequence content lambda, so it runs while the plan records and never on replay.

    Type::real adaptive_power_{ 1.0 }; ///< The adaptive dt-scaling exponent: the scheme's explicit value, else 1/(embedded_order + 1). Unused when fixed.

    static constexpr double kStabilitySafety = 0.85; ///< Fraction of the imaginary-axis stability limit used for the default dt and dt_max.
    static constexpr std::size_t kStabilityEvalCells = 32 * 32; ///< Cell budget of one `stability_omega` evaluation; larger grids are reduced to block maxima.

    std::optional<Type::real> kinetic_omega_; ///< SystemParameters::kineticOmegaMax() as resolved by resolveSchemeTimestep(); empty when the system declares none.
    Analysis::ObservableExpr stability_expr_; ///< Parsed `stability_omega` expression of the active system; invalid when none is declared.
    double stability_warned_omega_ = 0.0; ///< Effective omega at the last explicit-dt stability warning, so a repeat needs a clearly larger one.
    double nonlinear_omega_ = 0.0; ///< Largest nonlinear omega limitTimestep() has been given; the bound only ever tightens.
    bool stability_constant_ = false; ///< True when `stability_omega` names no matrix, so one evaluation settles it.
    std::optional<Type::real> dt_before_nonlinear_; ///< The default dt before the nonlinear term first lowered it; reported once by finalize().
    Divergence divergence_; ///< Result of checkStability().
    double last_finite_t_ = 0.0; ///< Simulation time of the last passed finiteness check.

    /**
     * @brief Evaluates the system's `stability_omega` over the current state.
     * The expression is reduced to its largest magnitude by Analysis::reduceExpression() over the
     * matrices it names; a matrix that is inactive reads as zero. A grid above kStabilityEvalCells is
     * first reduced to the block maxima of each matrix's magnitude, so a narrow peak still counts; the
     * expression is meant to be monotone in those magnitudes.
     * @param[in] from_initial [bool] true to read the host initial conditions of the state components
     * (no device access, valid before the first step) instead of downloading the current state; other
     * matrices then read as zero.
     * @return [double] Largest nonlinear angular frequency in 1/ps; 0 when none is declared.
     * @throws std::runtime_error when the declared expression does not parse.
     */
    double evaluateNonlinearOmega( bool from_initial );

    /**
     * @brief Parses the system's `stability_omega` and applies it to the initial state.
     * Run once at the end of initialize(), when the state and envelopes are in place: the first
     * evaluation reads the host initial conditions and feeds limitTimestep() before any step is taken,
     * without touching the device.
     * @throws std::runtime_error when the declared expression does not parse.
     */
    void initializeStability();

    /**
     * @brief Bounds dt and dt_max by the stability limit for omega_kin + omega_nl.
     * `dt_max` (unless `--solver ... max` was given) and a default dt (`do_overwrite_dt`) become at most
     * `0.85 * y_lim / (omega_kin + omega_nl)`; an explicit dt is kept and drawn a warning that names
     * the stable step. The bound only tightens: a dt already below it stays. The kinetic call
     * (`announce`) logs the change at info level at once; a nonlinear tightening is silent and
     * finalize() reports the net change once.
     * @param[in] omega_nl [double] Nonlinear angular frequency in 1/ps; 0 for the kinetic term alone.
     * @param[in] announce [bool] true to log a lowered default dt immediately.
     * @note Does nothing for a scheme without a tableau (SSFM) or when the total frequency is unknown.
     */
    void limitTimestep( double omega_nl, bool announce = false );

    /**
     * @brief Makes the default dt and the adaptive dt ceiling respect the scheme's stability limit.
     * The kinetic term has eigenfrequencies up to omega_max (SystemParameters::kineticOmegaMax()) on
     * the imaginary axis, so a step is stable for dt * omega_max below the tableau's
     * imaginaryStabilityLimit() y_lim. Unless `--solver ... max` was given, dt_max becomes the
     * smaller of itself and 0.85 * y_lim / omega_max. When dt was not given (`do_overwrite_dt`), dt
     * is the smaller of the magic step and that bound, `base_dt` and any dt-schedule entry equal to
     * the previous `base_dt` follow, and the change is logged at info level. An explicit dt is kept
     * and only warned about when it exceeds y_lim / omega_max.
     * @note Does nothing for a scheme without a tableau (SSFM). When the system declares no kinetic
     * prefactor and no `stability_omega` the magic step stays and a debug line says so. Stores the
     * kinetic frequency for limitTimestep(). Call once, before the first step.
     */
    void resolveSchemeTimestep();

    /**
     * @brief Installs a scheme's tableau and builds both of its step plans eagerly.
     * @param[in] spec [const SchemeSpec&] The tableau, adaptivity flag, power and stage plan spec.
     * @note Stores the tableau, generates both step plans and pre-renders the startup banner.
     */
    void configureScheme( const SchemeSpec& spec );

    uint32_t k_max_{ 0 }; ///< The maximum order of the solver, i.e. the highest K stage it dispatches.

    uint32_t halo_size_{ 0 }; ///< How many halo rings the subgrids carry. @warning MUST cover every stage index the iterator dispatches, since each K stage consumes one ring; currentHaloFor() throws at dispatch time otherwise.

    int dt_schedule_index_{ 0 }; ///< Monotonically advancing cursor into system.dt_schedule; never resets within a run.

    std::uint64_t batch_plan_changes_ = 0;  ///< Times the batch length changed, each re-recording the plan; reported by finalize().
    std::uint64_t forced_single_steps_ = 0; ///< Iterations forced to a single shortened step to land on an exact event; reported by finalize().
};

/**
 * @brief Re-evaluate every envelope (initial state and reservoir, pump, pulse, potential, FFT mask)
 * from the current SystemParameters into its device matrix.
 *
 * Does not touch the wavefunction, the reservoir state or any RK/FFT scratch matrix: those are
 * state, not inputs.
 * @param[in,out] solver [Solver&] Solver whose envelopes are re-evaluated into its device matrices.
 * @note A slot with no data still produces a diagnostic when an `fft mask` names it, since the
 * filter will silently pass everything through. A device-compute slot carrying a file-loaded term
 * cannot be generated and is warned about before falling back to the cached path.
 */
void reinitializeEnvelopeMatrices( Solver& solver );

}
