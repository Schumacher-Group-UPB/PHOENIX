#pragma once

/**
 * @file solver.hpp
 * @brief The Solver: owner of the device state and driver of the time stepping.
 *
 * HOST-COMPILER SAFE. The device state lives in backend-neutral DeviceMatrices
 * and the time stepping drives the backend-neutral Dispatcher's step verbs, so
 * nothing here pulls in a CUDA or Vulkan header — a Vulkan-only build compiles
 * this with the host compiler. Code that needs Solver data without even naming
 * the Solver type goes through include/solver/solver_access.hpp.
 */

#include <iostream>
#include <map>
#include <functional>
#include <atomic>
#include <chrono>
#include <memory>
#include "core/types.hpp"
#include "solver/device_matrix.hpp"
#include "system/system_parameters.hpp"
#include "system/filehandler.hpp"
#include "solver/matrix_container.cuh"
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
 * @brief GPU Solver class providing the interface for the GPU solver.
 *
 * Holds the matrices, the backend Dispatcher and the FFT/RNG facilities, and
 * drives whichever time-stepping scheme was selected with --solver. The
 * schemes themselves live in source/solver/iterator/ and register themselves
 * via REGISTER_SOLVER: fixed-step and embedded adaptive Runge-Kutta variants, a
 * Newton stepper, and the Split-Step Fourier Method. The Solver itself contains
 * no physics: the iterators drive the Dispatcher's step verbs, which launch the
 * JIT-compiled DSL kernels.
 *
 * @par Threading
 * The Solver runs on the solver thread. The GUI may only touch it inside a
 * ScopedSolverPause; the members that say so below are the ones where violating
 * that corrupts state rather than merely racing on a readout.
 *
 * @par Subclassing
 * A concrete iterator derives from Solver, sets name_/description_/
 * k_max_/halo_size_ in its constructor and installs its tableau + SchemeSpec
 * via configureScheme(); the base step() then executes the generated plan. Only
 * a non-tableau scheme (SSFM) overrides step().
 */
class Solver : public PHOENIX::Bench::Sink {
   public:
    /** The run's parameter set; a reference so it need not be threaded through every call. */
    PHOENIX::SystemParameters& system;
    /** The output writer; a reference for the same reason (it is system.filehandler). */
    PHOENIX::FileHandler& filehandler;

    /**
     * Backend execution-plan dispatcher. Owns the plan state and the RK step
     * verbs; constructed by the Solver constructor via makeDispatcher().
     *
     * DECLARED FIRST among the device-owning members ON PURPOSE. Members are
     * destroyed in reverse declaration order, and the dispatcher owns the backend
     * device itself (on Vulkan: the VkDevice and the VMA allocator). Everything
     * below allocates FROM it — the matrices, the envelope amplitude buffers, the
     * FFT, the RNG — so all of them must be destroyed before it. With the
     * dispatcher declared later, buffers are released against an already-dead
     * allocator and VMA asserts ("Some allocations were not freed before
     * destruction of this memory block"). Do not move it.
     */
    std::unique_ptr<Dispatcher> dispatcher_;

    /**
     * @brief One declared temporal envelope slot's amplitude vectors.
     *
     * Bound by the RK/SSFM kernels as `<slot>_amp` (at t) and `<slot>_amp_next`
     * (at t+dt); both are refilled every step by updateKernelTime(). The DEVICE
     * element type follows the run's complex ceiling (Complex32/Complex64); the
     * host upload converts from the fp64 source of truth.
     *
     * One entry per declared temporal slot, built from the system document's
     * envelope registry. The built-in slot names (`pulse`, `pump`, `potential`)
     * keep their established binding names, so the emitted GP kernels are
     * unchanged.
     */
    struct TemporalAmplitude {
        /**
         * @brief Amplitudes for a whole BATCH of steps: one `group_count`-element
         * slice per folded step, slice `b` evaluated at `t + b*dt`.
         *
         * A recorded plan may contain K step-blocks; block `b` binds slice `b`,
         * so K steps run under one submission without re-uploading between them.
         * Sized for the full kMaxBatchSteps capacity; only the first batch_steps_
         * slices are filled/consumed.
         */
        PHOENIX::TaggedDeviceBuffer amp;      ///< amplitudes, batch-sliced
        PHOENIX::TaggedDeviceBuffer amp_next; ///< amplitudes at t + dt, batch-sliced
        std::size_t group_count = 0;          ///< elements per slice (envelope groups)
        std::string slot;                     ///< declared envelope slot name (binding key)
        Envelope* envelope = nullptr;         ///< resolved source (no per-step name lookup)
    };
    std::vector<TemporalAmplitude> dev_temporal_amplitudes; ///< one entry per declared temporal slot

    /**
     * @brief Per-subgrid padded-cell origin for the generated envelope helpers.
     *
     * Two int32 per subgrid: `{origin_row, origin_col}` = the subgrid's
     * top-left interior cell in full-grid coordinates. Bound as
     * `phx_env_origin` (2 elements, this subgrid's slice) so one compiled
     * envelope kernel serves every subgrid and graph replay stays correct.
     */
    PHOENIX::TaggedDeviceBuffer env_origin;

    /** @brief Build env_origin from the final subgrid geometry (once, in initialize). */
    void initializeEnvelopeOrigins();

    /**
     * @brief Adaptive-caching detector state (Auto slots only).
     *
     * Every device-computed (moving) layer is tracked. When its spatial motion
     * signature (offset/angle at the current `t`) is unchanged for
     * `Envelope::cache_after_steps` consecutive steps, the layer is marked
     * `forced_cached` and switched to a cached matrix read: the matrix is filled
     * once and the physics kernel is re-emitted without the inline compute.
     */
    struct EnvelopeMotionLayer {
        std::string last_sig;              ///< motion signature at the previous step
        int         stable_steps = 0;      ///< consecutive steps with an unchanged signature
        bool        forced_cached = false; ///< switched to the cached read
    };
    struct EnvelopeMotion {
        std::vector<EnvelopeMotionLayer> layers; ///< parallel to the envelope's layers
        int cache_after = 10;                    ///< threshold (from the envelope)
    };
    std::map<std::string, EnvelopeMotion> env_motion_;          ///< per declared slot
    std::map<std::string, std::vector<bool>> env_forced_cache_; ///< per slot/layer override

    /** @brief Run the per-step stationary-envelope detector (called from iterate). */
    void updateEnvelopeMotion();

    /** @brief Per-slot/per-layer forced-cached flags (empty when none). */
    const std::map<std::string, std::vector<bool>>& forcedCachedLayers() const { return env_forced_cache_; }

    /**
     * @brief True while any envelope still has an inline (moving) layer.
     *
     * The inline helper uses the batch-start `t`, so a batched plan steps the
     * spatial movement at batch granularity; batching falls back to one step
     * while this holds (and resumes once every layer is cached).
     */
    bool anyEnvelopeInline() const;

    /** @brief True while any slot is an ordered operator chain (host-evaluated
     *  once per step, so a batched plan would freeze it). */
    bool anyEnvelopeChain() const;

    /** @brief Re-evaluate every operator-chain slot at the current simulation
     *  time and upload it to its matrix. A no-op for ordinary slots. */
    void refreshChainEnvelopes();

    /**
     * @brief Fill a slot's CACHED layers into its device matrix on demand (the
     * adaptive switch and manual recompute). Honors forcedCachedLayers().
     */
    bool materializeEnvelopeMatrix( const std::string& slot_name );

    /**
     * @brief Build dev_temporal_amplitudes from the system's declared temporal
     *        slots.
     *
     * Called once from Solver::initialize(), before the first step.
     */
    void initializeTemporalAmplitudes();

    /**
     * @brief The amplitude buffer of a declared temporal slot.
     *
     * Used by the binding layer and the count scalars (n_pumps/n_pulses/
     * n_potentials and their general `n_<slot>` form).
     *
     * @param slot  the declared envelope slot name.
     * @return      the slot's amplitude buffer, or nullptr when the slot is not
     *              a temporal envelope.
     */
    const PHOENIX::TaggedDeviceBuffer* temporalAmplitude( const std::string& slot ) const;

    /**
     * @brief The number of amplitudes of a declared temporal slot.
     * @param slot  the declared envelope slot name.
     * @return      the amplitude count; 0 when the slot is not a temporal envelope.
     */
    std::size_t temporalAmplitudeCount( const std::string& slot ) const;

    /**
     * @brief Maximum number of fixed steps folded into one recorded plan (and so
     *        one GPU submission).
     *
     * Each folded step amortizes the driver's per-submission latency (~50-70 us
     * on both backends), which otherwise dominates steps whose kernels are only a
     * few microseconds. Bounded so re-records stay cheap and the per-slot
     * amplitude slice buffers stay small.
     */
    static constexpr int kMaxBatchSteps = 16;

    /** @brief Batch slice index the dispatcher is recording (0..batch_steps_-1). */
    int batch_index_ = 0;

    /** @brief Batch length the current plan was recorded with; slices filled. */
    int batch_steps_ = 1;

    /** @brief Caller-set output boundary (0 = none), so no sample is skipped. */
    double next_boundary_time_ = 0.0;

    /**
     * @brief Caller-set output boundary in iterations (-1 = none).
     *
     * Used when the output cadence is measured in iterations: the batch must land
     * exactly on this iteration so no output/analysis sample is skipped (the
     * walltime cadence sets neither boundary — its boundary is unknowable, so the
     * batch is allowed to overshoot).
     */
    long long next_boundary_iteration_ = -1;

    /**
     * @brief Compute the batch length for the next iterate.
     *
     * Returns min(kMaxBatchSteps, steps until the nearest boundary) when batching
     * is safe, else 1. Boundaries: t_max, the next FFT-filter boundary (time or
     * iteration), the caller-set output boundary (time or iteration), and the next
     * timeline event.
     *
     * Batching is disabled (returns 1), for a `--solver batch N` request too, by:
     * `--solver batch nobatch`; a caller-forced fixed step (`force_fixed_time_step`,
     * silent); a non-positive dt; adaptive time stepping actually engaged
     * (`is_adaptive_ && use_adaptive_timestep` — a fixed-step DP45 can still
     * batch); imaginary-time propagation; stochastic noise; an active benchmark;
     * a dt schedule; a multi-subgrid layout (halo rings are exchanged once per
     * plan); periodic or absorbing boundaries; a kernel body that references `t`; and an
     * inline (moving) envelope. An explicit `batch N` that is refused this way
     * warns once, naming the reason.
     */
    int computeBatchSteps( bool force_fixed_time_step );

    /** @brief True once the "explicit batch cannot take effect" warning was emitted. */
    bool batch_warning_emitted_ = false;

    /** @brief True once the "accepted at the adaptive dt floor" warning was emitted. */
    bool adaptive_floor_warned_ = false;

    /** @brief Boundary the latched batch length was chosen for (-1 = none yet). */
    double latched_batch_boundary_ = -1.0;
    /** @brief Iteration boundary the latched batch length was chosen for (-1 = none). */
    long long latched_batch_iter_boundary_ = -1;
    /** @brief True when the latched interval is bounded by an iteration count. */
    bool latched_batch_is_iter_ = false;
    /** @brief Batch length chosen for the current interval (see computeBatchSteps). */
    int latched_batch_steps_ = 1;

    /** @brief Set the caller's next boundary time (output / analysis cadence). */
    void setNextBoundaryTime( double t ) { next_boundary_time_ = t; }

    /** @brief Set the caller's next boundary iteration (output / analysis cadence). */
    void setNextBoundaryIteration( long long it ) { next_boundary_iteration_ = it; }

    /** @brief Last simulation time the FFT filter ran at (ps cadence path). */
    Type::real fft_cached_t_ = 0.0;
    /** @brief Iteration the FFT filter last ran at (iteration cadence path). */
    Type::uint32 fft_cached_iter_ = 0;
    /** @brief Wall-clock instant the FFT filter last ran at (walltime cadence path). */
    std::chrono::steady_clock::time_point fft_cached_wall_{};
    /** @brief False until `fft_cached_wall_` has been seeded. */
    bool fft_wall_initialized_ = false;
    /**
     * @brief True once a `Cadence::once` FFT filter has been applied.
     *
     * A one-shot cadence applies at its first due step and never again; this
     * latch (not `fft_cadence.enabled`) records that, so the configured cadence
     * stays visible to the GUI/summary while the filter is no longer scheduled.
     */
    bool fft_once_applied_ = false;

    /** All compute matrices (device, plus host mirrors where persistence asks for them). */
    MatrixContainer matrix;

    /**
     * Backend device FFT (cuFFT on CUDA, VkFFT on Vulkan), created by the
     * dispatcher. All device FFT work (SSFM, FFT filter) goes through this
     * interface; Compute::Host::FFT is a separate thing for GUI spectral
     * analysis.
     */
    std::unique_ptr<Compute::Device::FFT> fft_;

    /**
     * Backend device RNG for the stochastic noise, created by the dispatcher.
     * Stateless Philox by default (identical stream on every backend); the CUDA
     * backend also exposes a native cuRAND engine via --rngEngine.
     */
    std::unique_ptr<Compute::Device::RNG> rng_;

    /**
     * Host-side RNG (Philox) for the random initial-state noise. Deliberately the
     * same generator as the GUI's envelope noise (Compute::Host::RNG), so
     * host-generated fields agree between the two.
     */
    Compute::Host::RNG host_rng_;

    using FFTDirection = Compute::Device::FFT::Direction;

    /**
     * @brief The execution dispatcher: plan verbs, RK step verbs, kernel runtime.
     *
     * The step verbs are backend-neutral members of Dispatcher itself (defined in
     * backend/dispatcher_steps.hpp), so no downcast to a concrete backend is
     * needed here — an iterator writes `dispatcher().calculateK<1>(...)`.
     */
    Dispatcher& dispatcher();

    /**
     * Set to true from the GUI (or any other code) when KernelParameters change
     * at runtime. The dispatcher's solver_sequence tears down and re-records the
     * execution plan on the next call — which is not free, so set it on real
     * parameter changes only. Atomic because the GUI thread sets it while the
     * solver thread reads it.
     */
    std::atomic<bool> parameters_are_dirty { false };

    /**
     * @brief Set by the (solver-thread) timeline replay when a change may have
     *        flipped a guard, consumed by the GUI thread.
     *
     * Materializing a newly-active matrix reallocates device storage, which
     * would dangle the GUI's cached DeviceMatrix pointers if it ran on the solver
     * thread while rendering. The GUI frame loop performs
     * refreshGuardsAndReconcile() under ScopedSolverPause when this is set.
     * Headless runs reconcile inline and never touch this.
     */
    std::atomic<bool> structural_reconcile_requested { false };

    /**
     * @brief Re-initialize the noise RNG state with a new seed.
     *
     * Takes effect on the next iterate() step. Initial-state noise
     * (solver_initialization) is NOT re-applied — this only changes the stream
     * the stochastic term draws from going forward.
     *
     * @param seed  the new Philox/cuRAND seed.
     * @pre Must be called under ScopedSolverPause.
     */
    void reseedRandomNumberGenerator( Type::uint32 seed );

    /**
     * @brief Current noise stream position, for resuming a saved run.
     *
     * The counter-based Philox engine exposes its per-step counter, so a saved
     * project can restore a mid-run stream exactly. Returns 0 for an engine that
     * cannot be resumed mid-stream (cuRAND); the caller then treats the resume
     * as physical-equivalence only.
     */
    std::uint64_t rngStep() const;

    /**
     * @brief Restore the noise stream to a saved position.
     *
     * Call AFTER reseedRandomNumberGenerator(seed): reseed() resets the counter
     * to 0, then this moves it back to the saved step so the next stochastic
     * step draws the same stream the original run did.
     *
     * @pre Must be called when no worker thread is iterating (during setup / under a pause).
     */
    void setRngStep( std::uint64_t step );

    /**
     * @brief Zero the RNG noise buffer on device.
     *
     * Used by the GUI when the stochastic amplitude is set to 0, so the last
     * generated noise field does not linger in the buffer a later re-enable
     * would read. No-op when stochastic noise was never allocated.
     *
     * @pre Must be called under ScopedSolverPause.
     */
    void clearRandomNumberBuffer();

    /**
     * @brief Switch the stochastic-noise RNG engine live.
     *
     * Re-creates rng_ from the dispatcher (which reads system.rng_engine) and
     * restarts the noise stream from the current seed. This exists for the GUI;
     * CLI/config/timeline set system.rng_engine via the ParameterRegistry
     * instead, which takes effect at solver construction, i.e. next start.
     *
     * @param engine  "philox" or "curand"; the engine must be listed by the
     *                active backend's BackendCapabilities.
     * @pre Must be called under ScopedSolverPause.
     */
    void setRngEngine( const std::string& engine );

    /**
     * @brief Live backend migration scaffold: pause -> drain -> host snapshot ->
     *        (new backend) -> re-record -> resume.
     *
     * The host mirror is the migration transport. Only a single backend is
     * compiled in today, so this performs the same-backend round-trip (drain ->
     * invalidate/re-record -> restore), which is also the regression test that
     * the transport is lossless. A multi-backend build replaces the re-record
     * step with "allocate on the new backend" — the state is already on the host
     * by then.
     *
     * @param target_backend  a BackendRegistry CLI key.
     * @return false when the target is not available or not switchable (which is
     *         every cross-backend request in the current single-backend phase);
     *         true when the round-trip completed.
     * @pre Must be called under ScopedSolverPause.
     */
    bool migrateBackend( const std::string& target_backend );

    /**
     * @brief Copy every state matrix device -> host, keeping the mirror.
     *
     * The "sync all to host, then clear" transport half of migrateBackend: after
     * this the host mirror is the authoritative copy, so the device allocations
     * may be released.
     */
    void drainMatricesToHost();

    /**
     * @brief Copy every state matrix host -> device, free the mirrors and
     *        re-synchronize the halos.
     *
     * The inverse of drainMatricesToHost. The halo re-sync is not optional: the
     * host snapshot carries interior data, and a step would otherwise read stale
     * halo rings.
     */
    void restoreMatricesFromHost();

    /**
     * @name Benchmark bookkeeping
     * The TIMESTAMPS live in the Dispatcher (recorded into the execution plan
     * itself); the Solver only owns the mapping from timestamp-pair index to
     * kernel label, and the sampling cadence.
     *
     * The labels are assigned while the plan RECORDS, and the plan is recorded
     * once and replayed thereafter — so they must survive across steps in which
     * the sink is never invoked at all.
     *
     * Two INDEPENDENT slot ranges, because the two kinds of launch have
     * completely different lifetimes. Plan kernels are captured once and keep
     * their slots for as long as the plan lives; kernels launched outside it (the
     * output path's halo gather, the FFT) are eager and re-labelled every time
     * they run. Sharing one range let the eager ones overwrite the plan's slots,
     * so the plan's timings were reported under the eager kernel's name.
     * @{
     */

    /** Pairs [0, kPlanSlotPairs) belong to the plan; pairs from kPlanSlotPairs up are eager. */
    static constexpr size_t kPlanSlotPairs = 2048;
    std::vector<std::string> bench_plan_labels_;  ///< frozen at plan record time
    std::vector<std::string> bench_extra_labels_; ///< refilled every step

    size_t bench_plan_idx_ = 0;  ///< cursor into the plan range; reset at the start of every step
    size_t bench_extra_idx_ = 0; ///< cursor into the eager range; reset at the start of every step

    /**
     * Pairs captured by the last plan RECORDING. A replayed step invokes no sink
     * at all, so this is what the readback uses on every step thereafter.
     */
    size_t bench_plan_pairs_ = 0;

    /** Steps since the last timestamp readback (see --benchmark every). */
    size_t bench_since_read_ = 0;

    /** Scratch for resolveTimestampPairs, reused to keep the readback allocation-free. */
    std::vector<double> bench_us_;

    /**
     * @brief Open a timing pair for the kernel launch that follows, labelling it
     *        @p name.
     *
     * Writes the START timestamp into the dispatcher's current submission context
     * and picks the slot range (plan vs eager) from
     * Dispatcher::planRecording(). No-op when benchmarking is inactive or the
     * range is exhausted.
     *
     * @param name  the label the timing is reported under; launches sharing a
     *              label are summed per step, so a kernel launched once per
     *              subgrid reports one number.
     */
    void benchStart( const std::string& name );

    /** @brief Close the pair opened by benchStart and advance that range's cursor. */
    void benchStop();

    /**
     * @brief Drain the recorded timestamp pairs into TimeIt and clear the sink.
     *
     * Called at the end of iterate(). The eager range is drained on the step it
     * occurred (its slots would be stale otherwise); the plan range is read only
     * every `--benchmark every` steps, because the readback needs a device sync
     * and paying that per step is prohibitively expensive.
     */
    void benchFlush();

    /**
     * @brief PHOENIX::Bench::Sink hook: the kernel-launch path routes through the
     *        installed sink, and this forwards to benchStart.
     * @param name  the kernel label.
     */
    void begin( const std::string& name ) override;

    /** @brief PHOENIX::Bench::Sink hook; forwards to benchStop. */
    void end() override;
    /** @} */

    /**
     * Time series of scalar observables, keyed by column name ("t", "max_plus",
     * per-group envelope amplitudes, ...). Appended to by cacheValues() and
     * written out by cacheToFiles(); every column must stay the same length,
     * since they are emitted as one table.
     */
    std::map<std::string, std::vector<Type::real>> cache_map_scalar;

    /**
     * @param system  the run's parameters; the Solver stores a reference and
     *                creates the dispatcher for system.backend, then the FFT and
     *                RNG from that dispatcher. Allocation of the matrices happens
     *                later, in initialize().
     */
    Solver( PHOENIX::SystemParameters& system );

    /** Non-copyable: owns GPU resources (dispatcher, matrices). */
    Solver( const Solver& ) = delete;
    Solver& operator=( const Solver& ) = delete;

    /**
     * @brief Bring the solver up: autotune, derive the geometry, allocate and
     *        fill the matrices, write the initial output, prewarm the JIT.
     *
     * Order is load-bearing: autotuning may change the block size and subgrid
     * layout, so it runs BEFORE the geometry derivation and matrix construction;
     * the JIT prewarm runs last because the geometry it bakes only exists once
     * the matrices are built.
     */
    void initialize();

    /** @brief Evaluates the envelopes on the host and uploads them into the device matrices. */
    void initializeMatricesFromSystem();

    /**
     * @brief Allocate a declared matrix on demand (live envelope edit / replay).
     *
     * Constructs missing storage (and derived k-stage/buffer/FFT/regen storage),
     * rebuilds the hot-path envelope bindings and marks the plan dirty so the
     * kernels re-emit with the new arguments. A no-op when the matrix already
     * exists with at least @p groups groups. Must be called with the solver
     * parked.
     *
     * @param name    the declared matrix name.
     * @param groups  desired group count (<=0 uses the declared count).
     * @return        true when new storage was allocated.
     */
    bool ensureMatrix( const std::string& name, int groups = 0 );

    /**
     * @brief Re-evaluate the system guards and materialize any matrix a flip
     *        just activated.
     *
     * The guard map (`SystemParameters::guard_defines`) is normally frozen at
     * startup, but a live edit of a parameter or envelope a guard reads can flip
     * it — raising `stochastic_amplitude` enables `PHOENIX_USE_STOCHASTIC`,
     * adding a pump enables `PHOENIX_USE_PUMP`. Without this the kernel `#if`
     * blocks, the summation-hook inputs and the `only_when` matrices all stay at
     * their startup state, so the feature never actually turns on.
     *
     * Runs the guard refresh, reallocates newly-active slots on demand, rebuilds
     * the hot-path envelope bindings, seeds any newly materialized state from its
     * declared initial condition, and marks the plan dirty so the next step
     * re-emits the kernels with the new `#define`s and bindings.
     *
     * Must be called with the solver parked (it allocates device storage). A
     * no-op when nothing changed.
     *
     * @return true when any guard value or matrix allocation changed.
     */
    bool refreshGuardsAndReconcile();

    /** @brief Builds the halo map that the cross-subgrid exchange kernels index through. */
    void initializeHaloMap();

    /**
     * @brief Queue the current host matrices to file.
     *
     * Which matrices are written is decided by the --output keywords; the
     * writes are queued on the file handler, not synchronous.
     *
     * @param start_x,end_x  column range to write (end exclusive).
     * @param start_y,end_y  row range to write (end exclusive).
     * @param increment      stride, for writing a subsampled grid.
     * @param suffix         appended to each file name — how the history output
     *                       distinguishes its per-time snapshots.
     * @param prefix         prepended to each file name.
     * @param keys           selection tokens; nullptr = the run's legacy
     *                       `output_keys`. Phase rules pass their own list.
     */
    void outputMatrices( const Type::uint32 start_x, const Type::uint32 end_x, const Type::uint32 start_y, const Type::uint32 end_y, const Type::uint32 increment_x, const Type::uint32 increment_y, const std::string& suffix = "", const std::string& prefix = "", const std::vector<std::string>* keys = nullptr, const OutputRule* rule = nullptr );

    /**
     * @brief Write one periodic full-matrix snapshot (`--output interval`).
     *
     * Goes to `matrices/<batch>/series/` with a `_<t>` suffix, so it never
     * overwrites the final `psi` file. Driven by the `series` output channel.
     */
    void outputIntervalMatrices();

    /**
     * @brief Write the initial-state, pump, pulse and potential matrices.
     *
     * Separate from outputMatrices because these are the envelope inputs rather
     * than evolving state: they are written once, from initialize().
     */
    void outputInitialMatrices();

    /**
     * @brief Write the scalar time-series cache to the `scalar` output file.
     *
     * Should be called from finalize(): the cache is accumulated in memory for
     * the whole run and emitted as a single table.
     */
    void cacheToFiles();

    /**
     * @brief Push t, dt, t_max and the temporal envelope amplitudes to the device
     *        for the step about to run.
     *
     * These are named runtime parameters in DeviceArguments — vector-loaded,
     * NEVER baked — so updating them needs no plan re-record. The envelope
     * amplitudes are uploaded at both t and t+dt, since the RK stages evaluate in
     * between. Called once per step from iterate(), and again from
     * adaptTimeStep() when it changes dt.
     */
    void updateKernelTime();

    /**
     * @brief End-of-run tear-down: wait for pending async I/O, write the final
     *        matrices and flush the scalar cache.
     */
    void finalize();

    /**
     * @brief Forward-FFT the wavefunctions into the fft matrices, optionally
     *        apply the k-space mask, and transform back.
     *
     * The forward transform happens unconditionally because the fft matrices are
     * also the GUI's k-space display; only the mask/inverse half is conditional.
     *
     * @param apply_mask  false performs the visualization transform only and
     *                    leaves the wavefunctions untouched. Callers pass
     *                    `--fftMask` presence here.
     */
    void applyFFTFilter( bool apply_mask = true );

    /**
     * @brief Append this step's scalar observables (time, extrema, envelope
     *        amplitudes) to cache_map_scalar.
     *
     * Involves device reductions, so it is called on the output cadence rather
     * than every step.
     */
    void cacheValues();

    /**
     * @brief Write a full matrix snapshot if the history schedule asks for one.
     *
     * Self-scheduling: it checks the history start/end times and either the
     * ps-interval or the step counter (interval takes precedence) and returns
     * without writing when it is not yet due.
     */
    void cacheMatrices();

    /**
     * @brief Copy the display set (wavefunctions, reservoirs, envelopes, error,
     *        and the FFT display mirrors) device -> host for the GUI.
     *
     * Only meaningful for matrices constructed with a host mirror, which is why
     * the display group is PersistentBoth while rendering is active.
     */
    void syncDisplayMatrices();

    /**
     * @brief Renormalize wavefunction and reservoir to the target norm, for
     *        imaginary-time propagation.
     *
     * Imaginary time is not norm-preserving; without this the state decays to
     * zero instead of relaxing to the ground state. Called from iterate() when
     * system.imag_time_amplitude is nonzero, which is also the target norm.
     */
    void normalizeImaginaryTimePropagation();

    /**
     * @brief Adjust dt for adaptive methods from the embedded error estimate.
     *
     * The error is the rk_error sum normalized by the wavefunction norm; the new
     * dt is the old one scaled by (tol/2 / error)^power, clamped to
     * [dt_min, dt_max]. A NaN in either quantity falls back to a 0.9 shrink and a
     * rejected step rather than propagating. On return the new dt has already
     * been pushed to the device via updateKernelTime().
     *
     * @param power  the error-scaling exponent, i.e. 1/(order+1) for the scheme
     *               — each iterator passes its own.
     * @param use_discrete_update_steps  accepted for the documented intent of
     *               using t_delta for dt adjustments between dt_min and dt_max;
     *               the current implementation does not read it.
     * @return true when the step is ACCEPTED (error within tolerance); false when
     *         the caller must retry the step with the newly set dt.
     */
    bool adaptTimeStep( const Type::real power, bool use_discrete_update_steps = true );

    /**
     * @brief Swap the current and buffer wavefunction/reservoir matrices.
     *
     * A pointer swap, not a copy: how a completed step's result in the buffer
     * becomes the next step's input. Handles the minus components in twin mode.
     */
    void swapBuffers();

    /**
     * @brief Derive the launch geometry for an execution range from the
     *        user-specified system.block_size.
     *
     * @param N_c  number of columns in the execution range.
     * @param N_r  number of rows; 1 for a linear range.
     * @return     the launch shape ({block, grid}).
     */
    LaunchShape getLaunchParameters( const Type::uint32 N_c, const Type::uint32 N_r = 1 ) {
        return defaultLaunchShape( system.block_size, N_c, N_r );
    }

   public:
    /**
     * @brief Advance the state by one step of the scheme.
     *
     * The generic implementation (source/solver/iterator/integrator.cpp)
     * dispatches the generated `StepPlan` through the Dispatcher's step verbs
     * inside a solverSequence content lambda, and contains no physics of its
     * own. Every stage index a plan dispatches must be covered by the
     * k_max_/halo_size_ the iterator declares — currentHaloFor() throws if not.
     *
     * A scheme that is not a Butcher tableau (SSFM) overrides this and keeps its
     * own body.
     *
     * @param variable_time_step  true when the caller wants the adaptive path
     *                            (error estimate + adaptTimeStep retry loop).
     *                            Fixed-step schemes ignore it.
     */
    virtual void step( bool variable_time_step );

    /**
     * @brief Whether `step()` executes the recorded plan's folded batch steps.
     *
     * The dispatcher's solverSequence() records the step content once per
     * batched step, so a scheme that drives its step through it (every Butcher
     * tableau) advances exactly `batch_steps_` per iterate() call. A scheme with
     * a hand-written step body that launches its kernels directly (SSFM) runs
     * ONE step per call, so it must opt out — otherwise `t` advances
     * batch_steps_ * dt while the state advances dt.
     */
    virtual bool batchesFixedSteps() const { return true; }

    /**
     * @brief Releases the device-owning members in dependency order.
     *
     * Not defaulted: the shared full-grid staging buffers live in a STATIC cache
     * that would otherwise be destroyed at program exit, after the dispatcher has
     * taken the backend device with it (see DeviceMatrix::releaseSharedStaging).
     */
    virtual ~Solver();

    /**
     * @brief Run one simulation step: dt schedule, noise, time push, step(),
     *        imaginary-time normalization, FFT cadence, benchmark drain.
     *
     * @param force_fixed_time_step  suppresses the adaptive path for this step
     *                               even on an adaptive scheme — used where a
     *                               step must land on an exact time.
     * @return false when t has reached t_max and the run is over; true while the
     *         simulation should continue.
     */
    bool iterate( bool force_fixed_time_step = false);

    /**
     * @brief Re-evaluate every active `& regen` matrix's init layers.
     *
     * Called once per step before the step is recorded/launched, and stays
     * OUTSIDE the recorded execution plan: the kernels then read the freshly
     * regenerated buffer. A `regen` slot whose guard is inactive is skipped
     * entirely (no work, buffer untouched). Only the RNG-backed `dW` is bound so
     * far.
     */
    void regenerateRegenMatrices();

    /** @return the iterator's registered name, i.e. the --solver scheme key. */
    std::string name() const {
        return name_;
    }
    /** @return the human-readable description shown at startup and in --help. */
    std::string description() const {
        return description_;
    }
    /** @return the scheme's Butcher tableau, pre-rendered for the startup banner. */
    std::string butcher_tableau_string() const {
        return butcher_tableau_;
    }
    /** @return the highest K stage this scheme uses; sizes the K stage matrices. */
    uint32_t maximum_k_used() const {
        return k_max_;
    }
    /** @return the number of halo rings this scheme needs; sizes the halo map. */
    uint32_t halo_size() const {
        return halo_size_;
    }
    /** @return the generated fixed-step plan; the launch-shape tuner times it. */
    const StepPlan& fixedStepPlan() const {
        return fixed_plan_;
    }

   protected:
    /** If true, the solver .iterate() function provides adaptive time stepping. */
    bool is_adaptive_{ false };
    std::string name_;            ///< --solver scheme key, set by the concrete iterator's constructor
    std::string description_;     ///< human-readable scheme description
    std::string butcher_tableau_; ///< pre-rendered tableau for the startup banner

    /**
     * @brief The single numeric source of truth for the scheme's coefficients.
     *
     * Each concrete iterator's constructor installs it via configureScheme(),
     * which generates the step plans and the startup banner from it. The
     * generated plans carry the weights/node times, so step() does not read the
     * tableau directly.
     */
    RKTableau tableau_;

    /**
     * @brief The generated stage sequences, built once from the scheme's
     *        `SchemeSpec` (see configureScheme()).
     *
     * `fixed_plan_` is the fixed-step sequence; `adaptive_plan_` the embedded
     * error-estimate sequence. The base step() selects between them. Both are
     * built in the constructor and never touched again, so replaying a step has
     * no plan-construction cost.
     */
    StepPlan fixed_plan_;
    StepPlan adaptive_plan_;

    /**
     * @brief How the generated plans are executed per subgrid.
     *
     * Installed once in the constructor from `system.execution_mode`: the
     * sequential, global-intermediate strategy today (fused is rejected until
     * subplan 08). `step()` hands the selected plan to it inside the
     * `solverSequence` content lambda, so the strategy runs once per subgrid
     * while the plan records and never on replay.
     */
    std::unique_ptr<ExecutionStrategy> execution_strategy_;

    /** The adaptive dt-scaling exponent (1/(order+1) per scheme); unused when fixed. */
    Type::real adaptive_power_{ 1.0 };

    /**
     * @brief Install a Runge-Kutta scheme from its declarative description.
     *
     * Stores the tableau, records adaptivity and the dt-scaling exponent,
     * generates both step plans and pre-renders the startup banner. Called by
     * every Runge-Kutta iterator constructor; the concrete class supplies only
     * its name/description/k_max_/halo_size_ and the `SchemeSpec`.
     */
    void configureScheme( const SchemeSpec& spec );

    /**
     * The maximum order of the solver, i.e. the highest K stage it dispatches.
     * Used to determine the size of the halo map (the K stage matrices hold this
     * many stages).
     */
    uint32_t k_max_{ 0 };

    /**
     * The size of the halo map: how many halo rings the subgrids carry.
     *
     * MUST cover every stage index the iterator dispatches — each K stage
     * consumes one ring. Getting this wrong is not caught by the compiler:
     * currentHaloFor() (backend/dispatcher.hpp) throws at dispatch time.
     */
    uint32_t halo_size_{ 0 };

    /** Monotonically advancing cursor into system.dt_schedule; never resets within a run. */
    int dt_schedule_index_{ 0 };
};

/**
 * @brief Re-evaluate every envelope (initial state, initial reservoir, pump,
 *        pulse, potential, FFT mask) from the current SystemParameters into its
 *        device matrix.
 *
 * Called at startup by Solver::initializeMatricesFromSystem() and by the GUI's
 * "Reset to Initial" (under ResetEnvelopes), so the two share one code path and
 * can never diverge. Does NOT touch the wavefunction, the reservoir STATE, or
 * any RK / FFT scratch matrix — those are state, not inputs. The initial-state
 * and initial-reservoir HOST buffers are refreshed here too, because a
 * "reset matrices" restores the wavefunction from them.
 */
void reinitializeEnvelopeMatrices( Solver& solver );

} // namespace PHOENIX
