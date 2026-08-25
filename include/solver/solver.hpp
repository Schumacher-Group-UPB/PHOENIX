#pragma once

#include <iostream>
#include <map>
#include <functional>
#include <atomic>
#include <memory>
#include "core/types.hpp"
#include "solver/device_matrix.hpp"
#include "backend/cuda/cuda_macro.cuh"
#include "system/system_parameters.hpp"
#include "system/filehandler.hpp"
#include "solver/matrix_container.cuh"
#include "backend/dispatcher.hpp"
#include "compute/device/fft.hpp"
#include "compute/device/rng.hpp"
#include "compute/host/rng.hpp"
#include "misc/bench_sink.hpp"
#include "misc/escape_sequences.hpp"

namespace PHOENIX {

/**
 * @brief GPU Solver class providing the interface for the GPU solver.
 * Implements RK4, RK45, FFT calculations.
 *
 */
class Solver : public PHOENIX::Bench::Sink {
   public:
    // References to system and filehandler so we dont need to pass them around all the time
    PHOENIX::SystemParameters& system;
    PHOENIX::FileHandler& filehandler;

    // Backend execution-plan dispatcher. Owns the plan state and the RK step
    // verbs; constructed by the Solver constructor.
    //
    // DECLARED FIRST among the device-owning members ON PURPOSE. Members are
    // destroyed in reverse declaration order, and the dispatcher owns the
    // backend device itself (on Vulkan: the VkDevice and the VMA allocator).
    // Everything below allocates FROM it — the matrices, the envelope amplitude
    // buffers, the FFT, the RNG — so all of them must be destroyed before it.
    // With the dispatcher declared later, Vulkan runs ended in a VMA assertion
    // ("Some allocations were not freed before destruction of this memory
    // block") as buffers were released against an already-dead allocator.
    std::unique_ptr<Dispatcher> dispatcher_;

    struct TemporalEvelope {
        // Temporal-envelope amplitude vectors, bound by the RK/SSFM kernels as
        // `*_amp` / `*_amp_next`. The DEVICE element type follows the run's
        // complex ceiling (Complex32/Complex64); the host upload converts from
        // the fp64 source of truth.
        PHOENIX::TaggedDeviceBuffer amp;
        PHOENIX::TaggedDeviceBuffer amp_next;
    } dev_pulse_oscillation, dev_pump_oscillation, dev_potential_oscillation;

    // Host/Device Matrices
    MatrixContainer matrix;

    // Backend device FFT (cuFFT today), created by the dispatcher. All
    // device FFT work (SSFM, FFT filter) goes through this interface.
    std::unique_ptr<Compute::Device::FFT> fft_;

    // Backend device RNG for the stochastic noise, created by the dispatcher.
    // Stateless Philox by default; the CUDA backend also exposes a native cuRAND
    // engine via --rngEngine.
    std::unique_ptr<Compute::Device::RNG> rng_;

    // Host-side RNG (Philox) for the random initial-state noise. Same generator
    // as the GUI's envelope noise (Compute::Host::RNG), replacing PHOENIX::Noise.
    Compute::Host::RNG host_rng_;

    using FFTDirection = Compute::Device::FFT::Direction;

    // The execution dispatcher: plan verbs, RK step verbs, kernel runtime. The
    // step verbs are backend-neutral members of Dispatcher itself (defined in
    // backend/dispatcher_steps.hpp), so no downcast is needed here.
    Dispatcher& dispatcher();

    // Set to true from the GUI (or any other code) when KernelParameters change
    // at runtime. The dispatcher's solver_sequence tears down and re-records the
    // execution plan on the next call.
    std::atomic<bool> parameters_are_dirty { false };

    // Re-initialize the noise RNG state with a new seed. Takes effect on the next
    // iterate() step; must be called under ScopedSolverPause. Initial-state noise
    // (solver_initialization) is NOT re-applied.
    void reseedRandomNumberGenerator( Type::uint32 seed );

    // Switch the stochastic-noise RNG engine live (philox | curand). Re-creates
    // rng_ from the dispatcher (which reads system.rng_engine) and restarts the
    // noise stream from the current seed. Must be called under ScopedSolverPause.
    // CLI/config/timeline set system.rng_engine via the ParameterRegistry instead
    // (takes effect at solver construction, i.e. next start).
    void setRngEngine( const std::string& engine );

    // Live backend migration scaffold: pause → drain → host snapshot → (new
    // backend) → re-record → resume. The host mirror is the migration
    // transport. Only a single backend is compiled in today, so this performs
    // the same-backend round-trip (drain → invalidate/re-record → restore) and
    // reports false for any backend that is not available or not switchable.
    // A multi-backend build replaces the re-record step with "allocate on the
    // new backend" (state is already on the host). Must be called under
    // ScopedSolverPause.
    bool migrateBackend( const std::string& target_backend );

    // Transport helpers used by migrateBackend. drainMatricesToHost() copies
    // every state matrix device → host keeping the mirror ("sync all to host,
    // then clear"); restoreMatricesFromHost() copies back host → device, frees
    // the mirrors and re-synchronizes the halos.
    void drainMatricesToHost();
    void restoreMatricesFromHost();

    // Benchmark bookkeeping. The TIMESTAMPS live in the Dispatcher (recorded
    // into the execution plan itself); the Solver only owns the mapping from
    // timestamp-pair index to kernel label, and the sampling cadence.
    //
    // The labels are assigned while the plan RECORDS, and the plan is recorded
    // once and replayed thereafter — so they must survive across steps in which
    // the sink is never invoked at all.
    // Two INDEPENDENT slot ranges, because the two kinds of launch have
    // completely different lifetimes. Plan kernels are captured once and keep
    // their slots for as long as the plan lives; kernels launched outside it
    // (the output path's halo gather, the FFT) are eager and re-labelled every
    // time they run. Sharing one range let the eager ones overwrite the plan's
    // slots, so the plan's timings were reported under the eager kernel's name.
    static constexpr size_t kPlanSlotPairs = 2048; // pairs [0, kPlanSlotPairs)
    std::vector<std::string> bench_plan_labels_;   // frozen at plan record time
    std::vector<std::string> bench_extra_labels_;  // refilled every step

    // Cursors, both reset at the start of every step.
    size_t bench_plan_idx_ = 0;
    size_t bench_extra_idx_ = 0;

    // Pairs captured by the last plan RECORDING. A replayed step invokes no sink
    // at all, so this is what the readback uses on every step thereafter.
    size_t bench_plan_pairs_ = 0;

    // Steps since the last timestamp readback (see --benchmark every).
    size_t bench_since_read_ = 0;

    // Scratch for resolveTimestampPairs, reused to keep the readback allocation-free.
    std::vector<double> bench_us_;

    // Benchmarking event plumbing (CUDA). benchStart/benchStop wrap a single
    // kernel launch with CUDA events; benchFlush syncs once per step and drains
    // all recorded (start,stop) pairs into TimeIt. Called by CALL_SUBGRID_KERNEL /
    // CALL_FULL_KERNEL (via the thread-local Bench::Sink) and at the end of
    // iterate(). Defined in solver.cu.
    void benchStart( const std::string& name );
    void benchStop();
    void benchFlush();

    // PHOENIX::Bench::Sink: the kernel-launch macros route through the installed
    // sink. begin/end forward to benchStart/benchStop.
    void begin( const std::string& name ) override;
    void end() override;

    // Cache Maps
    std::map<std::string, std::vector<Type::real>> cache_map_scalar;

    Solver( PHOENIX::SystemParameters& system );

    // Non-copyable: owns GPU resources (dispatcher, matrices).
    Solver( const Solver& ) = delete;
    Solver& operator=( const Solver& ) = delete;

    void initialize();
    void initializeMatricesFromSystem(); // Evaluates the envelopes and initializes the matrices
    void initializeHaloMap();            // Initializes the halo map

    // Output (Final) Host Matrices to files
    void outputMatrices( const Type::uint32 start_x, const Type::uint32 end_x, const Type::uint32 start_y, const Type::uint32 end_y, const Type::uint32 increment, const std::string& suffix = "", const std::string& prefix = "" );
    // Output Initial Host Matrices to files
    void outputInitialMatrices();

    // Output the history and max caches to files. should be called from finalize()
    void cacheToFiles();

    void updateKernelTime();

    void finalize();

    void applyFFTFilter( bool apply_mask = true );

    void cacheValues();
    void cacheMatrices();
    void syncDisplayMatrices();

    void normalizeImaginaryTimePropagation();

    /**
    adjusts timestep for adaptive methods
    discrete time steps = use t_delta for adjustments of dt between dt_min, dt_max
    power = error scaling
    */
    bool adaptTimeStep( const Type::real power, bool use_discrete_update_steps = true );

    void swapBuffers();

    // The block size is specified by the user in the system.block_size variable.
    // This solver function the calculates the appropriate grid size for the given execution range.
    // The formula itself lives in defaultLaunchShape (backend/launch_types.hpp)
    // so the backend-neutral dispatcher verbs derive the identical geometry
    // without naming dim3.
    std::pair<dim3, dim3> getLaunchParameters( const Type::uint32 N_c, const Type::uint32 N_r = 1 ) {
        const LaunchShape shape = defaultLaunchShape( system.block_size, N_c, N_r );
        return { dim3{ shape.bx, shape.by, shape.bz }, dim3{ shape.gx, shape.gy, shape.gz } };
    }

   public:
    // Virtual functions for the solvers
    virtual void step( bool variable_time_step ) = 0;
    // Releases the device-owning members in dependency order. Not defaulted:
    // the shared full-grid staging buffers live in a STATIC cache that would
    // otherwise be destroyed at program exit, after the dispatcher has taken the
    // backend device with it (see DeviceMatrix::releaseSharedStaging).
    virtual ~Solver();

    bool iterate( bool force_fixed_time_step = false);

    std::string name() const {
        return name_;
    }
    std::string description() const {
        return description_;
    }
    std::string butcher_tableau_string() const {
        return butcher_tableau_;
    }
    uint32_t maximum_k_used() const {
        return k_max_;
    }
    uint32_t halo_size() const {
        return halo_size_;
    }

   protected:
    // If true, the solver .iterate() function provides adaptive time stepping.
    bool is_adaptive_{ false };
    std::string name_;
    std::string description_;
    std::string butcher_tableau_;
    uint32_t k_max_{ 0 };     // The maximum order of the solver. This is used to determine the size of the halo map.
    uint32_t halo_size_{ 0 }; // The size of the halo map. This is used to determine the size of the halo map.
    // Monotonically advancing cursor into system.dt_schedule; never resets within a run.
    int dt_schedule_index_{ 0 };
};

} // namespace PHOENIX
