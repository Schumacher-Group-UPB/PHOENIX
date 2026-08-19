#pragma once

#include <iostream>
#include <map>
#include <functional>
#include <atomic>
#include <memory>
#include "cuda/typedef.cuh"
#include "cuda/cuda_matrix.cuh"
#include "cuda/cuda_macro.cuh"
#include "kernel/kernel_fft.cuh"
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

class DispatcherCUDA; // Concrete dispatcher (see backend/cuda/dispatcher_cuda.hpp).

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

    struct TemporalEvelope {
        Type::device_vector<Type::complex> amp;
        Type::device_vector<Type::complex> amp_next;

        struct Pointers {
            Type::complex* amp;
            Type::complex* amp_next;
            Type::uint32 n;
        };

        Pointers pointers() {
            return Pointers{ GET_RAW_PTR( amp ), GET_RAW_PTR( amp_next ), Type::uint32( amp.size() ) };
        }
    } dev_pulse_oscillation, dev_pump_oscillation, dev_potential_oscillation;

    // Host/Device Matrices
    MatrixContainer matrix;

    struct InputOutput {
        Type::complex* PHOENIX_RESTRICT in_wf_plus = nullptr;
        Type::complex* PHOENIX_RESTRICT in_wf_minus = nullptr;
        Type::complex* PHOENIX_RESTRICT in_rv_plus = nullptr;
        Type::complex* PHOENIX_RESTRICT in_rv_minus = nullptr;
        Type::complex* PHOENIX_RESTRICT out_wf_plus = nullptr;
        Type::complex* PHOENIX_RESTRICT out_wf_minus = nullptr;
        Type::complex* PHOENIX_RESTRICT out_rv_plus = nullptr;
        Type::complex* PHOENIX_RESTRICT out_rv_minus = nullptr;
    };

    Type::device_vector<Type::real> time; // [0] is t, [1] is dt

    // Backend execution-plan dispatcher. Owns the CUDA-graph state and the RK
    // step verbs; constructed by the Solver constructor (source/backend/cuda).
    std::unique_ptr<Dispatcher> dispatcher_;

    // Backend device FFT (cuFFT today), created by the dispatcher (D-32). All
    // device FFT work (SSFM, FFT filter) goes through this interface.
    std::unique_ptr<Compute::Device::FFT> fft_;

    // Backend device RNG for the stochastic noise (D-15), created by the
    // dispatcher. Stateless Philox by default; the CUDA backend also exposes a
    // native cuRAND engine via --rngEngine.
    std::unique_ptr<Compute::Device::RNG> rng_;

    // Host-side RNG (Philox) for the random initial-state noise. Same generator
    // as the GUI's envelope noise (Compute::Host::RNG), replacing PHOENIX::Noise.
    Compute::Host::RNG host_rng_;

    using FFTDirection = Compute::Device::FFT::Direction;

    // Concrete dispatcher for the RK step verbs (templated, CUDA-only).
    DispatcherCUDA& dispatcher();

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

    // Live backend migration scaffold (D-34): pause → drain → host snapshot →
    // (new backend) → re-record → resume. The host mirror is the migration
    // transport (D-53). Only a single backend is compiled in today, so this
    // performs the same-backend round-trip (drain → invalidate/re-record →
    // restore) and reports false for any backend that is not available or not
    // switchable. Subplan 21 replaces the re-record step with "allocate on the
    // new backend" (state is already on the host). Must be called under
    // ScopedSolverPause.
    bool migrateBackend( const std::string& target_backend );

    // Transport helpers used by migrateBackend. drainMatricesToHost() copies
    // every state matrix device → host keeping the mirror (D-53 "sync all to
    // host, then clear"); restoreMatricesFromHost() copies back host → device,
    // frees the mirrors and re-synchronizes the halos.
    void drainMatricesToHost();
    void restoreMatricesFromHost();

    // The parameters are all pointers so that the cuda compute graph uses the updated values.
    // TRANSITIONAL (subplan 15 removes this AOT path): after the solver kernels
    // are re-implemented in the DSL, params come from DeviceArguments
    // (per-type vector loads, D-28) instead of the KernelParameters copy `p`.
    struct KernelArguments {
        TemporalEvelope::Pointers pulse_pointers;     // The pointers to the envelopes. These are obtained by calling the .pointers() method on the envelopes.
        TemporalEvelope::Pointers pump_pointers;      // The pointers to the envelopes. These are obtained by calling the .pointers() method on the envelopes.
        TemporalEvelope::Pointers potential_pointers; // The pointers to the envelopes. These are obtained by calling the .pointers() method on the envelopes.
        Type::real* time;                             // Pointer to Device Memory of the time array. [0] is t, [1] is dt
        MatrixContainer::Pointers dev_ptrs;           // All the pointers to the matrices. These are obtained by calling the .pointers() method on the matrices.
        SystemParameters::KernelParameters p;         // The kernel parameters. These are obtained by copying the kernel_parameters object of the system.
    };

    struct BenchEvent {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop  = nullptr;
        std::string label; // named 'label' to avoid conflict with the 'name' macro parameter in CALL_SUBGRID_KERNEL

        BenchEvent() = default;

        // BenchEvent OWNS its cudaEvent_t handles, so it must be move-only:
        // copying would leave two objects referencing the same events and the
        // source would double-destroy them (vector reallocation + push_back of
        // a temporary used to do exactly that). Move transfers the handles and
        // nulls the source so its destructor is a no-op.
        // Defined out-of-line in solver.cu (CUDA API call is not host-safe in a header).
        BenchEvent( const BenchEvent& ) = delete;
        BenchEvent& operator=( const BenchEvent& ) = delete;
        BenchEvent( BenchEvent&& ) noexcept;
        BenchEvent& operator=( BenchEvent&& ) noexcept;
        ~BenchEvent();
    };
    std::vector<BenchEvent> bench_events_;

    // Benchmark event-pool cursor: benchStart/benchStop advance it, benchFlush
    // resets it to 0. The pool only grows to the max number of kernels per step.
    size_t bench_idx_ = 0;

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

    // Fixed Kernel Arguments. Every Compute Kernel will take one of these.
    KernelArguments generateKernelArguments( const Type::uint32 subgrid = 0 ) {
        auto kernel_arguments = KernelArguments();
        kernel_arguments.pulse_pointers = dev_pulse_oscillation.pointers();
        kernel_arguments.pump_pointers = dev_pump_oscillation.pointers();
        kernel_arguments.potential_pointers = dev_potential_oscillation.pointers();
        kernel_arguments.dev_ptrs = matrix.pointers( subgrid );
        kernel_arguments.p = system.kernel_parameters;
        kernel_arguments.time = GET_RAW_PTR( time );
        return kernel_arguments;
    }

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
    std::pair<dim3, dim3> getLaunchParameters( const Type::uint32 N_c, const Type::uint32 N_r = 1 ) {
        dim3 block_size = { system.block_size, 1, 1 };
        dim3 grid_size = { ( N_c * N_r + block_size.x ) / block_size.x, 1, 1 };
        return { block_size, grid_size };
    }

   public:
    // Virtual functions for the solvers
    virtual void step( bool variable_time_step ) = 0;
    virtual ~Solver() = default; // The dispatcher (owned via unique_ptr) tears down the CUDA graph.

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
