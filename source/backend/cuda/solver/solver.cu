#include <omp.h>

// Include Cuda Kernel headers
#include "cuda/typedef.cuh"
#include "kernel/kernel_compute.cuh"
#include "system/system_parameters.hpp"
#include "cuda/cuda_matrix.cuh"
#include "solver/solver.hpp"
#include "backend/cuda/dispatcher_cuda.hpp"
#include "misc/commandline_io.hpp"

namespace PHOENIX {

Solver::Solver( SystemParameters& system )
    : system( system ), filehandler( system.filehandler ), dispatcher_( std::make_unique<DispatcherCUDA>( *this ) ), fft_( dispatcher_->getFFT() ), rng_( dispatcher_->getRNG() ) {
    rng_->reseed( system.random_seed );
}

DispatcherCUDA& Solver::dispatcher() {
    return static_cast<DispatcherCUDA&>( *dispatcher_ );
}

// CUDA event lifetime management for the benchmark event pool. Declarations are
// in solver.hpp; definitions live here because the CUDA API calls are not
// host-safe in a plain host-compiled translation unit.

Solver::BenchEvent::BenchEvent( BenchEvent&& other ) noexcept
    : start( other.start ), stop( other.stop ), label( std::move( other.label ) ) {
    other.start = nullptr;
    other.stop  = nullptr;
}

Solver::BenchEvent& Solver::BenchEvent::operator=( BenchEvent&& other ) noexcept {
    if ( this != &other ) {
        if ( start ) cudaEventDestroy( start );
        if ( stop )  cudaEventDestroy( stop );
        start = other.start;
        stop  = other.stop;
        label = std::move( other.label );
        other.start = nullptr;
        other.stop  = nullptr;
    }
    return *this;
}

Solver::BenchEvent::~BenchEvent() {
    if ( start ) cudaEventDestroy( start );
    if ( stop )  cudaEventDestroy( stop );
}

// ---- Benchmarking event plumbing (see solver.hpp) ----

void Solver::benchStart( const std::string& name ) {
    if ( !system.benchmarkingActive() ) return;
    while ( bench_events_.size() <= bench_idx_ ) {
        bench_events_.emplace_back();
        cudaEventCreateWithFlags( &bench_events_.back().start, cudaEventDefault );
        cudaEventCreateWithFlags( &bench_events_.back().stop,  cudaEventDefault );
    }
    bench_events_[bench_idx_].label = name;
    cudaEventRecord( bench_events_[bench_idx_].start, 0 );
}

void Solver::benchStop() {
    if ( !system.benchmarkingActive() ) return;
    cudaEventRecord( bench_events_[bench_idx_].stop, 0 );
    bench_idx_++;
}

void Solver::benchFlush() {
    // Always reset the cursor (and the thread-local sink) so a later re-enable
    // starts from slot 0.
    const size_t count = bench_idx_;
    bench_idx_ = 0;
    PHOENIX::Bench::current() = nullptr;
    if ( !system.benchmarkingActive() ) return;

    cudaDeviceSynchronize();
    std::map<std::string, double> sums;
    for ( size_t i = 0; i < count && i < bench_events_.size(); ++i ) {
        auto& be = bench_events_[i];
        float ms = 0.f;
        cudaEventElapsedTime( &ms, be.start, be.stop );
        sums[be.label] += ms / 1000.0;
    }
    for ( auto& [n, d] : sums )
        TimeIt::addTime( n, d );
}

// PHOENIX::Bench::Sink implementation.
void Solver::begin( const std::string& name ) {
    benchStart( name );
}

void Solver::end() {
    benchStop();
}

/*
* Helper variable for caching the current time for FFT evaluations.
* We dont need this variable anywhere else, so we just create it
* locally to this file here.
*/
// TODO: Make these member variables of the solver class
PHOENIX::Type::real fft_cached_t = 0.0;

bool Solver::iterate( bool force_fixed_time_step ) {
    // Pseudo-adaptive dt schedule: advance through sorted (trigger_time, new_dt) pairs.
    // The while-loop handles the case where multiple entries are passed in a single step.
    {
        auto& sched = system.dt_schedule;
        while ( dt_schedule_index_ < (int)sched.size() && system.p.t >= sched[dt_schedule_index_].first ) {
            system.p.dt = sched[dt_schedule_index_].second;
            dt_schedule_index_++;
        }
    }

    if ( system.use_adaptive_timestep && system.use_adaptive_timestep != is_adaptive_ ) {
        std::cout << CLIO::prettyPrint( "Cannot use variable time step with this solver.", CLIO::Control::Error ) << std::endl;
        system.use_adaptive_timestep = false;
    }

    // Check if the maximum time has been reached
    if ( system.p.t >= system.t_max )
        return false;

    // Install the benchmark sink for the kernel launches of this step (solver
    // thread). Cleared by benchFlush (GPU) or explicitly below (CPU).
    PHOENIX::Bench::current() = system.benchmarkingActive() ? this : nullptr;

    // If required, calculate new set of random numbers.
    // TODO: move this back into subgrids, because for large number of subgrids this will look very correlated!
    if ( system.evaluateStochastic() ) {
        auto args = generateKernelArguments();
        const Type::real amp = system.p.stochastic_amplitude * std::sqrt( system.p.dt );

        Compute::Device::NoiseRequest req;
        req.type              = Compute::Device::noiseTypeFromString( system.noise_type );
        req.width             = system.p.subgrid_N_c + 2 * system.p.halo_size;
        req.height            = system.p.subgrid_N_r + 2 * system.p.halo_size;
        req.correlation_length = system.noise_correlation_length;
        req.dx                = system.p.dx;
        req.dy                = system.p.dy;

        rng_->generateNoise( args.dev_ptrs.random_number, system.p.subgrid_N2_with_halo, amp, amp, req );
    }

    updateKernelTime();

    // Increase t.
    system.p.t = system.p.t + system.p.dt;

    // Iterate the solver
    step( system.use_adaptive_timestep && !force_fixed_time_step );
    // Call the normalization for imaginary time propagation if required
    if ( system.imag_time_amplitude != 0.0 )
        normalizeImaginaryTimePropagation();

    // For statistical purposes, increase the iteration counter
    system.iteration++;

    // FFT Guard
    if ( system.p.t - fft_cached_t >= system.fft_every ) {
        // Calculate the FFT
        fft_cached_t = system.p.t;
        applyFFTFilter( system.fft_mask.size() > 0 );
    }

    // One cudaDeviceSynchronize + drain of all benchmark events per step
    // (covers RNG, solver kernels, normalization, and FFT). No-op when idle.
    benchFlush();

    return true;
}

bool Solver::adaptTimeStep( const Type::real power, bool use_discrete_update_steps ) {
    auto msum = matrix.buffer_wavefunction_plus.transformReduce( Type::complex( 0.0 ), CUDAMatrix<Type::complex>::transform_abs2(), CUDAMatrix<Type::complex>::transform_sum() );
    Type::real normalization_factor = CUDA::real( msum );
    Type::real integrated_error = matrix.rk_error.sum();

    Type::real final_error = std::abs( integrated_error / normalization_factor );
    Type::real dh_arg = system.tolerance / 2.0 / CUDA::max( std::numeric_limits<Type::real>::min(), final_error );
    Type::real dh = std::pow<Type::real>( dh_arg, Type::real( power ) );

    if ( std::isnan( dh ) ) {
        dh = 0.9;
        final_error = std::numeric_limits<Type::real>::max();
    }
    if ( std::isnan( final_error ) ) {
        dh = 0.9;
        final_error = std::numeric_limits<Type::real>::max();
    }

    //  Set new timestep
    Type::real new_dt = std::min( system.p.dt * dh, system.dt_max );
    if ( new_dt < system.dt_min ) {
        new_dt = system.dt_min;
    }
    system.p.dt = new_dt;
    
    updateKernelTime();

    if (final_error < system.tolerance) {
        // Accept the solution and set the new time step
        return true;
    }
    
    return false;
}

void Solver::reseedRandomNumberGenerator( Type::uint32 seed ) {
    system.random_seed = seed;
    rng_->reseed( seed ); // restarts the RNG stream on the next stochastic step
}

void Solver::setRngEngine( const std::string& engine ) {
    system.rng_engine = engine;
    rng_ = dispatcher_->getRNG(); // reads system.rng_engine
    rng_->reseed( system.random_seed );
}

void Solver::swapBuffers() {
    matrix.wavefunction_plus.swap( matrix.buffer_wavefunction_plus );
    matrix.reservoir_plus.swap( matrix.buffer_reservoir_plus );
    if ( system.use_twin_mode ) {
        matrix.wavefunction_minus.swap( matrix.buffer_wavefunction_minus );
        matrix.reservoir_minus.swap( matrix.buffer_reservoir_minus );
    }
}

} // namespace PHOENIX