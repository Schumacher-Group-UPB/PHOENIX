#include <omp.h>
#include <limits>

// Include Cuda Kernel headers
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "solver/solver.hpp"
#include "backend/cuda/dispatcher_cuda.hpp"
#include "backend/backend.hpp"
#include "backend/dispatcher_factory.hpp"
#include "misc/commandline_io.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

// Host-safe Solver accessors for the backend-neutral KernelRuntime; see
// include/solver/solver_access.hpp for why they exist.
SystemParameters& solverSystem( Solver& solver ) {
    return solver.system;
}
std::size_t solverHaloMapSize( const Solver& solver ) {
    return solver.matrix.halo_map_host.size();
}
std::size_t solverPumpCount( const Solver& solver ) {
    return solver.dev_pump_oscillation.amp.count();
}
std::size_t solverPulseCount( const Solver& solver ) {
    return solver.dev_pulse_oscillation.amp.count();
}
std::size_t solverPotentialCount( const Solver& solver ) {
    return solver.dev_potential_oscillation.amp.count();
}
void solverMarkParametersDirty( Solver& solver ) {
    solver.parameters_are_dirty.store( true );
}
void solverMarkParametersClean( Solver& solver ) {
    solver.parameters_are_dirty.store( false );
}

Solver::Solver( SystemParameters& system )
    : system( system ), filehandler( system.filehandler ), dispatcher_( makeDispatcher( system.backend, *this ) ), fft_( dispatcher_->getFFT() ), rng_( dispatcher_->getRNG() ) {
    rng_->reseed( system.random_seed );
}

Solver::~Solver() {
    // Order matters: everything allocated from the backend device must go before
    // the dispatcher that owns the device. Members are destroyed after this body
    // runs, and dispatcher_ is declared first precisely so it is destroyed last
    // (see solver.hpp) — but the static staging cache belongs to no member at
    // all, so it has to be released explicitly here.
    DeviceMatrix<Type::complex>::releaseSharedStaging();
    DeviceMatrix<Type::real>::releaseSharedStaging();
}

Dispatcher& Solver::dispatcher() {
    return *dispatcher_;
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
        const Type::real amp = system.p.stochastic_amplitude * std::sqrt( system.p.dt );

        Compute::Device::NoiseRequest req;
        req.type              = Compute::Device::noiseTypeFromString( system.noise_type );
        req.width             = system.p.subgrid_N_c + 2 * system.p.halo_size;
        req.height            = system.p.subgrid_N_r + 2 * system.p.halo_size;
        req.correlation_length = system.noise_correlation_length;
        req.dx                = system.p.dx;
        req.dy                = system.p.dy;

        // The noise buffer is a single shared device allocation (one padded
        // subgrid's worth of elements, regenerated each step); subgrid 0's
        // pointer is the shared buffer. The buffer's device element type (the
        // run's complex ceiling type) tells the engine the on-device stride.
        rng_->generateNoise( matrix.random_number.devicePtr(), system.p.subgrid_N2_with_halo,
                             matrix.random_number.elem(), amp, amp, req );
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
    Type::real normalization_factor = matrix.buffer_wavefunction_plus.norm();
    Type::real integrated_error = matrix.rk_error.sum();

    Type::real final_error = std::abs( integrated_error / normalization_factor );
    Type::real dh_arg = system.tolerance / 2.0 / Math::max( std::numeric_limits<Type::real>::min(), final_error );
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

void Solver::drainMatricesToHost() {
    auto drain = []( auto& m ) { m.deviceToHostSync( 0, /*keep_host=*/true ); };
    drain( matrix.wavefunction_plus );
    drain( matrix.buffer_wavefunction_plus );
    if ( system.use_reservoir ) {
        drain( matrix.reservoir_plus );
        drain( matrix.buffer_reservoir_plus );
    }
    if ( system.use_twin_mode ) {
        drain( matrix.wavefunction_minus );
        drain( matrix.buffer_wavefunction_minus );
        if ( system.use_reservoir ) {
            drain( matrix.reservoir_minus );
            drain( matrix.buffer_reservoir_minus );
        }
    }
    cudaDeviceSynchronize();
}

void Solver::restoreMatricesFromHost() {
    auto restore = [&]( auto& m ) {
        m.hostToDeviceSync( 0, /*keep_host=*/false );
        dispatcher().synchronizeHalos( 0, m.getSubgridDevicePtrs(), m.deviceElemType() );
    };
    restore( matrix.wavefunction_plus );
    restore( matrix.buffer_wavefunction_plus );
    if ( system.use_reservoir ) {
        restore( matrix.reservoir_plus );
        restore( matrix.buffer_reservoir_plus );
    }
    if ( system.use_twin_mode ) {
        restore( matrix.wavefunction_minus );
        restore( matrix.buffer_wavefunction_minus );
        if ( system.use_reservoir ) {
            restore( matrix.reservoir_minus );
            restore( matrix.buffer_reservoir_minus );
        }
    }
    cudaDeviceSynchronize();
}

bool Solver::migrateBackend( const std::string& target_backend ) {
    const auto* target = BackendRegistry::find( target_backend );
    if ( !target ) {
        std::cout << CLIO::prettyPrint( "Backend '" + target_backend + "' is not available (available: " + BackendRegistry::availableNames() + ").", CLIO::Control::Error ) << std::endl;
        return false;
    }
    if ( system.backend != target_backend ) {
        std::cout << CLIO::prettyPrint( "Live migration to backend '" + target_backend + "' is not implemented yet (single-backend phase).", CLIO::Control::Error ) << std::endl;
        return false;
    }

    // Same-backend round-trip: move all state through the host mirror,
    // invalidate the recorded plan so the next solverSequence re-records.
    // A multi-backend build replaces the invalidate step with allocation on
    // the new backend.
    std::cout << CLIO::prettyPrint( "Migrating backend '" + target_backend + "' (round-trip via host mirror)", CLIO::Control::Info ) << std::endl;
    drainMatricesToHost();
    dispatcher().invalidate();
    restoreMatricesFromHost();
    return true;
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