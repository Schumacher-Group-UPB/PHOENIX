#include <omp.h>
#include <limits>

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "solver/solver.hpp"
#include "backend/dispatcher_steps.hpp"
#include "misc/kernel_cost.hpp"
#include "backend/backend.hpp"
#include "backend/dispatcher_factory.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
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
    return solver.temporalAmplitudeCount( "pump" );
}
std::size_t solverPulseCount( const Solver& solver ) {
    return solver.temporalAmplitudeCount( "pulse" );
}
std::size_t solverPotentialCount( const Solver& solver ) {
    return solver.temporalAmplitudeCount( "potential" );
}
std::size_t solverTemporalSlotCount( const Solver& solver, const std::string& slot ) {
    return solver.temporalAmplitudeCount( slot );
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

void Solver::initializeTemporalAmplitudes() {
    dev_temporal_amplitudes.clear();
    const System::EnvelopeRegistry& reg = system.envelope_registry;
    for ( int si : reg.temporalSlots() ) {
        const System::EnvelopeSlot& s = reg.slot( (std::size_t)si );
        TemporalAmplitude ta;
        ta.slot = s.name;
        ta.envelope = s.envelope; // resolved once; no per-step name lookup
        dev_temporal_amplitudes.push_back( std::move( ta ) );
    }
}

const TaggedDeviceBuffer* Solver::temporalAmplitude( const std::string& slot ) const {
    for ( const auto& ta : dev_temporal_amplitudes )
        if ( ta.slot == slot ) return &ta.amp;
    return nullptr;
}

std::size_t Solver::temporalAmplitudeCount( const std::string& slot ) const {
    const TaggedDeviceBuffer* b = temporalAmplitude( slot );
    return b ? b->count() : 0;
}

// CUDA event lifetime management for the benchmark event pool. Declarations are
// in solver.hpp; definitions live here because the CUDA API calls are not
// host-safe in a plain host-compiled translation unit.


// ---- Benchmarking event plumbing (see solver.hpp) ----

void Solver::benchStart( const std::string& name ) {
    if ( !system.benchmarkingActive() ) return;

    // Which range this launch belongs to (see solver.hpp).
    const bool in_plan = dispatcher_->planRecording();
    std::vector<std::string>& labels = in_plan ? bench_plan_labels_ : bench_extra_labels_;
    size_t& idx = in_plan ? bench_plan_idx_ : bench_extra_idx_;
    const size_t base = in_plan ? 0 : kPlanSlotPairs;

    const size_t cap = dispatcher_->timestampCapacity() / 2;
    if ( base + idx >= cap ) return;
    if ( labels.size() <= idx ) labels.resize( idx + 1 );
    labels[idx] = name;
    dispatcher_->recordTimestamp( unsigned( 2 * ( base + idx ) ) );
}

void Solver::benchStop() {
    if ( !system.benchmarkingActive() ) return;
    const bool in_plan = dispatcher_->planRecording();
    size_t& idx = in_plan ? bench_plan_idx_ : bench_extra_idx_;
    const size_t base = in_plan ? 0 : kPlanSlotPairs;

    const size_t cap = dispatcher_->timestampCapacity() / 2;
    if ( base + idx >= cap ) return;
    dispatcher_->recordTimestamp( unsigned( 2 * ( base + idx ) + 1 ) );
    idx++;
}

void Solver::benchFlush() {
    const size_t plan_recorded = bench_plan_idx_;
    const size_t extra_recorded = bench_extra_idx_;
    bench_plan_idx_ = 0;
    bench_extra_idx_ = 0;
    PHOENIX::Bench::current() = nullptr;
    if ( !system.benchmarkingActive() ) return;
    if ( !dispatcher_->supportsTimestamps() ) return;

    // Drains `count` pairs starting at `base` into TimeIt, summing per label so a
    // kernel launched once per subgrid reports one number per step.
    const auto drain = [&]( size_t base, size_t count, const std::vector<std::string>& labels ) {
        if ( count == 0 ) return;
        dispatcher_->resolveTimestampPairs( unsigned( base ), unsigned( count ), bench_us_ );
        std::map<std::string, double> sums;
        std::map<std::string, int> hits;
        for ( size_t i = 0; i < count && i < labels.size(); ++i ) {
            if ( i >= bench_us_.size() ) break; // out_us is indexed from 0, not from base
            sums[labels[i]] += bench_us_[i] * 1e-6; // TimeIt stores seconds
            hits[labels[i]]++;
        }
        for ( auto& [n, d] : sums ) {
            TimeIt::addTime( n, d );
            // Launches per step, which the roofline needs to turn a per-call byte
            // count into a per-step one. Sample counts cannot stand in for this:
            // the two ranges are read at different cadences, so their call counts
            // are not comparable.
            KernelCostStore::recordLaunchesPerStep( n, std::uint32_t( hits[n] ) );
        }
    };

    // A step that recorded the plan refills the labels; every later step replays
    // and records nothing, so the recording's mapping still stands.
    if ( plan_recorded > 0 ) bench_plan_pairs_ = plan_recorded;

    // Eager launches happen on output steps only and are re-labelled each time,
    // so they are drained on the step they occur rather than on the sampling
    // cadence -- otherwise their slots would be stale by the time we looked.
    if ( extra_recorded > 0 ) {
        dispatcher_->synchronizeDevice();
        drain( kPlanSlotPairs, extra_recorded, bench_extra_labels_ );
    }

    // The plan's timestamps are overwritten by every replay and reading them
    // needs a device sync, so the readback cadence IS the sampling rate. Every
    // other step is an untouched replay -- which is why benchmarking no longer
    // costs an order of magnitude.
    if ( bench_plan_pairs_ == 0 ) return;
    const int every = std::max( 1, system.benchmark.every );
    if ( ++bench_since_read_ < (size_t)every ) return;
    bench_since_read_ = 0;

    dispatcher_->synchronizeDevice();
    drain( 0, bench_plan_pairs_, bench_plan_labels_ );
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
        PHOENIX::print::error( "Cannot use variable time step with this solver." );
        system.use_adaptive_timestep = false;
    }

    // Check if the maximum time has been reached
    if ( system.p.t >= system.t_max )
        return false;

    // Install the benchmark sink for the kernel launches of this step (solver
    // thread). Cleared by benchFlush (GPU) or explicitly below (CPU).
    PHOENIX::Bench::current() = system.benchmarkingActive() ? this : nullptr;
    // Fresh cursor each step. A step that records the plan refills the labels; a
    // step that only replays leaves it at 0, which is how benchFlush knows the
    // previous recording's mapping still applies.
    bench_plan_idx_ = 0;
    bench_extra_idx_ = 0;

    // Re-evaluate the active `& regen` matrices (the stochastic `dW`) before the
    // step. This stays outside the recorded plan (interface_spec §7) and is a
    // no-op when no regen guard is active.
    regenerateRegenMatrices();

    updateKernelTime();

    // Increase t.
    system.p.t = system.p.t + system.p.dt;

    // Iterate the solver
    step( system.use_adaptive_timestep && !force_fixed_time_step );
    // Call the normalization for imaginary time propagation if required
    if ( system.use_imaginary_time && system.imag_time_amplitude != 0.0 )
        normalizeImaginaryTimePropagation();

    // For statistical purposes, increase the iteration counter
    system.iteration++;

    // FFT Guard
    if ( system.p.t - fft_cached_t >= system.fft_every ) {
        // Calculate the FFT
        fft_cached_t = system.p.t;
        applyFFTFilter( system.fft_mask.size() > 0 );
    }

    // Drains the plan's timestamps into TimeIt, but only every --benchmark every
    // steps: the readback needs a device sync, and paying that per step is what
    // used to make benchmarking cost an order of magnitude. No-op when idle.
    benchFlush();

    return true;
}

void Solver::regenerateRegenMatrices() {
    if ( !system.evaluateStochastic() ) return;

    // A `& regen` matrix re-evaluates its init layers every iteration, but only
    // while its guard is active (D-C1-45). Today the only bound regen matrix is
    // the RNG-backed `dW`; a generic re-evaluation of arbitrary init layers
    // arrives with the arbitrary-component work (subplan 10). Regeneration is
    // deliberately outside the recorded plan (interface_spec §7).
    const Type::real amp = system.p.stochastic_amplitude * std::sqrt( system.p.dt );

    Compute::Device::NoiseRequest req;
    req.type               = Compute::Device::noiseTypeFromString( system.noise_type );
    req.width              = system.p.N_c;
    req.height             = system.p.N_r;
    req.correlation_length = system.noise_correlation_length;
    req.dx                 = system.p.dx;
    req.dy                 = system.p.dy;

    for ( const auto& slot : matrix.registry().slots() ) {
        if ( !slot.regen || !slot.active ) continue;
        if ( slot.name != "dW" && slot.name != "random_number" ) continue;

        // Generate the WHOLE-grid noise field, then scatter it into the
        // per-subgrid buffers. Generating on the full grid keeps correlated
        // noise continuous across subgrid boundaries, and the per-subgrid
        // scatter gives every subgrid an independent slice. Halos are
        // synchronized from neighbours afterwards, exactly like the
        // wavefunction.
        rng_->generateNoise( matrix.random_number_full.devicePtr(), system.p.N2,
                             matrix.random_number_full.elem(), amp, amp, req );
        matrix.random_number.toSubgrids( matrix.random_number_full.devicePtr() );
        if ( system.p.halo_size > 0 )
            dispatcher().synchronizeHalos( 0, matrix.random_number.getSubgridDevicePtrs(),
                                           matrix.random_number.deviceElemType() );
    }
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

std::uint64_t Solver::rngStep() const {
    return rng_ ? rng_->deviceStep() : 0;
}

void Solver::setRngStep( std::uint64_t step ) {
    if ( rng_ ) rng_->setDeviceStep( step );
}

void Solver::clearRandomNumberBuffer() {
    // The buffer is only constructed when the run launched with stochastic
    // noise enabled; without one there is nothing to clear.
    if ( system.use_stochastic )
        matrix.random_number.zeroDevice();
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
    // Neutral verb, not cudaDeviceSynchronize: drain/restore is the backend
    // MIGRATION path, so it must work on whichever backend is currently live.
    dispatcher().synchronizeDevice();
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
    // Neutral verb, not cudaDeviceSynchronize: drain/restore is the backend
    // MIGRATION path, so it must work on whichever backend is currently live.
    dispatcher().synchronizeDevice();
}

bool Solver::migrateBackend( const std::string& target_backend ) {
    const auto* target = BackendRegistry::find( target_backend );
    if ( !target ) {
        PHOENIX::print::error( "Backend '" + target_backend + "' is not available (available: " + BackendRegistry::availableNames() + ")." );
        return false;
    }
    if ( system.backend != target_backend ) {
        PHOENIX::print::error( "Live migration to backend '" + target_backend + "' is not implemented yet (single-backend phase)." );
        return false;
    }

    // Same-backend round-trip: move all state through the host mirror,
    // invalidate the recorded plan so the next solverSequence re-records.
    // A multi-backend build replaces the invalidate step with allocation on
    // the new backend.
    PHOENIX::print::info( "Migrating backend '" + target_backend + "' (round-trip via host mirror)" );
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