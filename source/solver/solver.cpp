/**
 * @file solver.cpp
 * @brief The Solver body: construction, plan batching, per-step orchestration and timing.
 */

#include <omp.h>
#include <limits>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "system/change_timeline.hpp"
#include "system/event_timeline.hpp"
#include "system/definition/active_system.hpp"
#include "dsl/kernel_format.hpp"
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

SystemParameters& solverSystem( Solver& solver ) {
    return solver.system;
}
const SystemParameters::KernelParameters& solverLevelParameters( const Solver& solver, int level ) {
    return solver.levelParameters( level );
}
std::size_t solverHaloMapSize( const Solver& solver, int level ) {
    return solver.levelMatrix( level ).halo_map_host.size();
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
const std::map<std::string, std::vector<bool>>& solverForcedCachedLayers( const Solver& solver ) {
    return solver.env_forced_cache_;
}

Solver::Solver( SystemParameters& system )
    : system( system ), filehandler( system.filehandler ), dispatcher_( makeDispatcher( system.backend, *this ) ), fft_( dispatcher_->getFFT() ), rng_( dispatcher_->getRNG() ) {
    execution_strategy_ = makeExecutionStrategy( system.execution_mode, *dispatcher_ );
    rng_->reseed( system.random_seed );
    PHOENIX::print::trace( "Solver constructed (backend='" + system.backend + "', iterator='" + system.iterator + "')" );
}

Solver::~Solver() {
    PHOENIX::print::trace( "Solver destroying; releasing shared staging buffers" );
    DeviceMatrix<Type::complex>::releaseSharedStaging();
    DeviceMatrix<Type::real>::releaseSharedStaging();
}

Dispatcher& Solver::dispatcher() {
    return *dispatcher_;
}

const SystemParameters::KernelParameters& Solver::levelParameters( int level ) const {
    if ( level == 0 ) return system.p;
    if ( level < 0 || std::size_t( level ) > refined_levels_.size() )
        throw std::out_of_range( "Solver::levelParameters: refinement level " + std::to_string( level )
                                 + " does not exist" );
    return refined_levels_[std::size_t( level ) - 1];
}

MatrixContainer& Solver::levelMatrix( int level ) {
    if ( level == 0 ) return matrix;
    if ( level < 0 || std::size_t( level ) > refined_matrices_.size() )
        throw std::out_of_range( "Solver::levelMatrix: refinement level " + std::to_string( level )
                                 + " does not exist" );
    return *refined_matrices_[std::size_t( level ) - 1];
}

const MatrixContainer& Solver::levelMatrix( int level ) const {
    return const_cast<Solver*>( this )->levelMatrix( level );
}

void Solver::syncRefinedLevelTimes() {
    Type::real dt_level = system.p.dt;
    for ( SystemParameters::KernelParameters& lp : refined_levels_ ) {
        dt_level /= Type::real( 4 );
        lp.t = system.p.t;
        lp.dt = dt_level;
    }
}

void Solver::recordSuperstep( int level, Type::uint32 substep ) {
    const bool has_finer = std::size_t( level ) < refined_levels_.size();
    if ( has_finer ) level_transfer_->fill( level + 1 );
    dispatcher_->setRecordingLevel( level, substep );
    execution_strategy_->executeStep( fixed_plan_, false );
    if ( has_finer ) {
        for ( Type::uint32 k = 0; k < 4; ++k )
            recordSuperstep( level + 1, substep * 4 + k );
        level_transfer_->restrictToParent( level + 1 );
    }
    if ( level == 0 ) dispatcher_->setRecordingLevel( 0 );
}

void Solver::initializeTemporalAmplitudes() {
    dev_temporal_amplitudes.clear();
    const System::EnvelopeRegistry& reg = system.envelope_registry;
    for ( int si : reg.temporalSlots() ) {
        const System::EnvelopeSlot& s = reg.slot( (std::size_t)si );
        TemporalAmplitude ta;
        ta.slot = s.name;
        ta.envelope = s.envelope;
        ta.group_count = ta.envelope ? std::size_t( ta.envelope->groupSize() ) : 0;
        dev_temporal_amplitudes.push_back( std::move( ta ) );
    }
    const DSL::VectorType osc_type = system.precision == DSL::PrecisionCeiling::FP64
                                         ? DSL::VectorType::Complex64
                                         : DSL::VectorType::Complex32;
    for ( auto& ta : dev_temporal_amplitudes ) {
        for ( auto& level : ta.levels ) {
            level.amp.setElementType( osc_type );
            level.amp_next.setElementType( osc_type );
        }
    }
}

const TaggedDeviceBuffer* Solver::temporalAmplitude( const std::string& slot ) const {
    for ( const auto& ta : dev_temporal_amplitudes )
        if ( ta.slot == slot ) return &ta.levels.front().amp;
    return nullptr;
}

std::size_t Solver::temporalAmplitudeCount( const std::string& slot ) const {
    for ( const auto& ta : dev_temporal_amplitudes )
        if ( ta.slot == slot ) return ta.group_count;
    return 0;
}

void Solver::updateEnvelopeMotion() {
    const int B = std::max( 1, batch_steps_ );
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) {
        if ( !s.envelope ) continue;
        Envelope& env = *s.envelope;
        if ( env.resolvedComputeMode() != Envelope::ComputeMode::Auto ) continue;
        if ( !env.hasMove() || env.cache_after_steps <= 0 || env.isTemporalChain() ) continue;

        const int ng = env.groupSize();
        auto& mo = env_motion_[s.name];
        mo.cache_after = env.cache_after_steps;
        if ( (int)mo.layers.size() != ng ) mo.layers.assign( (std::size_t)ng, EnvelopeMotionLayer{} );

        auto& forced = env_forced_cache_[s.name];
        forced.assign( (std::size_t)ng, false );

        bool changed = false;
        auto layer_sig = [&]( const std::vector<int>& moves, Type::real tb ) -> std::string {
            std::ostringstream sig;
            sig << std::setprecision( 17 );
            for ( int c : moves ) {
                const Envelope::Move mk = env.move_kind[(std::size_t)c];
                Type::real ox = 0, oy = 0, ang = 0;
                if ( mk == Envelope::Move::Custom ) {
                    if ( c < (int)env.move_points.size() )
                        evaluateCustomMove( env.move_points[(std::size_t)c], tb, ox, oy );
                } else {
                    const EnvelopeMoveState mv = evaluateEnvelopeMove(
                        mk, env.move_p1[(std::size_t)c], env.move_p2[(std::size_t)c],
                        env.move_p3[(std::size_t)c], env.move_p4[(std::size_t)c], tb );
                    ox = mv.offset_x;
                    oy = mv.offset_y;
                    ang = mv.angle;
                }
                sig << ox << ',' << oy << ',' << ang << ';';
            }
            return sig.str();
        };

        for ( int g = 0; g < ng; ++g ) {
            std::vector<int> moves;
            for ( int c = 0; c < env.size(); ++c ) {
                if ( c >= (int)env.group_identifier.size() || env.group_identifier[(std::size_t)c] != g ) continue;
                const Envelope::Move mk = c < (int)env.move_kind.size() ? env.move_kind[(std::size_t)c] : Envelope::Move::None;
                if ( mk != Envelope::Move::None ) moves.push_back( c );
            }
            if ( moves.empty() ) continue;

            EnvelopeMotionLayer& L = mo.layers[(std::size_t)g];
            const std::string sig0 = layer_sig( moves, system.p.t );
            bool batch_constant = true;
            for ( int b = 1; b < B; ++b ) {
                if ( layer_sig( moves, system.p.t + Type::real( b ) * system.p.dt ) != sig0 ) {
                    batch_constant = false;
                    break;
                }
            }

            if ( batch_constant && sig0 == L.last_sig ) {
                L.stable_steps = std::min( 1000000000, L.stable_steps + B );
            } else {
                L.stable_steps = 0;
                if ( L.forced_cached ) { L.forced_cached = false; changed = true; }
            }
            L.last_sig = sig0;
            if ( !L.forced_cached && batch_constant && L.stable_steps >= mo.cache_after ) {
                L.forced_cached = true;
                changed = true;
            }
            forced[(std::size_t)g] = L.forced_cached;
        }

        if ( changed ) {
            materializeEnvelopeMatrix( s.name );
            parameters_are_dirty.store( true );
            bool any_inline_left = false;
            for ( const auto& L : mo.layers )
                if ( !L.last_sig.empty() && !L.forced_cached ) any_inline_left = true;
            PHOENIX::print::info( "Envelope '" + s.name + "': stationary -> "
                                  + ( any_inline_left ? std::string( "partly cached" )
                                                      : std::string( "cached reads" ) ) );
        }
    }
}

void Solver::benchStart( const std::string& name ) {
    if ( !system.benchmarkingActive() ) return;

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

    const auto drain = [&]( size_t base, size_t count, const std::vector<std::string>& labels ) {
        if ( count == 0 ) return;
        dispatcher_->resolveTimestampPairs( unsigned( base ), unsigned( count ), bench_us_ );
        std::map<std::string, double> sums;
        std::map<std::string, int> hits;
        for ( size_t i = 0; i < count && i < labels.size(); ++i ) {
            if ( i >= bench_us_.size() ) break;
            sums[labels[i]] += bench_us_[i] * 1e-6;
            hits[labels[i]]++;
        }
        for ( auto& [n, d] : sums ) {
            TimeIt::addTime( n, d );
            KernelCostStore::recordLaunchesPerStep( n, std::uint32_t( hits[n] ) );
        }
    };

    if ( plan_recorded > 0 ) bench_plan_pairs_ = plan_recorded;

    if ( extra_recorded > 0 ) {
        dispatcher_->synchronizeDevice();
        drain( kPlanSlotPairs, extra_recorded, bench_extra_labels_ );
    }

    if ( bench_plan_pairs_ == 0 ) return;
    const int every = std::max( 1, system.benchmark.every );
    bench_since_read_ += (size_t)std::max( 1, batch_steps_ );
    if ( bench_since_read_ < (size_t)every ) return;
    bench_since_read_ = 0;

    dispatcher_->synchronizeDevice();
    drain( 0, bench_plan_pairs_, bench_plan_labels_ );
}

void Solver::begin( const std::string& name ) {
    benchStart( name );
}

void Solver::end() {
    benchStop();
}

namespace {
/**
 * @brief Whether any kernel body reads the absolute time scalar `t`.
 * A body that references `t` cannot be folded into a batch, because the plan uploads the
 * step-start `t` once and every folded step would see the same value (a stage body reads the
 * stage time `t + w * dt` built from it). `t` is not a kernel-visible scalar, so a body that
 * names it does not compile and this is a guard rather than a reachable path; inline envelopes,
 * which read `t` through their injected helpers, are refused separately by anyEnvelopeInline().
 * @return [bool] `true` when any kernel block or the summation hook references `t`.
 */
bool documentReferencesTime() {
    const System::SystemDocument& doc = System::activeDocument();
    for ( const System::KernelBlock& b : doc.kernels )
        for ( const std::string& s : b.scalars )
            if ( s == "t" ) return true;
    if ( doc.summation )
        for ( const std::string& id : doc.summation->identifiers )
            if ( id == "t" ) return true;
    return false;
}
}

bool Solver::anyHostEnvelopeChain() const {
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() )
        if ( s.envelope && s.envelope->chainNeedsHost() ) return true;
    return false;
}

bool Solver::anyEnvelopeInline() const {
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) {
        if ( !s.envelope ) continue;
        if ( s.envelope->resolvedComputeMode() != Envelope::ComputeMode::Device ) continue;
        if ( s.envelope->isTemporalChain() ) return true;
        const auto it = env_forced_cache_.find( s.name );
        const Envelope& env = *s.envelope;
        for ( int g = 0; g < env.groupSize(); ++g ) {
            bool moving = false;
            for ( int c = 0; c < env.size(); ++c )
                if ( env.group_identifier[(std::size_t)c] == g
                     && c < (int)env.move_kind.size() && env.move_kind[(std::size_t)c] != Envelope::Move::None ) {
                    moving = true;
                    break;
                }
            if ( !moving ) continue;
            const bool forced = it != env_forced_cache_.end() && g < (int)it->second.size() && it->second[(std::size_t)g];
            if ( !forced ) return true;
        }
    }
    return false;
}

int Solver::computeBatchSteps( bool force_fixed_time_step ) {
    if ( system.batch_mode == BatchMode::Off ) return 1;
    if ( force_fixed_time_step ) return 1;
    const bool explicit_batch = system.batch_mode == BatchMode::Fixed;
    const auto refuse = [&]( const char* reason ) {
        if ( explicit_batch && !batch_warning_emitted_ ) {
            batch_warning_emitted_ = true;
            PHOENIX::print::warn( "Batch size " + std::to_string( system.batch_steps ) +
                                  " cannot take effect (" + reason + "); stepping one step at a time." );
        }
        return 1;
    };
    if ( is_adaptive_ && system.use_adaptive_timestep ) return refuse( "adaptive time stepping is on" );
    if ( !batchesFixedSteps() ) return refuse( "the solver does not fold batched steps" );
    if ( system.p.dt <= 0 ) return refuse( "the timestep is not positive" );
    if ( !refined_levels_.empty() ) return refuse( "refined levels are active" );
    if ( system.use_imaginary_time && system.imag_time_amplitude != 0.0 ) return refuse( "imaginary-time propagation is on" );
    if ( system.evaluateStochastic() ) return refuse( "stochastic noise is enabled" );
    if ( system.benchmarkingActive() ) return refuse( "benchmarking is active" );
    if ( system.p.subgrids_columns * system.p.subgrids_rows > 1 ) return refuse( "the run uses more than one subgrid" );
    if ( halo_size_ > 0 ) {
        if ( system.p.periodic_boundary_x || system.p.periodic_boundary_y ) return refuse( "periodic boundaries are in use" );
    }
    if ( documentReferencesTime() ) return refuse( "the kernel body references t" );
    if ( anyEnvelopeInline() ) return refuse( "a time-dependent inline envelope is active" );
    if ( anyHostEnvelopeChain() ) return refuse( "a host-evaluated envelope chain is active" );

    const double t = system.p.t;
    const double dt = system.p.dt;
    const auto steps_time = [&]( double bt, bool is_fft ) -> long long {
        const double s = ( bt - t ) / dt;
        return is_fft ? static_cast<long long>( std::ceil( s - 1e-9 ) )
                      : static_cast<long long>( std::floor( s + 1e-9 ) );
    };

    long long best_steps = steps_time( system.t_max, false );
    bool      best_is_fft = false;
    bool      best_is_iter = false;
    double    best_time = system.t_max;
    long long best_iter = -1;

    const auto consider_time = [&]( double bt, bool is_fft ) {
        if ( bt <= t ) return;
        const long long s = steps_time( bt, is_fft );
        if ( s < 1 ) {
            if ( best_steps > 1 ) {
                best_steps = 1; best_is_fft = is_fft; best_is_iter = false;
                best_time = bt; best_iter = -1;
            }
            return;
        }
        if ( s < best_steps || ( s == best_steps && best_is_fft && !is_fft ) ) {
            best_steps = s; best_is_fft = is_fft; best_is_iter = false;
            best_time = bt; best_iter = -1;
        }
    };
    const auto consider_iter = [&]( long long bi ) {
        if ( bi < 0 ) return;
        const long long s = bi - static_cast<long long>( system.iteration );
        if ( s < 1 ) return;
        if ( s < best_steps || ( s == best_steps && best_is_fft ) ) {
            best_steps = s; best_is_fft = false; best_is_iter = true;
            best_time = -1.0; best_iter = bi;
        }
    };

    if ( next_boundary_time_ > 0.0 ) consider_time( next_boundary_time_, false );
    if ( next_approximate_time_ > 0.0 ) consider_time( next_approximate_time_, true );
    if ( auto ev = system.timeline.peek() ) consider_time( ev->sim_time + system.timeline.time_offset, false );

    if ( system.fftScheduled() && !fft_once_applied_ ) {
        if ( system.fft_cadence.unit == CadenceUnit::Picoseconds )
            consider_time( fft_cached_t_ + system.fft_cadence.value, true );
        else if ( system.fft_cadence.unit == CadenceUnit::Iterations )
            consider_iter( static_cast<long long>( fft_cached_iter_ )
                           + static_cast<long long>( std::ceil( system.fft_cadence.value ) ) );
    }

    if ( next_boundary_iteration_ >= 0 ) consider_iter( next_boundary_iteration_ );

    const long long n_full = best_steps;
    if ( n_full < 1 ) return 1;

    if ( best_time != latched_batch_boundary_ ||
         best_iter != latched_batch_iter_boundary_ ||
         best_is_iter != latched_batch_is_iter_ ) {
        latched_batch_boundary_ = best_time;
        latched_batch_iter_boundary_ = best_iter;
        latched_batch_is_iter_ = best_is_iter;
        if ( system.batch_mode == BatchMode::Fixed ) {
            latched_batch_steps_ = int( std::min<long long>( system.batch_steps, kMaxBatchSteps ) );
        } else {
            int cand = int( std::min<long long>( kMaxBatchSteps, n_full ) );
            int d = cand;
            while ( d > 1 && ( n_full % d ) != 0 ) --d;
            latched_batch_steps_ = ( 2 * d >= cand ) ? d : cand;
        }
    }

    int K = latched_batch_steps_;
    if ( K < 1 ) return 1;
    if ( static_cast<long long>( K ) > n_full ) K = int( n_full );
    return std::max( 1, K );
}

bool Solver::iterate( bool force_fixed_time_step ) {
    {
        auto& sched = system.dt_schedule;
        while ( dt_schedule_index_ < (int)sched.size() &&
                system.p.t >= sched[dt_schedule_index_].first - EventTimeline::landingTolerance( sched[dt_schedule_index_].first ) ) {
            system.p.dt = sched[dt_schedule_index_].second;
            dt_schedule_index_++;
        }
    }

    if ( system.use_adaptive_timestep && system.use_adaptive_timestep != is_adaptive_ ) {
        PHOENIX::print::warn( "Cannot use variable time step with this solver." );
        system.use_adaptive_timestep = false;
    }

    if ( system.p.t >= system.t_max )
        return false;

    PHOENIX::Bench::current() = system.benchmarkingActive() ? this : nullptr;
    bench_plan_idx_ = 0;
    bench_extra_idx_ = 0;

    regenerateRegenMatrices();

    const int batch = computeBatchSteps( force_fixed_time_step );
    if ( force_fixed_time_step ) ++forced_single_steps_;
    if ( batch != batch_steps_ || Type::uint32( batch ) != dispatcher_->planBatchSteps() ) {
        ++batch_plan_changes_;
        batch_steps_ = batch;
        dispatcher_->setPlanBatchSteps( Type::uint32( batch ) );
        parameters_are_dirty.store( true );
    }

    updateKernelTime();
    updateEnvelopeMotion();
    refreshHostEnvelopeChains();
    syncRefinedLevelTimes();

    const Type::real step_start = system.p.t;
    step_dt_ = system.p.dt;
    step( system.use_adaptive_timestep && !force_fixed_time_step );
    system.p.t = step_start + step_dt_ * Type::real( batch_steps_ );
    if ( system.use_imaginary_time && system.imag_time_amplitude != 0.0 )
        normalizeImaginaryTimePropagation();

    system.iteration += Type::uint32( batch_steps_ );

    if ( system.fftScheduled() && !fft_once_applied_ ) {
        bool due = false;
        switch ( system.fft_cadence.unit ) {
            case CadenceUnit::Iterations:
                due = ( Type::real( system.iteration ) - Type::real( fft_cached_iter_ ) ) >= system.fft_cadence.value;
                break;
            case CadenceUnit::Picoseconds:
                due = ( system.p.t - fft_cached_t_ ) >= system.fft_cadence.value;
                break;
            case CadenceUnit::Seconds: {
                const auto now = std::chrono::steady_clock::now();
                if ( !fft_wall_initialized_ ) { fft_cached_wall_ = now; fft_wall_initialized_ = true; }
                due = std::chrono::duration<double>( now - fft_cached_wall_ ).count() >= system.fft_cadence.value;
                break;
            }
        }
        if ( due ) {
            fft_cached_t_ = system.p.t;
            fft_cached_iter_ = system.iteration;
            fft_cached_wall_ = std::chrono::steady_clock::now();
            applyFFTFilter( true );
            if ( system.fft_cadence.once ) fft_once_applied_ = true;
        }
    }

    benchFlush();

    DeviceMatrixBase::state_generation.fetch_add( 1, std::memory_order_relaxed );

    return true;
}

void Solver::regenerateRegenMatrices() {
    if ( !system.evaluateStochastic() ) return;

    const Type::real sqrt_dt = std::sqrt( system.p.dt );

    Compute::Device::NoiseRequest req;
    req.type               = Compute::Device::noiseTypeFromString( system.noise_type );
    req.width              = system.p.N_c;
    req.height             = system.p.N_r;
    req.correlation_length = system.noise_correlation_length;
    req.dx                 = system.p.dx;
    req.dy                 = system.p.dy;

    for ( const MatrixContainer::RegenField& rf : matrix.regenFields() ) {
        if ( !rf.grid || !rf.full ) continue;
        const Type::real amp = system.regenScale( rf.name ) * sqrt_dt;
        rng_->generateNoise( rf.full->getDevicePtr( 0 ), system.p.N2,
                             rf.full->deviceElemType(), amp, amp, req );
        rf.grid->toSubgrids( rf.full->getDevicePtr( 0 ) );
        if ( system.p.halo_size > 0 )
            dispatcher().synchronizeHalos( 0, rf.grid->getSubgridDevicePtrs(),
                                           rf.grid->deviceElemType() );
    }
}

bool Solver::adaptTimeStep( const Type::real power, bool use_discrete_update_steps ) {
    constexpr Type::real safety       = 0.9;
    constexpr Type::real min_factor   = 0.2;
    constexpr Type::real max_factor   = 5.0;

    auto [normalization_factor, integrated_error] = dispatcher().fetchErrorNorms();
    if ( normalization_factor <= Type::real( 0 ) ) normalization_factor = Type::real( 1 );

    Type::real error = std::sqrt( std::abs( integrated_error / normalization_factor ) );
    Type::real dh;
    if ( !std::isfinite( error ) ) {
        if ( !adaptive_nonfinite_warned_ ) {
            adaptive_nonfinite_warned_ = true;
            PHOENIX::print::warn(
                "Adaptive error estimate is not finite: the solution has diverged or the step is far above the "
                "scheme's stability limit. Shrinking dt and retrying; if this repeats the run is lost." );
        }
        error = std::numeric_limits<Type::real>::max();
        dh    = min_factor;
    } else {
        const Type::real ratio = system.tolerance / Math::max( std::numeric_limits<Type::real>::min(), error );
        dh = std::clamp<Type::real>( safety * std::pow<Type::real>( ratio, Type::real( power ) ), min_factor, max_factor );
    }

    const Type::real floor = system.dt_min;
    const bool       was_at_floor = floor > Type::real( 0 ) && system.p.dt <= floor * ( Type::real( 1 ) + 1e-12 );

    Type::real new_dt = std::min( system.p.dt * dh, system.dt_max );
    if ( new_dt < system.dt_min ) {
        new_dt = system.dt_min;
    }
    system.p.dt = new_dt;

    if ( error <= system.tolerance ) {
        return true;
    }
    if ( was_at_floor ) {
        if ( !adaptive_floor_warned_ ) {
            adaptive_floor_warned_ = true;
            PHOENIX::print::warn(
                "Adaptive timestep reached its minimum (" + PHOENIX::CLIO::to_str( floor )
                + ") while the relative error was still " + PHOENIX::CLIO::to_str( error )
                + " > tolerance " + PHOENIX::CLIO::to_str( system.tolerance )
                + "; accepting the step at the floor so the run can progress. "
                  "Loosen the tolerance or lower --solver ... adaptive min for the requested accuracy." );
        }
        return true;
    }

    ++adaptive_rejected_steps_;
    updateKernelTime();
    return false;
}

void Solver::reseedRandomNumberGenerator( Type::uint32 seed ) {
    system.random_seed = seed;
    rng_->reseed( seed );
}

std::uint64_t Solver::rngStep() const {
    return rng_ ? rng_->deviceStep() : 0;
}

void Solver::setRngStep( std::uint64_t step ) {
    if ( rng_ ) rng_->setDeviceStep( step );
}

void Solver::clearRandomNumberBuffer() {
    for ( const MatrixContainer::RegenField& rf : matrix.regenFields() ) {
        if ( rf.grid ) rf.grid->zeroDevice();
        if ( rf.full ) rf.full->zeroDevice();
    }
}

void Solver::setRngEngine( const std::string& engine ) {
    system.rng_engine = engine;
    rng_ = dispatcher_->getRNG();
    rng_->reseed( system.random_seed );
}

void Solver::drainMatricesToHost() {
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        c.current->deviceToHostSync( 0, true );
        c.buffer->deviceToHostSync( 0, true );
    }
    dispatcher().synchronizeDevice();
}

void Solver::restoreMatricesFromHost() {
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        auto restore = [&]( DeviceMatrix<Type::complex>& m ) {
            m.hostToDeviceSync( 0, false );
            dispatcher().synchronizeHalos( 0, m.getSubgridDevicePtrs(), m.deviceElemType() );
        };
        restore( *c.current );
        restore( *c.buffer );
    }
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

    PHOENIX::print::info( "Migrating backend '" + target_backend + "' (round-trip via host mirror)" );
    drainMatricesToHost();
    dispatcher().invalidate();
    restoreMatricesFromHost();
    return true;
}

}
