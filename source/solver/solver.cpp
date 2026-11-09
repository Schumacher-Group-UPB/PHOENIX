#include <omp.h>
#include <limits>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <sstream>

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "system/change_timeline.hpp"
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
const std::map<std::string, std::vector<bool>>& solverForcedCachedLayers( const Solver& solver ) {
    return solver.env_forced_cache_;
}

Solver::Solver( SystemParameters& system )
    : system( system ), filehandler( system.filehandler ), dispatcher_( makeDispatcher( system.backend, *this ) ), fft_( dispatcher_->getFFT() ), rng_( dispatcher_->getRNG() ) {
    // Pick the per-subgrid execution strategy from the run's mode. `fused` is
    // rejected here too (the factory gates it earlier with a scheme-aware
    // message) so a directly constructed solver can never run a mode it cannot
    // honour. Uses dispatcher_, which the initializer list has already built.
    execution_strategy_ = makeExecutionStrategy( system.execution_mode, *dispatcher_ );
    rng_->reseed( system.random_seed );
    PHOENIX::print::trace( "Solver constructed (backend='" + system.backend + "', iterator='" + system.iterator + "')" );
}

Solver::~Solver() {
    // Order matters: everything allocated from the backend device must go before
    // the dispatcher that owns the device. Members are destroyed after this body
    // runs, and dispatcher_ is declared first precisely so it is destroyed last
    // (see solver.hpp) — but the static staging cache belongs to no member at
    // all, so it has to be released explicitly here.
    PHOENIX::print::trace( "Solver destroying; releasing shared staging buffers" );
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
        // One amplitude element per envelope group; refreshed every step in
        // updateKernelTime() (a live envelope edit can change the group count).
        ta.group_count = ta.envelope ? std::size_t( ta.envelope->groupSize() ) : 0;
        dev_temporal_amplitudes.push_back( std::move( ta ) );
    }
    // Tag every amplitude buffer with the run's complex ceiling up front. A
    // temporal slot that is not configured stays empty (count 0, no
    // allocation), but the emitted kernel still declares its `<slot>_amp`
    // bindings, so the element size has to match the kernel's resolved type or
    // the KernelArgList cross-check rejects the binding (fp64 runs with any
    // unconfigured temporal slot: fp64 tag 8 vs complex64 16). A later
    // updateKernelTime() re-allocates a non-empty slot with its real count.
    const DSL::VectorType osc_type = system.precision == DSL::PrecisionCeiling::FP64
                                         ? DSL::VectorType::Complex64
                                         : DSL::VectorType::Complex32;
    for ( auto& ta : dev_temporal_amplitudes ) {
        ta.amp.setElementType( osc_type );
        ta.amp_next.setElementType( osc_type );
    }
}

const TaggedDeviceBuffer* Solver::temporalAmplitude( const std::string& slot ) const {
    for ( const auto& ta : dev_temporal_amplitudes )
        if ( ta.slot == slot ) return &ta.amp;
    return nullptr;
}

std::size_t Solver::temporalAmplitudeCount( const std::string& slot ) const {
    // The per-step group count, not the buffer's batch-sliced element count.
    for ( const auto& ta : dev_temporal_amplitudes )
        if ( ta.slot == slot ) return ta.group_count;
    return 0;
}

void Solver::updateEnvelopeMotion() {
    const int B = std::max( 1, batch_steps_ );
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) {
        if ( !s.envelope ) continue;
        Envelope& env = *s.envelope;
        // Auto slots only, and only while something actually moves.
        // Only `auto` participates in adaptive caching; an explicit mode (or one
        // normalised to device because the slot moves) is already decided.
        if ( env.resolvedComputeMode() != Envelope::ComputeMode::Auto ) continue;
        if ( !env.hasMove() || env.cache_after_steps <= 0 ) continue;

        const int ng = env.groupSize();
        auto& mo = env_motion_[s.name];
        mo.cache_after = env.cache_after_steps;
        if ( (int)mo.layers.size() != ng ) mo.layers.assign( (std::size_t)ng, EnvelopeMotionLayer{} );

        auto& forced = env_forced_cache_[s.name];
        forced.assign( (std::size_t)ng, false );

        bool changed = false;
        // Motion signature of a layer's moving terms at time `tb`.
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
            // The MOVING terms of this layer.
            std::vector<int> moves;
            for ( int c = 0; c < env.size(); ++c ) {
                if ( c >= (int)env.group_identifier.size() || env.group_identifier[(std::size_t)c] != g ) continue;
                const Envelope::Move mk = c < (int)env.move_kind.size() ? env.move_kind[(std::size_t)c] : Envelope::Move::None;
                if ( mk != Envelope::Move::None ) moves.push_back( c );
            }
            if ( moves.empty() ) continue; // static layer: already on the cached path

            EnvelopeMotionLayer& L = mo.layers[(std::size_t)g];
            // A layer may be cached only when its spatial profile is constant
            // across the WHOLE recorded batch: the fill uses the batch-start
            // time, and the batch executes every step in between.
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
            // Fill the now-cached layers before the kernel switches to reading
            // them, then re-record (the emitted kernel changes).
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
    // needs a device sync, so the readback cadence IS the sampling rate; every
    // other step is an untouched replay. Count SIMULATED steps, not calls: a
    // batched iterate() advances `batch_steps_` steps, and counting calls would
    // make `--benchmark every` wait many times too long (an empty breakdown on a
    // short run).
    if ( bench_plan_pairs_ == 0 ) return;
    const int every = std::max( 1, system.benchmark.every );
    bench_since_read_ += (size_t)std::max( 1, batch_steps_ );
    if ( bench_since_read_ < (size_t)every ) return;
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

namespace {
// A kernel body that references the absolute time `t` cannot be folded into a
// batch: the plan uploads the batch-start t once, so every folded step would see
// the same t. The GP bodies do not use t (envelopes are host-evaluated), so this
// is normally false; a custom system that does use it simply stays un-batched.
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
} // namespace

bool Solver::anyEnvelopeChain() const {
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() )
        if ( s.envelope && s.envelope->isChain() ) return true;
    return false;
}

bool Solver::anyEnvelopeInline() const {
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) {
        if ( !s.envelope ) continue;
        if ( s.envelope->resolvedComputeMode() != Envelope::ComputeMode::Device ) continue;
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

int Solver::computeBatchSteps( bool force_fixed_time_step ) {    // --solver batch nobatch / batch 0.
    if ( system.batch_mode == BatchMode::Off ) return 1;
    // A caller-forced fixed step must land on an exact time: single step, and
    // silent (it is an internal decision, not the user's batch request failing).
    if ( force_fixed_time_step ) return 1;
    // An explicit `--solver batch N` that cannot take effect would otherwise
    // step one at a time with no explanation: say so once, naming the reason.
    const bool explicit_batch = system.batch_mode == BatchMode::Fixed;
    const auto refuse = [&]( const char* reason ) {
        if ( explicit_batch && !batch_warning_emitted_ ) {
            batch_warning_emitted_ = true;
            PHOENIX::print::warn( "Batch size " + std::to_string( system.batch_steps ) +
                                  " cannot take effect (" + reason + "); stepping one step at a time." );
        }
        return 1;
    };
    // Anything with a per-step host action or a variable dt stays un-batched.
    if ( is_adaptive_ && system.use_adaptive_timestep ) return refuse( "adaptive time stepping is on" );
    // The batched plan advances the state k steps per iterate() call only when
    // step() drives the dispatcher's recorded sequence. A scheme with its own
    // step body (SSFM) runs exactly one step, so batching would advance `t` by
    // k*dt while the state moves dt.
    if ( !batchesFixedSteps() ) return refuse( "the solver does not fold batched steps" );
    if ( system.p.dt <= 0 ) return refuse( "the timestep is not positive" );
    if ( system.use_imaginary_time && system.imag_time_amplitude != 0.0 ) return refuse( "imaginary-time propagation is on" );
    if ( system.evaluateStochastic() ) return refuse( "stochastic noise is enabled" );
    if ( system.benchmarkingActive() ) return refuse( "benchmarking is active" );
    if ( !system.dt_schedule.empty() ) return refuse( "a dt schedule is in use" );
    // Subgrid halo rings are exchanged once at the plan head, so only a
    // single-subgrid run can chain steps (the fused default is 1x1).
    if ( system.p.subgrids_columns * system.p.subgrids_rows > 1 ) return refuse( "the run uses more than one subgrid" );
    if ( system.p.periodic_boundary_x || system.p.periodic_boundary_y ) return refuse( "periodic boundaries are in use" );
    if ( system.p.boundary_x.isAbsorber() || system.p.boundary_y.isAbsorber() )
        return refuse( "an absorbing boundary must be applied every step" );
    if ( documentReferencesTime() ) return refuse( "the kernel body references t" );
    // An inline (moving) envelope uses the batch-start `t` for its movement, so
    // only single steps keep the spatial movement exact. Resumes once cached.
    if ( anyEnvelopeInline() ) return refuse( "an inline (moving) envelope is active" );
    // A chain is host-evaluated once per step; one matrix cannot represent
    // several different times inside a batched plan.
    if ( anyEnvelopeChain() ) return refuse( "a chained envelope is active" );

    // Nearest boundary, in STEPS from the current state, across both time-valued
    // and iteration-valued boundaries. A time boundary may be landed (floor:
    // output/t_max/timeline) or crossed (ceil: the ps FFT cadence, which runs the
    // filter once t passes it). An iteration boundary is always landed exactly.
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
            // The boundary is closer than one full step. Do NOT ignore it and
            // batch to t_max: stop after this one step so the session can
            // service the channel (overshooting by <= one step is the
            // documented non-`exactly` behaviour).
            if ( best_steps > 1 ) {
                best_steps = 1; best_is_fft = is_fft; best_is_iter = false;
                best_time = bt; best_iter = -1;
            }
            return;
        }
        // Non-FFT boundaries win ties: they must be LANDED, not merely crossed.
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

    // Landed time boundaries.
    if ( next_boundary_time_ > 0.0 ) consider_time( next_boundary_time_, false );
    if ( auto ev = system.timeline.peek() ) consider_time( ev->sim_time + system.timeline.time_offset, false );

    // FFT boundaries. The walltime unit is unknowable, so it sets none (the
    // filter is applied after a batch finishes, overshooting by <= one batch).
    // A `once` filter that already fired is not a boundary any more.
    if ( system.fftScheduled() && !fft_once_applied_ ) {
        if ( system.fft_cadence.unit == CadenceUnit::Picoseconds )
            consider_time( fft_cached_t_ + system.fft_cadence.value, true );
        else if ( system.fft_cadence.unit == CadenceUnit::Iterations )
            consider_iter( static_cast<long long>( fft_cached_iter_ )
                           + static_cast<long long>( std::ceil( system.fft_cadence.value ) ) );
    }

    // Caller (output / analysis) iteration boundary.
    if ( next_boundary_iteration_ >= 0 ) consider_iter( next_boundary_iteration_ );

    const long long n_full = best_steps;
    if ( n_full < 1 ) return 1;

    // Choose the batch length ONCE per interval (when the boundary changes) and
    // hold it, so the plan's block count is stable for the whole interval and it
    // is not re-recorded every step. The choice divides the FULL interval, not
    // the shrinking remainder (which would pick a different divisor each batch).
    if ( best_time != latched_batch_boundary_ ||
         best_iter != latched_batch_iter_boundary_ ||
         best_is_iter != latched_batch_is_iter_ ) {
        latched_batch_boundary_ = best_time;
        latched_batch_iter_boundary_ = best_iter;
        latched_batch_is_iter_ = best_is_iter;
        if ( system.batch_mode == BatchMode::Fixed ) {
            latched_batch_steps_ = int( std::min<long long>( system.batch_steps, kMaxBatchSteps ) );
        } else {
            // Auto: largest batch <= min(cap, interval) that DIVIDES the interval,
            // so every batch lands exactly and the interval needs no tail.
            int cand = int( std::min<long long>( kMaxBatchSteps, n_full ) );
            int d = cand;
            while ( d > 1 && ( n_full % d ) != 0 ) --d;
            latched_batch_steps_ = ( d <= 1 ) ? cand : d;
        }
    }

    int K = latched_batch_steps_;
    if ( K < 1 ) return 1;
    if ( static_cast<long long>( K ) > n_full ) K = int( n_full ); // never cross
    return std::max( 1, K );
}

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
        PHOENIX::print::warn( "Cannot use variable time step with this solver." );
        system.use_adaptive_timestep = false;
    }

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
    // step. This stays outside the recorded plan and is a no-op when no regen
    // guard is active.
    regenerateRegenMatrices();

    // Fold up to kMaxBatchSteps fixed steps into the recorded plan: one GPU
    // submission then advances the state that many steps, amortizing the
    // driver's per-submit latency. Capped so no output, FFT, dt-schedule or
    // timeline boundary is crossed; when the length changes, re-record.
    const int batch = computeBatchSteps( force_fixed_time_step );
    if ( batch != batch_steps_ || Type::uint32( batch ) != dispatcher_->planBatchSteps() ) {
        batch_steps_ = batch;
        dispatcher_->setPlanBatchSteps( Type::uint32( batch ) );
        parameters_are_dirty.store( true );
    }

    updateKernelTime();
    updateEnvelopeMotion();
    // An operator-chain slot is materialized at the step's start time, exactly
    // like the kernel's `t` scalar (movement uses the same reference).
    refreshChainEnvelopes();

    system.p.t = system.p.t + system.p.dt * Type::real( batch_steps_ );

    step( system.use_adaptive_timestep && !force_fixed_time_step );
    if ( system.use_imaginary_time && system.imag_time_amplitude != 0.0 )
        normalizeImaginaryTimePropagation();

    system.iteration += Type::uint32( batch_steps_ );

    // FFT filter cadence. The unit decides the trigger: iterations, sim time, or
    // wall-clock time. The walltime path seeds its marker on first use so a huge
    // first (JIT-warm-up) step does not fire the filter retroactively. A `once`
    // cadence fires at its first due step and is then latched off.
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
            // `once`: latch so the filter never re-applies later in the run.
            if ( system.fft_cadence.once ) fft_once_applied_ = true;
        }
    }

    // Drains the plan's timestamps into TimeIt, but only every --benchmark every
    // steps: the readback needs a device sync. No-op when idle.
    benchFlush();

    // A completed batch is a new device-state generation: every host-mirror
    // consumer then shares at most one download (DeviceMatrix::ensureHostCurrent).
    DeviceMatrixBase::state_generation.fetch_add( 1, std::memory_order_relaxed );

    return true;
}

void Solver::regenerateRegenMatrices() {
    if ( !system.evaluateStochastic() ) return;

    // A `& regen` matrix re-evaluates its init layers every iteration, but only
    // while its guard is active. The only bound regen matrices are the
    // RNG-backed noise fields (the GP bodies call theirs `dW`). Regeneration is
    // deliberately outside the recorded plan. Driven by the resolved regen
    // field list, so the field's declared name is irrelevant; each field's
    // amplitude is its declared `scale <param>` (1.0 without one) times sqrt(dt).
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
        // Generate the WHOLE-grid noise field, then scatter it into the
        // per-subgrid buffers. Generating on the full grid keeps correlated
        // noise continuous across subgrid boundaries, and the per-subgrid
        // scatter gives every subgrid an independent slice. Halos are
        // synchronized from neighbours afterwards, exactly like the
        // wavefunction.
        rng_->generateNoise( rf.full->getDevicePtr( 0 ), system.p.N2,
                             rf.full->deviceElemType(), amp, amp, req );
        rf.grid->toSubgrids( rf.full->getDevicePtr( 0 ) );
        if ( system.p.halo_size > 0 )
            dispatcher().synchronizeHalos( 0, rf.grid->getSubgridDevicePtrs(),
                                           rf.grid->deviceElemType() );
    }
}

bool Solver::adaptTimeStep( const Type::real power, bool use_discrete_update_steps ) {
    // The error norm (errorK) accumulates over every non-excluded state
    // component, so the denominator sums the same components' step buffers.
    Type::real normalization_factor = 0.0;
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( c.error_exclude ) continue;
        normalization_factor += c.buffer->norm();
    }
    if ( normalization_factor <= Type::real( 0 ) ) normalization_factor = Type::real( 1 );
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

    // Was THIS attempted step already at the floor? If so, rejecting it can
    // never help: the next attempt would use the same dt and produce the same
    // error, so the rejection loop below would spin forever (e.g. a rough
    // `--initRandom` field at very tight `adaptive tol`). Accept such a step
    // and warn once; a tiny floor is a user-set accuracy/robustness trade.
    const Type::real floor = system.dt_min;
    const bool       was_at_floor = floor > Type::real( 0 ) && system.p.dt <= floor * ( Type::real( 1 ) + 1e-12 );

    Type::real new_dt = std::min( system.p.dt * dh, system.dt_max );
    if ( new_dt < system.dt_min ) {
        new_dt = system.dt_min;
    }
    system.p.dt = new_dt;
    
    updateKernelTime();

    if (final_error < system.tolerance) {
        return true;
    }
    if ( was_at_floor ) {
        if ( !adaptive_floor_warned_ ) {
            adaptive_floor_warned_ = true;
            PHOENIX::print::warn(
                "Adaptive timestep reached its minimum (" + PHOENIX::CLIO::to_str( floor )
                + ") while the scaled error was still " + PHOENIX::CLIO::to_str( final_error )
                + " > tolerance " + PHOENIX::CLIO::to_str( system.tolerance )
                + "; accepting the step at the floor so the run can progress. "
                  "Loosen the tolerance or lower --solver ... adaptive min for the requested accuracy." );
        }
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
    // The buffers are only constructed for active regen noise fields; without
    // one there is nothing to clear.
    for ( const MatrixContainer::RegenField& rf : matrix.regenFields() ) {
        if ( rf.grid ) rf.grid->zeroDevice();
        if ( rf.full ) rf.full->zeroDevice();
    }
}

void Solver::setRngEngine( const std::string& engine ) {
    system.rng_engine = engine;
    rng_ = dispatcher_->getRNG(); // reads system.rng_engine
    rng_->reseed( system.random_seed );
}

void Solver::drainMatricesToHost() {
    // Iterate the declared state components (current + buffer) instead of
    // naming GP matrices. The active slot set already encodes the
    // component gating is already encoded in the resolved StateComponent list.
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        c.current->deviceToHostSync( 0, /*keep_host=*/true );
        c.buffer->deviceToHostSync( 0, /*keep_host=*/true );
    }
    // Neutral verb, not cudaDeviceSynchronize: drain/restore is the backend
    // MIGRATION path, so it must work on whichever backend is currently live.
    dispatcher().synchronizeDevice();
}

void Solver::restoreMatricesFromHost() {
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        auto restore = [&]( DeviceMatrix<Type::complex>& m ) {
            m.hostToDeviceSync( 0, /*keep_host=*/false );
            dispatcher().synchronizeHalos( 0, m.getSubgridDevicePtrs(), m.deviceElemType() );
        };
        restore( *c.current );
        restore( *c.buffer );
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
    for ( const MatrixContainer::StateComponent& c : matrix.components() )
        c.current->swap( *c.buffer );
}

} // namespace PHOENIX