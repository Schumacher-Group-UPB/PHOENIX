#include "session/simulation_session.hpp"

#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <variant>

#include "core/types.hpp"
#include "compute/device.hpp"
#include "misc/benchmark_export.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/kernel_cost.hpp"
#include "misc/timeit.hpp"
#include "solver/solver.hpp"
#include "solver/solver_factory.hpp"
#include "system/change_timeline.hpp"
#include "system/filehandler.hpp"
#include "system/phoenix_project.hpp"
#include "system/phoenix_resume.hpp"
#include "system/run_manifest.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {

namespace {

// Builds a SystemParameters from a runstring, the way bench_harness.cpp builds
// one per spec line: argv[0] is the (ignored) program name, the tokens follow.
// A relaunch always goes through here rather than re-initializing an existing
// instance, because SystemParameters::init() is only a partial reset.
std::unique_ptr<SystemParameters> makeSystem( const std::vector<std::string>& tokens ) {
    std::vector<std::string> args;
    args.reserve( tokens.size() + 1 );
    args.push_back( "phoenix" );
    for ( const auto& t : tokens ) args.push_back( t );

    std::vector<char*> argv;
    argv.reserve( args.size() );
    for ( auto& a : args ) argv.push_back( a.data() );

    return std::make_unique<SystemParameters>( (int)argv.size(), argv.data() );
}

// Resolves a headless analysis matrix name (GUI label, member name, or alias)
// to a solver matrix's aggregated host data. Called under the display mutex by
// the AnalysisEngine while the solver thread holds it, so the device->host sync
// and group summation are safe.
class SolverMatrixSource final : public PHOENIX::Analysis::MatrixSource {
   public:
    explicit SolverMatrixSource( PHOENIX::Solver& solver ) : solver_( solver ) {}

    bool resolve( const std::string& name, PHOENIX::Analysis::MatrixSlice& out ) const override {
        // Resolve by declared name or on-disk output name against the registry;
        // no name-shape heuristics (works for any declared matrix and any number
        // of state components).
        MatrixContainer::SlotHandle h = solver_.matrix.handleForOutput( name );
        if ( !h.bound ) return false;
        if ( h.complex_mat ) return fill( *h.complex_mat, out );
        if ( h.real_mat ) return fill( *h.real_mat, out );
        return false;
    }

    double physLenX() const override { return (double)solver_.system.p.L_x; }
    double physLenY() const override { return (double)solver_.system.p.L_y; }

    // Device-side min/max (|z|^2, Re, Im) + mean |z| via the reduce maps, so the
    // stats channel never needs a full host mirror.
    bool stats( const std::string& name, PHOENIX::Analysis::MatrixStatsFrame& out ) const override {
        if ( auto* c = pickComplex( name ) ) return fillStats( *c, out );
        if ( auto* r = pickReal( name ) ) return fillStats( *r, out );
        return false;
    }
    bool supportsStats( const std::string& name ) const override {
        return pickComplex( name ) != nullptr || pickReal( name ) != nullptr;
    }

    // Device single-element read for a point track (no full-matrix download).
    bool samplePoint( const std::string& name, int col, int row,
                      bool& is_complex, PHOENIX::Analysis::ScalarComponents& out ) const override {
        if ( col < 0 || row < 0 ) return false;
        if ( auto* c = pickComplex( name ) ) {
            Type::complex v;
            if ( !c->extractPoint( (Type::uint32)col, (Type::uint32)row, v ) ) return false;
            is_complex = true;
            out = PHOENIX::Analysis::decomposeComplex( v );
            return true;
        }
        if ( auto* r = pickReal( name ) ) {
            Type::real v;
            if ( !r->extractPoint( (Type::uint32)col, (Type::uint32)row, v ) ) return false;
            is_complex = false;
            out = PHOENIX::Analysis::decomposeReal( (float)v );
            return true;
        }
        return false;
    }

    // Device line read for a cut track (one gather + a compact download).
    bool sampleCut( const std::string& name, int axis, int index, int /*len*/,
                    bool& is_complex, std::vector<float>& abs_f, std::vector<float>& re_f,
                    std::vector<float>& im_f, std::vector<float>& arg_f ) const override {
        if ( index < 0 ) return false;
        Type::host_vector<Type::complex> cv;
        Type::host_vector<Type::real>    rv;
        if ( auto* c = pickComplex( name ) ) {
            cv = c->extractLine( axis, (Type::uint32)index );
            is_complex = true;
        } else if ( auto* r = pickReal( name ) ) {
            rv = r->extractLine( axis, (Type::uint32)index );
            is_complex = false;
        } else {
            return false;
        }
        const size_t n = is_complex ? cv.size() : rv.size();
        if ( n == 0 ) return false;
        abs_f.resize( n ); re_f.resize( n ); im_f.resize( n ); arg_f.resize( n );
        for ( size_t i = 0; i < n; ++i ) {
            const PHOENIX::Analysis::ScalarComponents comp =
                is_complex ? PHOENIX::Analysis::decomposeComplex( cv[i] )
                           : PHOENIX::Analysis::decomposeReal( (float)rv[i] );
            abs_f[i] = comp.abs; re_f[i] = comp.re; im_f[i] = comp.im; arg_f[i] = comp.arg;
        }
        return true;
    }

    // Batched device point read: every coordinate of one matrix in a single
    // gather + readback (E1 subplan 02).
    bool samplePointsBatch( const std::string& name,
                            const std::vector<std::pair<int, int>>& coords,
                            bool& is_complex,
                            std::vector<PHOENIX::Analysis::ScalarComponents>& out ) const override {
        for ( const auto& coord : coords )
            if ( coord.first < 0 || coord.second < 0 ) return false;
        std::vector<std::pair<Type::uint32, Type::uint32>> pts;
        pts.reserve( coords.size() );
        for ( const auto& coord : coords ) pts.emplace_back( (Type::uint32)coord.first, (Type::uint32)coord.second );

        if ( auto* c = pickComplex( name ) ) {
            std::vector<Type::complex> vals;
            if ( !c->extractPoints( pts, vals ) ) return false;
            out.resize( vals.size() );
            for ( size_t i = 0; i < vals.size(); ++i ) out[i] = PHOENIX::Analysis::decomposeComplex( vals[i] );
            is_complex = true;
            return true;
        }
        if ( auto* r = pickReal( name ) ) {
            std::vector<Type::real> vals;
            if ( !r->extractPoints( pts, vals ) ) return false;
            out.resize( vals.size() );
            for ( size_t i = 0; i < vals.size(); ++i ) out[i] = PHOENIX::Analysis::decomposeReal( (float)vals[i] );
            is_complex = false;
            return true;
        }
        return false;
    }

    // Batched device line read: every (axis,index) slice of one matrix in a
    // single gather + readback.
    bool sampleCutsBatch( const std::string& name,
                          const std::vector<std::pair<int, int>>& slices,
                          bool& is_complex,
                          std::vector<PHOENIX::Analysis::CutSamples>& out ) const override {
        if ( auto* c = pickComplex( name ) ) {
            std::vector<Type::host_vector<Type::complex>> frames;
            if ( !c->extractLines( slices, frames ) ) return false;
            out.resize( frames.size() );
            for ( size_t i = 0; i < frames.size(); ++i ) packCut( frames[i], out[i] );
            is_complex = true;
            return true;
        }
        if ( auto* r = pickReal( name ) ) {
            std::vector<Type::host_vector<Type::real>> frames;
            if ( !r->extractLines( slices, frames ) ) return false;
            out.resize( frames.size() );
            for ( size_t i = 0; i < frames.size(); ++i ) packCut( frames[i], out[i] );
            is_complex = false;
            return true;
        }
        return false;
    }

   private:
    template <typename U>
    static void packCut( const Type::host_vector<U>& frame, PHOENIX::Analysis::CutSamples& out ) {
        out.abs.resize( frame.size() ); out.re.resize( frame.size() );
        out.im.resize( frame.size() );  out.arg.resize( frame.size() );
        for ( size_t i = 0; i < frame.size(); ++i ) {
            PHOENIX::Analysis::ScalarComponents comp;
            if constexpr ( std::is_same_v<U, Type::complex> )
                comp = PHOENIX::Analysis::decomposeComplex( frame[i] );
            else
                comp = PHOENIX::Analysis::decomposeReal( (float)frame[i] );
            out.abs[i] = comp.abs; out.re[i] = comp.re; out.im[i] = comp.im; out.arg[i] = comp.arg;
        }
    }

    template <typename T>
    bool fill( const PHOENIX::DeviceMatrix<T>& dm, PHOENIX::Analysis::MatrixSlice& out ) const {
        if ( dm.getTotalSize() == 0 ) return false;
        out.is_complex = std::is_same_v<T, Type::complex>;
        auto& nonconst = const_cast<PHOENIX::DeviceMatrix<T>&>( dm );
        // The host analysis/observable path needs the mirror retained and
        // current. ensureHostCurrent() downloads at most once per generation and
        // keeps the mirror; a multi-group envelope matrix is summed instead.
        nonconst.syncDisplayAggregate();
        const auto& v = nonconst.getDisplayData();
        if ( v.empty() ) return false;
        out.cdata = out.is_complex ? reinterpret_cast<const Type::complex*>( v.data() ) : nullptr;
        out.rdata = out.is_complex ? nullptr : reinterpret_cast<const Type::real*>( v.data() );
        out.n     = v.size();
        out.n_c   = (int)solver_.system.p.N_c;
        out.n_r   = (int)solver_.system.p.N_r;
        return true;
    }

    // Registry-driven resolution: the declared name (or on-disk output name)
    // maps to its concrete typed storage. No name-shape heuristics.
    PHOENIX::DeviceMatrix<Type::complex>* pickComplex( const std::string& raw ) const {
        return solver_.matrix.handleForOutput( raw ).complex_mat;
    }
    PHOENIX::DeviceMatrix<Type::real>* pickReal( const std::string& raw ) const {
        return solver_.matrix.handleForOutput( raw ).real_mat;
    }
    template <typename T>
    static bool fillStats( PHOENIX::DeviceMatrix<T>& dm, PHOENIX::Analysis::MatrixStatsFrame& out ) {
        if ( dm.getTotalSize() == 0 ) return false;
        if ( dm.supportsStats() ) {
            // Fused stats: one reduction pair + one readback per subgrid instead
            // of the four independent min/max/|z| reductions (E1 D-E1-3).
            const PHOENIX::Reduce::Stats s = dm.stats();
            out.max_abs2 = (double)s.abs2_max;
            out.max_abs  = std::sqrt( s.abs2_max > Type::real( 0 ) ? (double)s.abs2_max : 0.0 );
            out.min_re = (double)s.re_min; out.max_re = (double)s.re_max;
            out.min_im = (double)s.im_min; out.max_im = (double)s.im_max;
            const double cells = (double)dm.cellCount();
            out.mean_abs = cells > 0.0 ? (double)s.abs_sum / cells : 0.0;
            out.valid = true;
            return true;
        }
        // Capability fallback: a backend without the stats family keeps the four
        // separate reductions. Logged once so a run is not silently slow.
        static bool fallback_logged = false;
        if ( !fallback_logged ) {
            fallback_logged = true;
            PHOENIX::print::info( "Matrix stats: fused reduction unavailable on this backend; using the separate min/max/mean reductions" );
        }
        const auto [a_lo, a_hi] = dm.minmax( PHOENIX::KernelRuntime::ReduceMap::Abs2 );
        (void)a_lo;
        out.max_abs2 = (double)a_hi;
        out.max_abs  = std::sqrt( a_hi > Type::real( 0 ) ? (double)a_hi : 0.0 );
        const auto [r_lo, r_hi] = dm.minmax( PHOENIX::KernelRuntime::ReduceMap::Re );
        out.min_re = (double)r_lo; out.max_re = (double)r_hi;
        const auto [i_lo, i_hi] = dm.minmax( PHOENIX::KernelRuntime::ReduceMap::Im );
        out.min_im = (double)i_lo; out.max_im = (double)i_hi;
        out.mean_abs = (double)dm.meanAbs();
        out.valid = true;
        return true;
    }

    PHOENIX::Solver& solver_;
};

} // namespace

// Process-wide opt-in; see the header. Deliberately NOT per-session state: the
// question "does this process suffix its output directories?" is a property of
// the run mode, and a headless session constructed by the GUI's own code paths
// (there are none today) must not accidentally inherit GUI behaviour from a
// constructor argument someone forgot to pass.
bool SimulationSession::output_auto_suffix_ = false;

void SimulationSession::setOutputAutoSuffix( bool enabled ) {
    output_auto_suffix_ = enabled;
}
bool SimulationSession::outputAutoSuffix() {
    return output_auto_suffix_;
}

SimulationSession::SimulationSession( SystemParameters& external ) : owned_system_( nullptr ), system_( external ) {
}

SimulationSession::SimulationSession( std::unique_ptr<SystemParameters> owned )
    : owned_system_( std::move( owned ) ), system_( *owned_system_ ) {
}

SimulationSession::SimulationSession( std::vector<std::string> tokens )
    : SimulationSession( makeSystem( tokens ) ) {
}

SimulationSession::~SimulationSession() {
    // stop() joins before it destroys, so no worker can still be touching the
    // solver (or the parameters) while they are being torn down.
    stop();
}

bool SimulationSession::initializeSolver() {
    try {
        // BEFORE anything creates a file: give this run its own output folder
        // under the workspace when the run mode asked for it (the GUI does; the
        // headless paths do not, so --harness and existing scripts keep writing
        // straight into --path). Layouts and configs stay at the workspace root,
        // which is why FileHandler keeps workspacePath separate from outputPath.
        if ( output_auto_suffix_ )
            system_.filehandler.useRunSubdirectory();

        Compute::Device::select( system_.backend, system_.cuda_device );

        // The process-global instrumentation stores are not per-solver, so a
        // second run in the same process would otherwise report the previous
        // run's samples. The cost model is per-configuration as well (bytes
        // depend on the grid), so it must not bleed across runs either. Same
        // clearing bench_harness.cpp does between spec lines.
        TimeIt::clear();
        KernelCostStore::clear();

        solver_ = SolverFactory::create( system_ );
        solver_->initialize();

        // Headless analysis engine: build from the CLI specs once the solver (and
        // therefore every matrix) exists. No-op when no --trackPoint/--trackCut/
        // --matrixStats was given.
        // Always create the transport + engine, even with an empty spec set: the
        // GUI registers point/cut tracks at runtime, and the shared store must be
        // sample-ready from the first channel tick.
        analysis_source_ = std::make_unique<SolverMatrixSource>( *solver_ );
        analysis_.configure( system_.analysis_point_tracks,
                             system_.analysis_cut_tracks,
                             system_.analysis_matrix_stats,
                             analysis_source_.get() );

        // Observables (system-declared + runtime) + topology/mode tracks (from
        // the CLI or added at runtime), plus the scalar/parameter lookup their
        // expressions use.
        // Scalars resolve exactly like derived formulas and guards (built-ins
        // such as dx / dV first, then the declared system values). The lookup
        // feeds a real scalar, so a complex derived value or an unknown name is
        // an error (it fails the run with the message) rather than a silently
        // dropped imaginary part or a 0.
        analysis_.setScalarLookup( [this]( const std::string& name ) -> double {
            const PHOENIX::ParamValue v = system_.resolveIdentifier( name );
            if ( const auto* r = std::get_if<Type::real>( &v ) ) return (double)*r;
            if ( const auto* i = std::get_if<int>( &v ) ) return (double)*i;
            if ( const auto* b = std::get_if<bool>( &v ) ) return *b ? 1.0 : 0.0;
            throw std::runtime_error( "observable: '" + name + "' is "
                                      + ( std::holds_alternative<Type::complex>( v ) ? "complex" : "a string" )
                                      + "; observable expressions read real scalars only" );
        } );
        std::string obs_err;
        analysis_.setTrackers( system_.analysis_observables, system_.analysis_topology_tracks,
                               system_.analysis_mode_tracks, obs_err );
        if ( !obs_err.empty() )
            PHOENIX::print::warn( "Analysis observable/tracker warning:\n" + obs_err );

        // Off-thread analysis: the worker computes the O(N²) passes unlocked and
        // commits under the display mutex (the same lock the GUI readers hold).
        worker_.setHandler( [this]( PHOENIX::Analysis::AnalysisBatch& batch ) {
            analysis_.compute( batch );
            if ( !solver_ ) return; // stopped between submit and handler
            std::lock_guard<std::mutex> lk( thread_state_.display_mutex );
            analysis_.commit( batch, [this]( const std::string& name, double value ) {
                solver_->cache_map_scalar[name].push_back( (Type::real)value );
            } );
        } );
        worker_.start();
        PHOENIX::print::info( "Output/analysis worker started" );

        // M6.6: per-run sidecar, identity half. Written here (after the output
        // directory was resolved and the solver exists) and refreshed at
        // finish() with the outputs actually written. Best-effort: never fails
        // the run.
        RunManifest::writeRunManifest( system_, solver_.get(), system_.filehandler.outputPath, false );
    } catch ( const std::exception& e ) {
        // Never let a half-built solver escape: the failed construction may have
        // taken device resources, and the caller's only contract is "false means
        // there is no solver".
        solver_.reset();
        error_  = e.what();
        state_  = State::Failed;
        return false;
    } catch ( ... ) {
        solver_.reset();
        error_  = "unknown (non-std::exception)";
        state_  = State::Failed;
        return false;
    }
    return true;
}

// Solver worker thread: advances the simulation, applies timeline events, and
// publishes display state under the pause/stop handshake with the GUI thread.
void SimulationSession::solverThreadFunc( int cuda_device ) {
    PHOENIX::Solver&            solver = *solver_;
    PHOENIX::SystemParameters&  system = system_;
    PHOENIX::SolverThreadState& st     = thread_state_;

    Compute::Device::select( system.backend, cuda_device );

    double complete_duration = 0.0;

    // Per-channel output/measurement clocks. Each channel keeps its own
    // last-served markers; every outer pass runs to the EARLIEST due boundary
    // (so a batched replay still lands exactly on the tightest ps/it channel)
    // and then services every channel that is due. Seeded from the current
    // state so a resumed run schedules relative to where it starts.
    struct ChannelClock {
        PHOENIX::Type::real   last_t      = 0.0;
        PHOENIX::Type::uint32 last_iter   = 0;
        double                last_active = 0.0; ///< active (non-paused) seconds at last service
    };
    std::array<ChannelClock, PHOENIX::kOutputChannelCount> clocks{};
    for ( auto& c : clocks ) {
        c.last_t    = system.p.t;
        c.last_iter = system.iteration;
    }

    // Active wall time accumulated before the current pass. Paused and
    // idle-between-passes time is excluded, so a wall-clock channel is never
    // consumed by a pause.
    double                                 active_wall = 0.0;
    std::chrono::steady_clock::time_point  pass_start  = std::chrono::steady_clock::now();

    const auto channel_due = [&]( PHOENIX::OutputChannel ch, double now_active ) {
        const PHOENIX::Cadence& cad = system.output_schedule.effective( ch );
        if ( !cad.enabled ) return false;
        const std::size_t i = static_cast<std::size_t>( static_cast<int>( ch ) );
        switch ( cad.unit ) {
            case PHOENIX::CadenceUnit::Picoseconds:
                return system.p.t >= clocks[i].last_t + cad.value;
            case PHOENIX::CadenceUnit::Iterations:
                return static_cast<long long>( system.iteration ) >=
                       static_cast<long long>( clocks[i].last_iter ) +
                           static_cast<long long>( std::ceil( cad.value ) );
            case PHOENIX::CadenceUnit::Seconds:
                return now_active >= clocks[i].last_active + cad.value;
        }
        return false;
    };
    const auto advance_channel = [&]( PHOENIX::OutputChannel ch, double now_active ) {
        const std::size_t i = static_cast<std::size_t>( static_cast<int>( ch ) );
        clocks[i].last_t      = system.p.t;
        clocks[i].last_iter   = system.iteration;
        clocks[i].last_active = now_active;
    };

    // Wall clock for the run. The first COMPLETED output step pays the first-use
    // JIT compilation and warm-up; it is measured as PREPARATION and excluded
    // from the steady-state clock the progress rate and ETA come from, so the
    // reported speed no longer ramps as that one-time cost is amortised.
    const auto run_start    = std::chrono::steady_clock::now();
    auto       steady_start = run_start; ///< steady-state wall origin
    double     steady_t_sim = 0.0;       ///< simulation time at that origin
    size_t     steady_iter0 = 0;         ///< iteration count at that origin
    bool       steady_started = false;

    try {
    // The integration loop owns the CPU: silence Debug/Trace for its whole
    // duration so verbose logging can never spam the per-iteration path.
    // Info/Warn/Error still flow (output milestones, the live block). One
    // summary line reports how many verbose lines were dropped when it exits.
    PHOENIX::print::QuietScope quiet;
    while ( system.p.t < system.t_max && !st.stop.load() ) {
        {
            std::unique_lock<std::mutex> lk( st.pause_mutex );
            st.solver_actually_paused.store( true );
            st.pause_cv.wait( lk, [&] { return !st.paused.load() || st.stop.load(); } );
            st.solver_actually_paused.store( false );
        }
        if ( st.stop.load() ) break;

        const auto body_t0 = std::chrono::steady_clock::now();
        pass_start = body_t0;
        bool interrupted_by_pause = false;
        {
            bool force_fixed_time_step = false;

            // Earliest ps/it boundary across every enabled channel, so a batched
            // replay lands exactly on the tightest one. A wall-clock channel
            // cannot be predicted, so it sets no boundary and is checked per
            // batch (overshooting by at most one batch). A ps boundary is only
            // landed exactly (one shortened step) when its cadence asked for it
            // (`--output every <X> ps exactly`); otherwise the run may overshoot
            // the boundary by up to one step.
            double    next_time = 0.0; bool have_time = false;
            bool      next_time_exact = false;
            long long next_iter = -1;  bool have_iter = false;
            for ( int ci = 0; ci < PHOENIX::kOutputChannelCount; ++ci ) {
                const PHOENIX::Cadence& cad =
                    system.output_schedule.effective( static_cast<PHOENIX::OutputChannel>( ci ) );
                if ( !cad.enabled ) continue;
                if ( cad.unit == PHOENIX::CadenceUnit::Picoseconds ) {
                    const double d = clocks[(std::size_t)ci].last_t + cad.value;
                    if ( !have_time || d < next_time ) {
                        next_time = d; have_time = true; next_time_exact = cad.exact;
                    }
                } else if ( cad.unit == PHOENIX::CadenceUnit::Iterations ) {
                    const long long d = static_cast<long long>( clocks[(std::size_t)ci].last_iter ) +
                                        static_cast<long long>( std::ceil( cad.value ) );
                    if ( !have_iter || d < next_iter ) { next_iter = d; have_iter = true; }
                }
            }
            solver.setNextBoundaryTime( have_time ? next_time : 0.0 );
            solver.setNextBoundaryIteration( have_iter ? next_iter : -1 );

            for ( ;; ) {
                if ( system.p.t >= system.t_max || st.stop.load() ) break;
                // Honour a pause request between steps, not only at the top of
                // the outer pass: a pass can otherwise run for a whole output
                // cadence (up to the wall-clock GUI interval), which is long
                // enough for the GUI's pause handshake to time out and mutate
                // matrices while this thread is still iterating.
                if ( st.paused.load() ) break;
                const double now_active = active_wall +
                    std::chrono::duration<double>( std::chrono::steady_clock::now() - pass_start ).count();
                bool any_due = false;
                for ( int ci = 0; ci < PHOENIX::kOutputChannelCount; ++ci )
                    if ( channel_due( static_cast<PHOENIX::OutputChannel>( ci ), now_active ) ) { any_due = true; break; }
                if ( any_due ) break;

                auto dt = system.p.dt;
                // Only land exactly when the boundary's cadence asked for it;
                // otherwise let the step run its full length and service the
                // channel at the first step that reaches/passes the boundary.
                if ( have_time && next_time_exact && system.p.t + system.p.dt > next_time ) {
                    auto next_dt = next_time - system.p.t;
                    if ( next_dt > 0 ) { system.p.dt = next_dt; force_fixed_time_step = true; }
                }
                auto result = solver.iterate( force_fixed_time_step );
                if ( force_fixed_time_step ) { force_fixed_time_step = false; system.p.dt = dt; }

                // Apply timeline events matching current simulation time.
                // Runs for BOTH a --timeline file AND live-recorded events (the
                // shared system.timeline is written by the GUI recorder). peek()
                // returns nullopt when empty, so this is a cheap no-op otherwise.
                {
                    auto& tl = system.timeline;
                    while ( auto ev = tl.peek() ) {
                        if ( system.p.t < ev->sim_time + tl.time_offset ) break;
                        // Live-recorded events were already applied when recorded
                        // (applied == true), so skip them but keep advancing so the
                        // cursor tracks replay position for reset().
                        if ( !ev->applied ) {
                            PHOENIX::applyTimelineEvent( system, *ev );
                            tl.markCurrentApplied();
                            // A timeline change can flip a guard (e.g. a
                            // stochastic_amplitude / envelope event). Headless:
                            // reconcile inline. Rendering: defer to the GUI
                            // thread, which reallocates under a solver pause so
                            // the panels' cached device pointers stay valid.
                            if ( system.disableRender ) {
                                solver.refreshGuardsAndReconcile();
                            } else {
                                solver.structural_reconcile_requested.store( true );
                            }
                            solver.parameters_are_dirty.store( true );
                        }
                        tl.advanceEvent();
                    }
                }

                if ( !result ) break;
            }

            if ( st.paused.load() ) { interrupted_by_pause = true; }

            if ( !interrupted_by_pause ) {
                const double now_active = active_wall +
                    std::chrono::duration<double>( std::chrono::steady_clock::now() - pass_start ).count();
                bool serviced_any = false;
                // Filled under the display lock (device reads + snapshot), then
                // handed to the worker OUTSIDE it so the worker never contends for
                // the lock while the solver still holds it.
                PHOENIX::Analysis::AnalysisBatch worker_batch;
                {
                    std::lock_guard<std::mutex> lk( st.display_mutex );
                    // Fixed order so a later channel reads fresh data: gui ->
                    // stats -> points -> cuts -> history.
                    if ( channel_due( PHOENIX::OutputChannel::Gui, now_active ) ) {
                        if ( !system.disableRender ) {
                            solver.syncDisplayMatrices();
                            // Tell the GUI the host mirrors now hold a new
                            // frame, so it rebuilds each panel texture once
                            // here instead of on every rendered frame.
                            st.display_mirror_serial.fetch_add( 1, std::memory_order_release );
                        }
                        advance_channel( PHOENIX::OutputChannel::Gui, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::Stats, now_active ) ) {
                        // cacheValues() runs device reductions + a readback and
                        // only feeds scalar.txt; skip it unless the scalar series
                        // is actually being written.
                        if ( system.scalarOutputSelected() )
                            solver.cacheValues();
                        // No-op when no stats are registered (e.g. GUI-only tracks).
                        analysis_.sampleStats( system.p.t );
                        // Observables/topology/mode: device reads + snapshot here,
                        // the O(N²) CPU passes on the output worker. Scalar-key
                        // observables append to the solver's scalar series at
                        // commit, row-aligned with cacheValues() (same tick count).
                        if ( analysis_.hasOffThreadWork() ) {
                            worker_batch.t = system.p.t;
                            analysis_.collectDue( worker_batch );
                            if ( !worker_batch.empty() )
                                analysis_.resolveSnapshot( *analysis_source_, worker_batch );
                        }
                        advance_channel( PHOENIX::OutputChannel::Stats, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::Points, now_active ) ) {
                        analysis_.samplePoints( system.p.t );
                        advance_channel( PHOENIX::OutputChannel::Points, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::Cuts, now_active ) ) {
                        analysis_.sampleCuts( system.p.t );
                        advance_channel( PHOENIX::OutputChannel::Cuts, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::History, now_active ) ) {
                        solver.cacheMatrices();
                        advance_channel( PHOENIX::OutputChannel::History, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::Series, now_active ) ) {
                        solver.outputIntervalMatrices();
                        advance_channel( PHOENIX::OutputChannel::Series, now_active );
                        serviced_any = true;
                    }
                }
                if ( !worker_batch.empty() )
                    worker_.submit( std::move( worker_batch ) );
                if ( serviced_any ) {
                    st.display_t.store( system.p.t );
                    st.display_iteration.store( system.iteration );
                }
            }
        }
        const auto body_t1 = std::chrono::steady_clock::now();
        const double body_s = std::chrono::duration<double>( body_t1 - body_t0 ).count();
        active_wall += body_s;
        PHOENIX::TimeIt::addTime( "Main-Loop", body_s );

        if ( !interrupted_by_pause ) {
            if ( !steady_started ) {
                const double prep_s = std::chrono::duration<double>( body_t1 - run_start ).count();
                PHOENIX::TimeIt::setPreparation( prep_s );
                PHOENIX::print::info( "Preparation (first output step, incl. JIT warm-up): "
                                      + PHOENIX::CLIO::to_str( prep_s ) + " s" );
                steady_start   = body_t1;
                steady_t_sim   = system.p.t;
                steady_iter0   = system.iteration;
                steady_started = true;
                PHOENIX::TimeIt::setWallStartSim( steady_t_sim );
                PHOENIX::TimeIt::setWallStartIter( steady_iter0 );
            }

            complete_duration = std::chrono::duration<double>( body_t1 - steady_start ).count();
            const size_t complete_iterations = system.iteration - steady_iter0;
            PHOENIX::TimeIt::setWallElapsed( complete_duration );
            st.display_elapsed.store( complete_duration );
            system.printCMD( complete_duration, complete_iterations, steady_t_sim );
        }
    }
    } catch ( const FatalError& ) {
        // PHOENIX::fatal() already printed the pretty message; only record the
        // failure so the run exits non-zero, without printing it twice. (The
        // worker must not touch error_/state_: the owner thread reads them.)
        thread_failed_.store( true );
        st.stop.store( true );
    } catch ( const std::exception& e ) {
        PHOENIX::print::error( std::string( "Solver thread exception: " ) + e.what(), PHOENIX::print::Style::ColorText );
        thread_failed_.store( true );
        st.stop.store( true );
    } catch ( ... ) {
        PHOENIX::print::error( "Solver thread exception: unknown (non-std::exception)", PHOENIX::print::Style::ColorText );
        thread_failed_.store( true );
        st.stop.store( true );
    }

    // Terminal for every exit path, including both catch blocks: a GUI frame
    // loop polls this to notice end-of-run without blocking in join().
    thread_done_.store( true );
}

void SimulationSession::startThread() {
    // Precondition: initializeSolver() succeeded. Starting a thread without a
    // solver would dereference a null unique_ptr in the worker body.
    if ( !solver_ ) return;
    thread_done_.store( false );
    thread_failed_.store( false ); // a relaunch must not inherit a prior failure
    state_ = State::Running;
    PHOENIX::print::debug( "Simulation session starting on backend '" + system_.backend + "'" );
    // Own the terminal for the run: the print module buffers logs into the
    // live status block (or emits milestone lines) until finishCMD/endcli.
    PHOENIX::print::begincli();
    thread_ = std::thread( &SimulationSession::solverThreadFunc, this, system_.cuda_device );
}

void SimulationSession::join() {
    if ( thread_.joinable() ) thread_.join();
    // state_ is a plain member, so it is only ever written from the thread that
    // owns the session -- the worker sets the atomic thread_done_/thread_failed_
    // flags instead, and they are folded in here (after the join, which is the
    // happens-before edge for the worker's writes).
    if ( thread_failed_.load() )
        state_ = State::Failed;
    else if ( state_ == State::Running )
        state_ = State::Finished;
}

bool SimulationSession::threadFinished() const {
    return thread_done_.load();
}

void SimulationSession::halt() {
    // Signal, then wake the worker: it may be blocked in the pause handshake's
    // condition variable, where the stop flag alone would never reach it.
    // The solver stays alive on purpose — finish() still needs it for finalize().
    thread_state_.stop.store( true );
    thread_state_.pause_cv.notify_all();
    join();
}

void SimulationSession::stop() {
    PHOENIX::print::trace( "SimulationSession::stop: halting and releasing the solver" );
    halt();

    // Stop the analysis worker BEFORE the solver is destroyed: its handler
    // dereferences solver_->cache_map_scalar. stop() drains remaining batches
    // first, so no sample is lost.
    worker_.stop();

    // Join BEFORE destroying: the worker holds raw references to the solver and
    // its matrices, so tearing the solver down under a still-running thread is a
    // use-after-free. The JIT compile workers do not need a separate drain here
    // -- KernelRuntime's concrete backend destructors call stopWorkers(), which
    // joins them, and the runtime is destroyed with the Dispatcher the solver
    // owns.
    solver_.reset();

    // Idempotent: also covers the destructor path, where finish() may not run.
    PHOENIX::print::endcli();
}

bool SimulationSession::saveOnFinish() const {
    return save_on_finish_;
}

void SimulationSession::setSaveOnFinish( bool enabled ) {
    save_on_finish_ = enabled;
}

void SimulationSession::setProjectExport( std::string path, PhoenixProfile profile ) {
    project_export_path_    = std::move( path );
    project_export_profile_ = profile;
    save_on_finish_         = true;
}

void SimulationSession::setProjectExportExtras( std::function<void( PhoenixSaveData& )> extras ) {
    project_export_extras_ = std::move( extras );
}

void SimulationSession::finish() {
    if ( !solver_ ) return;
    PHOENIX::print::trace( "SimulationSession::finish begin" );

    // The worker may still hold the last batches' observable/topology/mode
    // results (and their scalar-key pushes). Drain it before finalize() flushes
    // cacheToFiles(), so every accumulated column is complete.
    worker_.drain();
    PHOENIX::print::info( "Output/analysis worker: " + std::to_string( worker_.completed() )
                          + " batch(es) processed, " + std::to_string( worker_.dropped() ) + " coalesced" );

    // Auto-dump benchmark results at simulation end. Covers both
    // headless --benchmark runs and GUI runs that reach t_max. Output goes to the
    // benchmark's path override (absolute), or <--path>/benchmarks/ by default.
    // Skipped when the run was aborted early.
    if ( system_.benchmark.enabled && system_.p.t >= system_.t_max ) {
        const std::string out_dir = system_.benchmark.path.empty()
                                        ? system_.filehandler.outputPath + "benchmarks/"
                                        : system_.benchmark.path;
        const auto run_id = PHOENIX::BenchmarkExport::exportRun( system_, out_dir );
        if ( !run_id.empty() )
            PHOENIX::print::info( "Benchmark exported: " + out_dir + "benchmark_" + run_id + ".json/.csv/_series.csv" );
        else
            PHOENIX::print::error( "Benchmark export failed" );

        if ( system_.benchmark.verbose ) {
            PHOENIX::BenchmarkExport::AggregateOptions opts;
            opts.filter = system_.benchmark.filter;
            opts.warmup = system_.benchmark.warmup;
            const auto meta    = PHOENIX::BenchmarkExport::collectMetadata( system_ );
            const auto kernels = PHOENIX::BenchmarkExport::aggregateKernels( opts );
            PHOENIX::print::plain( PHOENIX::BenchmarkExport::textSummary( meta, kernels ) );
        }
    }

    system_.finishCMD();
    solver_->finalize();

    // A failed matrix/table write is data loss, not a cosmetic problem: mark
    // the run failed so the process exits non-zero (and a --runs batch aborts
    // instead of reporting success with a 0-byte output file).
    if ( system_.filehandler.hadWriteError() ) {
        state_ = State::Failed;
        error_ = "matrix output failed: " + system_.filehandler.firstWriteError();
    }

    // Headless analysis: write every accumulated series / spectrum / kymograph /
    // stats table to <outputPath>/analysis/. Runs after finalize so the solver is
    // still alive but idle; the engine only reads the matrices it already synced.
    if ( system_.analysis_requested && !system_.outputDisabled() ) {
        const size_t written = analysis_.finish( system_.filehandler.outputPath );
        if ( written > 0 )
            PHOENIX::print::info( "Analysis exported: " + std::to_string( written ) + " file(s) to "
                + system_.filehandler.outputPath + "analysis/" );
    }

    // M6.6: refresh the per-run manifest with the outputs that actually landed
    // (matrices/scalars/analysis/history). Best-effort.
    RunManifest::writeRunManifest( system_, solver_.get(), system_.filehandler.outputPath, true );

    system_.printSummary( PHOENIX::TimeIt::getTimes(), PHOENIX::TimeIt::getTimesTotal() );
    // `--output never` means no files at all, times.txt included.
    if ( !system_.outputDisabled() )
        PHOENIX::TimeIt::toFile( system_.filehandler.getFile( "times", "txt" ) );

    // End-of-run .phoenix project save. The solver is still alive so the
    // live matrices + RNG position can be gathered; the run thread has joined.
    // The GUI's extras hook (setProjectExportExtras) attaches layout/snapshots/
    // timeline for a Full archive; headless has none.
    if ( save_on_finish_ ) {
        PHOENIX::PhoenixSaveData data;
        std::string              err;
        if ( PHOENIX::buildProjectSaveData( *this, project_export_profile_, data, err ) ) {
            if ( project_export_extras_ ) project_export_extras_( data );
            const std::string base = system_.filehandler.outputName.empty()
                                         ? std::string( "phoenix" )
                                         : system_.filehandler.outputName;
            const std::string path = project_export_path_.empty()
                                         ? system_.filehandler.workspacePath + base + ".phoenix"
                                         : project_export_path_;
            if ( PHOENIX::PhoenixProject::save( path, data, err ) )
                PHOENIX::print::info( "Project saved: " + path );
            else
                PHOENIX::print::error( "Project save failed: " + err );
        } else {
            PHOENIX::print::error( "Project save (state gather) failed: " + err );
        }
    }
    PHOENIX::print::trace( "SimulationSession::finish complete" );
}

} // namespace PHOENIX
