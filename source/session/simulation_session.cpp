#include "session/simulation_session.hpp"

#include <cctype>
#include <chrono>
#include <cmath>
#include <iostream>
#include <type_traits>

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
        auto& m = solver_.matrix;
        const bool minus = isMinus( name );
        const std::string n = norm( name );

        if ( n.find( "psi" ) != std::string::npos || n.find( "wavefunction" ) != std::string::npos )
            return fill( minus ? m.wavefunction_minus : m.wavefunction_plus, out );
        if ( n.find( "reservoir" ) != std::string::npos || n == "n" )
            return fill( minus ? m.reservoir_minus : m.reservoir_plus, out );
        if ( n.find( "pump" ) != std::string::npos )
            return fill( minus ? m.pump_minus : m.pump_plus, out );
        if ( n.find( "potential" ) != std::string::npos )
            return fill( minus ? m.potential_minus : m.potential_plus, out );
        if ( n.find( "pulse" ) != std::string::npos )
            return fill( minus ? m.pulse_minus : m.pulse_plus, out );
        if ( n.find( "fftmask" ) != std::string::npos )
            return fill( minus ? m.fft_mask_display_minus : m.fft_mask_display_plus, out );
        if ( n.find( "fft" ) != std::string::npos )
            return fill( minus ? m.fft_display_minus : m.fft_display_plus, out );
        if ( n.find( "rkerror" ) != std::string::npos )
            return fill( m.rk_error, out );
        return false;
    }

    double physLenX() const override { return (double)solver_.system.p.L_x; }
    double physLenY() const override { return (double)solver_.system.p.L_y; }

   private:
    static std::string norm( const std::string& s ) {
        std::string t;
        for ( char c : s ) {
            const char l = (char)std::tolower( (unsigned char)c );
            if ( l == '_' || l == ' ' || l == '-' ) continue;
            t += l;
        }
        return t;
    }
    static bool isMinus( const std::string& raw ) {
        if ( norm( raw ).find( "minus" ) != std::string::npos ) return true;
        const auto e = raw.find_last_not_of( " \t" );
        return e != std::string::npos && raw[e] == '-';
    }
    template <typename T>
    bool fill( const PHOENIX::DeviceMatrix<T>& dm, PHOENIX::Analysis::MatrixSlice& out ) const {
        if ( dm.getTotalSize() == 0 ) return false;
        out.is_complex = std::is_same_v<T, Type::complex>;
        auto& nonconst = const_cast<PHOENIX::DeviceMatrix<T>&>( dm );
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
        if ( system_.analysis_requested ) {
            analysis_source_ = std::make_unique<SolverMatrixSource>( *solver_ );
            analysis_.configure( system_.analysis_point_tracks,
                                 system_.analysis_cut_tracks,
                                 system_.analysis_matrix_stats,
                                 analysis_source_.get() );
        }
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

    // Output-cycle markers, one per cadence unit. They are advanced after every
    // publish; the active unit's marker defines the next due point (ps time,
    // iteration, or wall-clock). Seeded from the current state so a resumed run
    // (p.t != 0) schedules relative to where it starts, not to absolute zero.
    PHOENIX::Type::real                    last_output_t    = system.p.t;
    PHOENIX::Type::uint32                  last_output_iter = system.iteration;
    std::chrono::steady_clock::time_point  last_output_wall = std::chrono::steady_clock::now();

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

        // Do not count paused (or idle-between-cycles) time against a walltime
        // output cadence: re-seed the marker on every pass through the loop head.
        if ( system.output_cadence.unit == PHOENIX::CadenceUnit::Seconds )
            last_output_wall = std::chrono::steady_clock::now();

        const auto body_t0 = std::chrono::steady_clock::now();
        bool interrupted_by_pause = false;
        {
            bool force_fixed_time_step = false;

            // The cadence unit decides the cycle boundary. `ps` and `it` set a
            // solver boundary so a batched replay lands exactly on the output
            // point; walltime cannot be predicted, so it sets neither and is
            // checked per batch (overshooting by at most one batch).
            const PHOENIX::Cadence& cad = system.output_cadence;
            const bool use_time = cad.enabled && cad.unit == PHOENIX::CadenceUnit::Picoseconds;
            const bool use_iter = cad.enabled && cad.unit == PHOENIX::CadenceUnit::Iterations;
            const long long iter_cadence = static_cast<long long>( std::ceil( cad.value ) );
            solver.setNextBoundaryTime( use_time ? last_output_t + cad.value : 0.0 );
            solver.setNextBoundaryIteration( use_iter
                ? static_cast<long long>( last_output_iter ) + iter_cadence
                : -1 );

            for ( ;; ) {
                if ( system.p.t >= system.t_max || st.stop.load() ) break;
                if ( cad.enabled ) {
                    if ( use_time ) {
                        if ( system.p.t >= last_output_t + cad.value ) break;
                    } else if ( use_iter ) {
                        if ( static_cast<long long>( system.iteration ) >=
                             static_cast<long long>( last_output_iter ) + iter_cadence ) break;
                    } else if ( std::chrono::duration<double>( std::chrono::steady_clock::now() - last_output_wall ).count()
                                >= cad.value ) {
                        break;
                    }
                }

                auto dt = system.p.dt;
                if ( use_time && system.p.t + system.p.dt > last_output_t + cad.value ) {
                    auto next_dt = last_output_t + cad.value - system.p.t;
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
                        if ( system.p.t < ev->sim_time - tl.time_offset ) break;
                        // Live-recorded events were already applied when recorded
                        // (applied == true), so skip them but keep advancing so the
                        // cursor tracks replay position for reset().
                        if ( !ev->applied ) {
                            PHOENIX::applyTimelineEvent( system, *ev );
                            tl.markCurrentApplied();
                            solver.parameters_are_dirty.store( true );
                        }
                        tl.advanceEvent();
                    }
                }

                if ( !result ) break;
            }

            if ( st.paused.load() ) { interrupted_by_pause = true; }

            if ( !interrupted_by_pause ) {
                // Advance the active unit's marker to the just-published state.
                last_output_t    = system.p.t;
                last_output_iter = system.iteration;
                last_output_wall = std::chrono::steady_clock::now();

                {
                    std::lock_guard<std::mutex> lk( st.display_mutex );
                    if ( !system.disableRender ) {
                        solver.syncDisplayMatrices();
                    }
                    // cacheValues() runs two device reductions + a readback per
                    // output step and only feeds scalar.txt. Skip it unless the
                    // scalar series is actually being written (it is the sole
                    // consumer of cache_map_scalar).
                    if ( system.doOutput( "all", "max", "scalar" ) )
                        solver.cacheValues();
                    solver.cacheMatrices();
                    // Headless analysis sampling rides the same publication point
                    // (under the display lock, after the host mirrors are fresh).
                    if ( system.analysis_requested )
                        analysis_.sample( system.p.t );
                }

                st.display_t.store( system.p.t );
                st.display_iteration.store( system.iteration );
            }
        }
        const auto body_t1 = std::chrono::steady_clock::now();
        const double body_s = std::chrono::duration<double>( body_t1 - body_t0 ).count();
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

    // Headless analysis: write every accumulated series / spectrum / kymograph /
    // stats table to <outputPath>/analysis/. Runs after finalize so the solver is
    // still alive but idle; the engine only reads the matrices it already synced.
    if ( system_.analysis_requested ) {
        const size_t written = analysis_.finish( system_.filehandler.outputPath );
        if ( written > 0 )
            PHOENIX::print::info( "Analysis exported: " + std::to_string( written ) + " file(s) to "
                + system_.filehandler.outputPath + "analysis/" );
    }

    system_.printSummary( PHOENIX::TimeIt::getTimes(), PHOENIX::TimeIt::getTimesTotal() );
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
