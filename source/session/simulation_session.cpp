#include "session/simulation_session.hpp"

#include <cctype>
#include <iostream>
#include <type_traits>

#include "core/types.hpp"
#include "compute/device.hpp"
#include "misc/benchmark_export.hpp"
#include "misc/commandline_io.hpp"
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
    PHOENIX::Type::uint32 out_every_iterations = 1;

    try {
    while ( system.p.t < system.t_max && !st.stop.load() ) {
        {
            std::unique_lock<std::mutex> lk( st.pause_mutex );
            st.solver_actually_paused.store( true );
            st.pause_cv.wait( lk, [&] { return !st.paused.load() || st.stop.load(); } );
            st.solver_actually_paused.store( false );
        }
        if ( st.stop.load() ) break;

        TimeThis(
            auto start = system.p.t;
            bool force_fixed_time_step = false;
            bool interrupted_by_pause = false;

            while ( ( !system.disableRender && system.p.t < start + system.output_every ) ||
                    (  system.disableRender  && system.p.t < out_every_iterations * system.output_every ) ) {

                auto dt = system.p.dt;
                if ( system.p.t + system.p.dt > out_every_iterations * system.output_every ) {
                    auto next_dt = out_every_iterations * system.output_every - system.p.t;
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
                out_every_iterations++;

                {
                    std::lock_guard<std::mutex> lk( st.display_mutex );
                    if ( !system.disableRender ) {
                        solver.syncDisplayMatrices();
                    }
                    solver.cacheValues();
                    solver.cacheMatrices();
                    // Headless analysis sampling rides the same publication point
                    // (under the display lock, after the host mirrors are fresh).
                    if ( system.analysis_requested )
                        analysis_.sample( system.p.t );
                }

                st.display_t.store( system.p.t );
                st.display_iteration.store( system.iteration );
                complete_duration = PHOENIX::TimeIt::totalRuntime();
                st.display_elapsed.store( complete_duration );
                system.printCMD( complete_duration, system.iteration );
            }
            , "Main-Loop" );
    }
    } catch ( const FatalError& ) {
        // PHOENIX::fatal() already printed the pretty message; only record the
        // failure so the run exits non-zero, without printing it twice. (The
        // worker must not touch error_/state_: the owner thread reads them.)
        thread_failed_.store( true );
        st.stop.store( true );
    } catch ( const std::exception& e ) {
        std::cerr << PHOENIX::CLIO::prettyPrint( std::string( "Solver thread exception: " ) + e.what(), PHOENIX::CLIO::Control::FullError ) << std::endl;
        thread_failed_.store( true );
        st.stop.store( true );
    } catch ( ... ) {
        std::cerr << PHOENIX::CLIO::prettyPrint( "Solver thread exception: unknown (non-std::exception)", PHOENIX::CLIO::Control::FullError ) << std::endl;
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
    halt();

    // Join BEFORE destroying: the worker holds raw references to the solver and
    // its matrices, so tearing the solver down under a still-running thread is a
    // use-after-free. The JIT compile workers do not need a separate drain here
    // -- KernelRuntime's concrete backend destructors call stopWorkers(), which
    // joins them, and the runtime is destroyed with the Dispatcher the solver
    // owns.
    solver_.reset();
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
            std::cout << PHOENIX::CLIO::prettyPrint(
                "Benchmark exported: " + out_dir + "benchmark_" + run_id + ".json/.csv/_series.csv",
                PHOENIX::CLIO::Control::Info ) << std::endl;
        else
            std::cerr << PHOENIX::CLIO::prettyPrint( "Benchmark export failed", PHOENIX::CLIO::Control::Error ) << std::endl;

        if ( system_.benchmark.verbose ) {
            PHOENIX::BenchmarkExport::AggregateOptions opts;
            opts.filter = system_.benchmark.filter;
            opts.warmup = system_.benchmark.warmup;
            const auto meta    = PHOENIX::BenchmarkExport::collectMetadata( system_ );
            const auto kernels = PHOENIX::BenchmarkExport::aggregateKernels( opts );
            std::cout << PHOENIX::BenchmarkExport::textSummary( meta, kernels ) << std::endl;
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
            std::cout << PHOENIX::CLIO::prettyPrint(
                "Analysis exported: " + std::to_string( written ) + " file(s) to "
                + system_.filehandler.outputPath + "analysis/", PHOENIX::CLIO::Control::Info ) << std::endl;
    }

    system_.printSummary( PHOENIX::TimeIt::getTimes(), PHOENIX::TimeIt::getTimesTotal() );
    PHOENIX::TimeIt::toFile( system_.filehandler.getFile( "times", "txt" ) );

    // End-of-run .phoenix project save (D-A2-9). The solver is still alive so the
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
                std::cout << PHOENIX::CLIO::prettyPrint( "Project saved: " + path,
                                                         PHOENIX::CLIO::Control::Info ) << std::endl;
            else
                std::cerr << PHOENIX::CLIO::prettyPrint( "Project save failed: " + err,
                                                         PHOENIX::CLIO::Control::Error ) << std::endl;
        } else {
            std::cerr << PHOENIX::CLIO::prettyPrint( "Project save (state gather) failed: " + err,
                                                     PHOENIX::CLIO::Control::Error ) << std::endl;
        }
    }
}

} // namespace PHOENIX
