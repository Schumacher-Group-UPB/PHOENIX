#include "session/simulation_session.hpp"

#include <iostream>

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
                }

                st.display_t.store( system.p.t );
                st.display_iteration.store( system.iteration );
                complete_duration = PHOENIX::TimeIt::totalRuntime();
                st.display_elapsed.store( complete_duration );
                system.printCMD( complete_duration, system.iteration );
            }
            , "Main-Loop" );
    }
    } catch ( const std::exception& e ) {
        std::cerr << PHOENIX::CLIO::prettyPrint( std::string( "Solver thread exception: " ) + e.what(), PHOENIX::CLIO::Control::FullError ) << std::endl;
        st.stop.store( true );
    } catch ( ... ) {
        std::cerr << PHOENIX::CLIO::prettyPrint( "Solver thread exception: unknown (non-std::exception)", PHOENIX::CLIO::Control::FullError ) << std::endl;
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
    state_ = State::Running;
    thread_ = std::thread( &SimulationSession::solverThreadFunc, this, system_.cuda_device );
}

void SimulationSession::join() {
    if ( thread_.joinable() ) thread_.join();
    // state_ is a plain member, so it is only ever written from the thread that
    // owns the session -- the worker sets the atomic thread_done_ flag instead.
    if ( state_ == State::Running ) state_ = State::Finished;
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
