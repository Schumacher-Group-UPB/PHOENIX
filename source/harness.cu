#include "harness.hpp"

#include <iostream>
#include <thread>

#include <cuda_runtime.h> // cudaSetDevice (was reaching this via the old cuda/typedef.cuh)

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "system/filehandler.hpp"
#include "misc/benchmark_export.hpp"
#include "misc/timeit.hpp"
#include "gui/phoenix_gui.hpp"
#include "misc/solver_thread.hpp"
#include "misc/commandline_io.hpp"
#include "solver/solver.hpp"
#include "solver/solver_factory.hpp"
#include "system/change_timeline.hpp"

namespace PHOENIX::Harness {

namespace {

// Solver worker thread: advances the simulation, applies timeline events, and
// publishes display state under the pause/stop handshake with the GUI thread.
void solverThreadFunc( PHOENIX::Solver& solver, PHOENIX::SystemParameters& system,
                       PHOENIX::SolverThreadState& st, int cuda_device ) {
    cudaSetDevice( cuda_device );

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
}

} // namespace

int runSimulation( SystemParameters& system ) {
    auto solver = PHOENIX::SolverFactory::create( system );
    cudaSetDevice( system.cuda_device );
    solver->initialize();

    // Test hook: exercise the backend-migration scaffold with a same-backend
    // round-trip before the simulation starts. The host-mirror drain ->
    // re-record -> restore transport must leave the state intact, so a run with
    // this flag produces identical output to one without it.
    if ( system.test_backend_migration ) {
        if ( !solver->migrateBackend( system.backend ) ) {
            std::cerr << PHOENIX::CLIO::prettyPrint(
                "Backend migration round-trip failed", PHOENIX::CLIO::Control::Error ) << std::endl;
            return 1;
        }
    }

    // Load timeline for replay if --timeline was provided
    if ( !system.timeline_filepath.empty() ) {
        if ( system.timeline.loadFromFile( system.timeline_filepath ) ) {
            std::cout << PHOENIX::CLIO::prettyPrint(
                "Timeline loaded: " + std::to_string( system.timeline.eventCount() )
                + " events from " + system.timeline_filepath, PHOENIX::CLIO::Control::Info ) << std::endl;
        } else {
            std::cerr << PHOENIX::CLIO::prettyPrint(
                "Timeline: failed to load " + system.timeline_filepath, PHOENIX::CLIO::Control::Error ) << std::endl;
        }
    }

    auto gui_window = PHOENIX::PhoenixGUI(*solver.get());

    bool running = true;
    int cuda_device = system.cuda_device;

    PHOENIX::SolverThreadState st;
    std::thread solver_thread( solverThreadFunc, std::ref( *solver ), std::ref( system ),
                               std::ref( st ), cuda_device );

    while ( system.p.t < system.t_max and running ) {
        running = gui_window.update( st.display_t.load(), st.display_elapsed.load(), st.display_iteration.load(), st );
    }

    st.stop.store( true );
    st.pause_cv.notify_all();
    solver_thread.join();

    // Auto-dump benchmark results at simulation end. Covers both
    // headless --benchmark runs and GUI runs that reach t_max. Output goes to the
    // benchmark's path override (absolute), or <--path>/benchmarks/ by default.
    // Skipped when the run was aborted early.
    if ( system.benchmark.enabled && system.p.t >= system.t_max ) {
        const std::string out_dir = system.benchmark.path.empty()
                                        ? system.filehandler.outputPath + "benchmarks/"
                                        : system.benchmark.path;
        const auto run_id = PHOENIX::BenchmarkExport::exportRun( system, out_dir );
        if ( !run_id.empty() )
            std::cout << PHOENIX::CLIO::prettyPrint(
                "Benchmark exported: " + out_dir + "benchmark_" + run_id + ".json/.csv/_series.csv",
                PHOENIX::CLIO::Control::Info ) << std::endl;
        else
            std::cerr << PHOENIX::CLIO::prettyPrint( "Benchmark export failed", PHOENIX::CLIO::Control::Error ) << std::endl;

        if ( system.benchmark.verbose ) {
            PHOENIX::BenchmarkExport::AggregateOptions opts;
            opts.filter = system.benchmark.filter;
            opts.warmup = system.benchmark.warmup;
            const auto meta    = PHOENIX::BenchmarkExport::collectMetadata( system );
            const auto kernels = PHOENIX::BenchmarkExport::aggregateKernels( opts );
            std::cout << PHOENIX::BenchmarkExport::textSummary( meta, kernels ) << std::endl;
        }
    }

    system.finishCMD();
    solver->finalize();

    system.printSummary( PHOENIX::TimeIt::getTimes(), PHOENIX::TimeIt::getTimesTotal() );
    PHOENIX::TimeIt::toFile( system.filehandler.getFile( "times", "txt" ) );

    return 0;
}

} // namespace PHOENIX::Harness
