/*
 * MIT License
 * Copyright (c) 2025 Workgroup of Prof. Dr. Stefan Schumacher, University of Paderborn
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS," WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <cmath>
#include <iostream>
#include <fstream>
#include <complex>
#include <vector>
#include <cstdlib>
#include <omp.h>
#include <chrono>
#include <thread>
#include "cuda/typedef.cuh"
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

static void solverThreadFunc( PHOENIX::Solver& solver, PHOENIX::SystemParameters& system,
                              PHOENIX::SolverThreadState& st, int cuda_device ) {
    cudaSetDevice( cuda_device );

    double complete_duration = 0.0;
    PHOENIX::Type::uint32 out_every_iterations = 1;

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
}

int main( int argc, char* argv[] ) {
    auto config = PHOENIX::readConfigFromFile( argc, argv );
    auto system = PHOENIX::SystemParameters( config.size(), config.data() );

    auto solver = PHOENIX::SolverFactory::create( system );
    cudaSetDevice( system.cuda_device );
    solver->initialize();

    // Test hook (subplan 08): exercise the backend-migration scaffold with a
    // same-backend round-trip before the simulation starts. The host-mirror
    // drain -> re-record -> restore transport must leave the state intact, so a
    // run with this flag produces identical output to one without it.
    if ( PHOENIX::CLIO::findInArgv( "--test-backend-migration", argc, argv ) != -1 ) {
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

    // Auto-dump benchmark results at simulation end (decision D11). Covers both
    // headless --benchmark runs and GUI runs that reach t_max. Output goes to the
    // benchmark's path override, or the --path output directory by default.
    // Skipped when the run was aborted early.
    if ( system.benchmark.enabled && system.p.t >= system.t_max ) {
        const std::string out_dir = system.benchmark.path.empty() ? system.filehandler.outputPath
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
