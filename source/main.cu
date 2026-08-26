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

#include "system/system_parameters.hpp"
#include "system/filehandler.hpp"
#include "bench_harness.hpp"
#include "bench_kernels.hpp"
#include "harness.hpp"

#include <cstdio>
#include <exception>

// Temporary diagnostic: surface the exception that drives std::terminate (an
// uncaught exception in any thread) before abort.
static void phoenixTerminate() {
    try {
        std::rethrow_exception( std::current_exception() );
    } catch ( const std::exception& e ) {
        std::fprintf( stderr, "TERMINATE: %s\n", e.what() );
    } catch ( ... ) {
        std::fprintf( stderr, "TERMINATE: unknown (non-std::exception)\n" );
    }
    std::abort();
}

// Entry point: parse the command line and dispatch to a run mode. Everything
// else lives in the mode modules:
//   - PHOENIX::Harness::runSimulation (source/harness.cu)   — regular run
//   - PHOENIX::BenchHarness::run (source/bench_harness.cu)  — --harness matrix
//   - PHOENIX::BenchKernels::run (source/bench_kernels.cu)  — --benchmark kernels
int main( int argc, char* argv[] ) {
    std::set_terminate( phoenixTerminate );
    auto config = PHOENIX::readConfigFromFile( argc, argv );
    auto system = PHOENIX::SystemParameters( config.size(), config.data() );

    // Isolated kernel benchmark: builds the system from the runstring, measures
    // each kernel on its own and exits without simulating. First, because it is
    // the most specific request — a runstring carrying both this and --harness
    // is asking for per-kernel numbers, not a config matrix.
    if ( system.benchmark.kernels.enabled )
        return PHOENIX::BenchKernels::run( system );

    // Informal benchmark harness: runs a config matrix headless and exits.
    // Takes precedence over the normal simulation/GUI path.
    if ( !system.harness.spec.empty() )
        return PHOENIX::BenchHarness::run( system );

    return PHOENIX::Harness::runSimulation( system );
}
