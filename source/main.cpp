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
#include "system/phoenix_cli.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "bench_harness.hpp"
#include "bench_kernels.hpp"
#include "gui_mode.hpp"
#include "harness.hpp"

#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <vector>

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
//   - PHOENIX::Harness::runSimulation (source/harness.cpp)   — headless run
//   - PHOENIX::GuiMode::run (source/gui_mode.cpp)            — interactive run
//   - PHOENIX::BenchHarness::run (source/bench_harness.cpp)  — --harness matrix
//   - PHOENIX::BenchKernels::run (source/bench_kernels.cpp)  — --benchmark kernels
int main( int argc, char* argv[] ) {
    std::set_terminate( phoenixTerminate );
    auto raw_config = PHOENIX::readConfigFromFile( argc, argv );

    // `--project` is a run directive, not a solver parameter: pull its tokens out
    // of the argument list and, for an IMPORT, PREPEND the loaded .phoenix's
    // config.runstring so the explicit CLI args, which follow, win (D-A2-8:
    // CLI > loaded file > defaults). `boot_tokens` keeps the original CLI tokens
    // (minus the directive) so the GUI can overlay the same precedence on a
    // project imported later from its Setup screen.
    std::vector<std::string> arg_strings;
    arg_strings.reserve( raw_config.size() );
    for ( const char* p : raw_config ) arg_strings.emplace_back( p ? p : "" );

    PHOENIX::ProjectDirective project;
    std::vector<std::string>  boot_tokens;
    {
        std::string err;
        if ( !PHOENIX::applyProjectDirective( arg_strings, project, boot_tokens, err ) ) {
            PHOENIX::print::error( err );
            return 1;
        }
    }

    std::vector<char*> arg_argv;
    arg_argv.reserve( arg_strings.size() );
    for ( auto& s : arg_strings ) arg_argv.push_back( s.data() );

    // Parsing REJECTS by throwing (the fp64 capability refusal and
    // validateInputs used to call exit(1); the GUI now builds a candidate
    // SystemParameters from a Launch runstring with a window open, where killing
    // the process is not acceptable). The CLI's contract is unchanged: message
    // on stderr, non-zero exit code.
    std::unique_ptr<PHOENIX::SystemParameters> system_ptr;
    try {
        system_ptr = std::make_unique<PHOENIX::SystemParameters>( (int)arg_argv.size(), arg_argv.data() );
    } catch ( const std::exception& e ) {
        PHOENIX::print::error( e.what() );
        return 1;
    }
    PHOENIX::SystemParameters& system = *system_ptr;

    // Developer hook: serialize the parsed system, re-parse that runstring and
    // serialize again. toRunstring() is how a run is rebuilt (the GUI relaunch
    // path, --harness), so it must be a fixed point. Checked before every run
    // mode because it needs neither a device nor a solver.
    if ( system.test_runstring_roundtrip )
        return PHOENIX::runstringRoundtripTest( system );

    // Run modes. Every backend/device failure is reported by throwing (see
    // PHOENIX::fatal in misc/commandline_io.hpp), so the whole dispatch is
    // wrapped: a FatalError has already printed its pretty message and just
    // needs the non-zero exit code, while any other exception is reported here.
    // This replaces a bare std::terminate/abort for run-mode errors.
    {
        const char* mode = system.benchmark.kernels.enabled ? "isolated kernel benchmark"
                         : !system.harness.spec.empty()       ? "benchmark harness"
                         : !system.disableRender              ? "interactive GUI"
                                                              : "headless simulation";
        PHOENIX::print::debug( std::string( "Run mode: " ) + mode + "  (argv " + std::to_string( arg_argv.size() ) + " tokens)" );
    }
    try {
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

        // GUI vs headless is decided by the single disableRender switch (compile-time
        // SFML_RENDER plus the runtime -norender/-nosfml flags, resolved in
        // system_initialization.cpp). Both benchmark modes above are headless by
        // definition and therefore take precedence.
        if ( !system.disableRender )
            return PHOENIX::GuiMode::run( system, project, boot_tokens );

        return PHOENIX::Harness::runSimulation( system, project );
    } catch ( const PHOENIX::FatalError& ) {
        return 1; // already reported by PHOENIX::fatal
    } catch ( const std::exception& e ) {
        PHOENIX::print::error( e.what() );
        return 1;
    }
}
