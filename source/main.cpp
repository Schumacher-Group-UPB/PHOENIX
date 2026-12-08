/**
 * @file main.cpp
 * @brief Process entry point and run-mode dispatch.
 */

/**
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
#include "bench_runs.hpp"
#include "gui_mode.hpp"
#include "compare_mode.hpp"
#include "system/launch_validation.hpp"
#include "harness.hpp"

#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <vector>

/**
 * @brief Reports the uncaught exception driving std::terminate on stderr, then aborts.
 */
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

/**
 * @brief Parses the command line and hands the run to exactly one mode.
 * `--project` is a run directive rather than a solver parameter, so it is stripped before
 * SystemParameters is built; for an import the loaded project's runstring is prepended so the
 * explicit CLI arguments still win. The original tokens are kept separately because the GUI
 * replays the same precedence for a project imported later from its Setup screen. Parsing
 * reports failures by throwing (the GUI parses candidate runstrings with a window open, where
 * exiting is not acceptable), so the dispatch is wrapped and a FatalError only needs the exit
 * code, and a UsageError (an unknown flag) exits with 2. Modes are tried most-specific first: isolated kernel benchmark, matrix comparison, harness, production
 * batch, then GUI or headless, because the benchmark modes are headless by definition.
 * @param[in] argc [int] Number of command-line tokens, including the program name.
 * @param[in,out] argv [char* []] Command-line tokens; argv[0] is the program name.
 * @return [int] The process exit status; non-zero for a rejected command line or a failed run.
 */
int main( int argc, char* argv[] ) {
    std::set_terminate( phoenixTerminate );
    auto raw_config = PHOENIX::readConfigFromFile( argc, argv );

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

    bool validate_mode = false;
    for ( const std::string& a : arg_strings )
        if ( a == "--validate" ) validate_mode = true;

    std::unique_ptr<PHOENIX::SystemParameters> system_ptr;
    try {
        system_ptr = std::make_unique<PHOENIX::SystemParameters>( (int)arg_argv.size(), arg_argv.data() );
    } catch ( const PHOENIX::UsageError& e ) {
        PHOENIX::print::error( e.what() );
        return 2;
    } catch ( const std::exception& e ) {
        PHOENIX::print::error( e.what() );
        return validate_mode ? 2 : 1;
    }
    PHOENIX::SystemParameters& system = *system_ptr;

    if ( system.test_parse_only )
        return 0;

    if ( system.validate_only ) {
        const PHOENIX::LaunchChecks checks = PHOENIX::checkLaunch( system );
        PHOENIX::print::plain( system.toRunstring() );
        system.reportZones();
        for ( const std::string& w : checks.warnings ) PHOENIX::print::warn( w );
        for ( const std::string& e : checks.errors ) PHOENIX::print::error( e );
        PHOENIX::print::info( checks.errors.empty() ? "Validation passed." : "Validation failed." );
        return checks.errors.empty() ? 0 : 2;
    }

    if ( system.test_runstring_roundtrip )
        return PHOENIX::runstringRoundtripTest( system );

    system.reportZones();

    {
        const char* mode = system.benchmark.kernels.enabled ? "isolated kernel benchmark"
                         : system.compare.enabled()           ? "matrix comparison"
                         : !system.harness.spec.empty()       ? "benchmark harness"
                         : !system.runs.spec.empty()          ? "production batch"
                         : !system.disableRender              ? "interactive GUI"
                                                              : "headless simulation";
        PHOENIX::print::debug( std::string( "Run mode: " ) + mode + "  (argv " + std::to_string( arg_argv.size() ) + " tokens)" );
    }
    try {
        if ( system.benchmark.kernels.enabled )
            return PHOENIX::BenchKernels::run( system );

        if ( system.compare.enabled() )
            return PHOENIX::CompareMode::run( system );

        if ( !system.harness.spec.empty() )
            return PHOENIX::BenchHarness::run( system );

        if ( !system.runs.spec.empty() )
            return PHOENIX::BenchRuns::run( system );

        if ( !system.disableRender )
            return PHOENIX::GuiMode::run( system, project, boot_tokens );

        return PHOENIX::Harness::runSimulation( system, project );
    } catch ( const PHOENIX::FatalError& ) {
        return 1;
    } catch ( const std::exception& e ) {
        PHOENIX::print::error( e.what() );
        return 1;
    }
}

