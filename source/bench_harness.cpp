/**
 * @file bench_harness.cpp
 * @brief The config-matrix harness: a clean and an instrumented pass per spec line.
 */

#include "bench_harness.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "backend/kernel_timing.hpp"
#include "compute/device.hpp"
#include "misc/benchmark_export.hpp"
#include "misc/kernel_cost.hpp"
#include "misc/commandline_io.hpp"
#include "system/filehandler.hpp"
#include "misc/print.hpp"
#include "misc/timeit.hpp"
#include "solver/solver.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX::BenchHarness {

namespace {

/**
 * @brief One spec line's merged result from both passes.
 * The headline wall time comes from the clean pass because that is the number a plain CLI run of
 * the same runstring would produce. The instrumented pass supplies the per-kernel breakdown and
 * its own wall time, and the gap between the two is reported as the observer overhead rather than
 * folded into the headline: instrumentation is not free, and it is not equally costly on every
 * backend.
 */
struct ConfigResult {
    std::string label; ///< Summary label: grid, iterator and the multi / err-excl markers.
    std::string runstring;       ///< the spec line as written
    std::string resolved_config; ///< SystemParameters::toRunstring() after parsing
    std::string effective_argv;  ///< the full argv the harness ran, injections included
    size_t spec_index = 0;       ///< 0-based position of this config in the spec file
    bool twin      = false; ///< True when the system declares more than one state component.
    bool reservoir = false; ///< True when a declared matrix is excluded from the error estimate.
    BenchmarkExport::Metadata meta; ///< Run metadata of the instrumented pass, else of the clean pass.
    std::vector<BenchmarkExport::KernelStats> kernels; ///< Per-kernel breakdown of the instrumented pass.
    int    steps          = 0; ///< recorded steps of the clean pass (<= reps)

    double wall_median_us = 0.0; ///< clean pass, per step
    double wall_mean_us   = 0.0; ///< clean pass, per step

    int    instr_steps     = 0; ///< recorded steps of the instrumented pass
    double instr_median_us = 0.0; ///< Median wall time per step of the instrumented pass, in microseconds.
    double instr_mean_us   = 0.0; ///< Mean wall time per step of the instrumented pass, in microseconds.

    /**
     * @brief The instrumentation's own cost as a percentage of the clean wall time.
     * @return [double] 0 when either pass produced no usable timing.
     */
    double observerOverheadPct() const {
        if ( wall_median_us <= 0.0 || instr_median_us <= 0.0 ) return 0.0;
        return 100.0 * ( instr_median_us - wall_median_us ) / wall_median_us;
    }
};

/**
 * @brief Splits a spec line into tokens with the shared quote- and comment-aware reader.
 * @param[in] line [const std::string&] Spec line.
 * @return [std::vector<std::string>] The line's tokens.
 * @note Sharing the reader with `--runs` and `--config` is what lets a spec line carry a path
 * with spaces.
 */
std::vector<std::string> tokenize( const std::string& line ) {
    return PHOENIX::CLIO::tokenizeConfigLine( line );
}

/**
 * @brief Joins tokens with single spaces, for display and for the recorded runstring.
 * @param[in] toks [const std::vector<std::string>&] Tokens to join.
 * @return [std::string] The tokens separated by single spaces.
 */
std::string join( const std::vector<std::string>& toks ) {
    std::string out;
    for ( const auto& t : toks ) {
        if ( !out.empty() ) out += ' ';
        out += t;
    }
    return out;
}

/**
 * @brief The shared sample reducer, so every timing path in PHOENIX reduces alike.
 */
using KernelTiming::medianOf;

/**
 * @brief Sums the per-kernel mean times of one breakdown.
 * @param[in] kernels [const std::vector<BenchmarkExport::KernelStats>&] Per-kernel statistics of one breakdown.
 * @return [double] Sum of the kernels' mean times in microseconds.
 */
double sumKernelMeans( const std::vector<BenchmarkExport::KernelStats>& kernels ) {
    double s = 0.0;
    for ( const auto& k : kernels ) s += k.mean_us;
    return s;
}

/**
 * @brief Removes the per-config scratch output directory.
 * The retry loop exists because the session's asynchronous writer may still hold the directory
 * when its FileHandler is destroyed. Only directories the harness created are removed; a
 * runstring that brought its own `--path` is never touched.
 * @param[in] work_path [const std::string&] Scratch directory to remove.
 */
void cleanupWorkDir( const std::string& work_path ) {
    std::error_code ec;
    for ( int attempt = 0; attempt < 5 && std::filesystem::exists( work_path, ec ); ++attempt ) {
        std::filesystem::remove_all( work_path, ec );
        if ( ec ) ec.clear();
        std::this_thread::sleep_for( std::chrono::milliseconds( 100 ) );
    }
}

/**
 * @brief One measured run of a spec line, clean or instrumented.
 * @note Both passes are identical apart from the injected `--benchmark`, so the difference
 * between their wall times is exactly the observer effect.
 */
struct PassResult {
    bool ok = false; ///< True when the run completed and produced timings.
    int    steps     = 0; ///< Number of recorded steps.
    double median_us = 0.0; ///< Median wall time per step in microseconds.
    double mean_us   = 0.0; ///< Mean wall time per step in microseconds.
    std::vector<BenchmarkExport::KernelStats> kernels; ///< instrumented pass only
    BenchmarkExport::Metadata meta; ///< Run metadata collected after the run.
    std::string resolved_config; ///< SystemParameters::toRunstring() after parsing.
    std::string effective_argv; ///< The full argv the pass ran, injections included.
    std::string label; ///< Summary label: grid, iterator and the multi / err-excl markers.
    bool twin      = false; ///< True when the system declares more than one state component.
    bool reservoir = false; ///< True when a declared matrix is excluded from the error estimate.
};

/**
 * @brief Runs one spec line once, clean or instrumented, and collects its timing.
 * `--benchmark` is injected bare, with no `every` argument, because the drive loop bounds the
 * step count itself and the aggregation slices the warmup off the front. The output path is
 * redirected to the per-config scratch directory. `--config` is expanded here as well, so the
 * harness measures the configuration the line names.
 * @param[in] tokens [const std::vector<std::string>&] Spec line tokens.
 * @param[in] cfg [const SystemParameters::HarnessConfig&] Harness configuration (warm-up, reps and related limits).
 * @param[in] work_path [const std::string&] Per-config scratch output directory.
 * @param[in] instrumented [bool] true to inject `--benchmark`, which is what fills the per-kernel rows.
 * @return [PassResult] The pass result; ok stays false when the run threw.
 */
PassResult runPass( const std::vector<std::string>& tokens, const SystemParameters::HarnessConfig& cfg,
                    const std::string& work_path, bool instrumented ) {
    PassResult pr;
    try {
        std::vector<std::string> args;
        args.reserve( tokens.size() + 5 );
        args.push_back( "phoenix" );
        for ( const auto& t : tokens ) args.push_back( t );
        if ( instrumented ) args.push_back( "--benchmark" );
        args.push_back( "--path" );
        args.push_back( work_path );
        args = PHOENIX::expandConfigTokens( std::move( args ) );

        pr.effective_argv = join( std::vector<std::string>( args.begin() + 1, args.end() ) );

        std::vector<char*> argv;
        argv.reserve( args.size() );
        for ( auto& a : args ) argv.push_back( a.data() );

        SystemParameters system( (int)argv.size(), argv.data() );
        Compute::Device::select( system.backend, system.cuda_device );
        Compute::Device::bindCurrentThread( system.backend, system.cuda_device );

        TimeIt::clear();
        KernelCostStore::clear();
        auto solver = SolverFactory::create( system );
        solver->initialize();

        const int total_steps = cfg.warmup + cfg.reps;
        std::vector<double> wall;
        wall.reserve( cfg.reps );

        Type::uint32 prev_iteration = system.iteration;
        while ( system.p.t < system.t_max && system.iteration < total_steps ) {
            const auto t0 = std::chrono::high_resolution_clock::now();
            if ( !solver->iterate() ) break;
            const auto t1 = std::chrono::high_resolution_clock::now();
            const Type::uint32 advanced = system.iteration - prev_iteration;
            prev_iteration = system.iteration;
            if ( system.iteration > cfg.warmup && advanced > 0 )
                wall.push_back( std::chrono::duration<double, std::micro>( t1 - t0 ).count()
                                / double( advanced ) );
        }
        solver->finalize();

        pr.steps     = (int)wall.size();
        pr.median_us = medianOf( wall );
        pr.mean_us   = pr.steps > 0 ? std::accumulate( wall.begin(), wall.end(), 0.0 ) / pr.steps : 0.0;

        {
            const auto& doc = System::activeDocument();
            const std::size_t ncomp = doc.stateMatrices().size();
            pr.twin = ncomp > 1;
            pr.reservoir = false;
            for ( int ci : doc.stateMatrices() )
                if ( doc.matrices[(std::size_t)ci].error_exclude ) { pr.reservoir = true; break; }
        }
        pr.meta            = BenchmarkExport::collectMetadata( system );
        pr.resolved_config = system.toRunstring();
        pr.label = std::to_string( system.p.N_c ) + "x" + std::to_string( system.p.N_r ) + " " + system.iterator +
                   ( pr.twin ? " multi" : "" ) + ( pr.reservoir ? " err-excl" : "" );

        if ( instrumented ) {
            const int every = std::max( 1, system.benchmark.every );
            BenchmarkExport::AggregateOptions opts;
            opts.warmup = ( cfg.warmup + every - 1 ) / every;
            pr.kernels = BenchmarkExport::aggregateKernels( opts );
        }

        pr.ok = true;
        return pr;
    } catch ( const std::exception& e ) {
        PHOENIX::print::error( std::string( instrumented ? "Instrumented" : "Clean" ) +
                                        " pass failed: " + std::string( e.what() ) );
        return pr;
    }
}

/**
 * @brief Runs one spec line as two passes and appends the merged result.
 * The clean pass runs first and the instrumented one second, because each pass clears TimeIt and
 * KernelCostStore on entry, so this ordering leaves the store holding the instrumented data the
 * breakdown must come from. The step count is divided by the steps iterate() actually advanced,
 * so a batched replay is still reported per step. HarnessConfig::warmup counts steps while
 * AggregateOptions::warmup counts samples, so it is converted using the read-back cadence or the
 * aggregation would discard more samples than exist and drop every kernel. measured_it_s is
 * derived here rather than taken from collectMetadata, whose generic figure divides by a
 * runtime sum this loop never records.
 * @param[in] tokens [const std::vector<std::string>&] Spec line tokens.
 * @param[in] cfg [const SystemParameters::HarnessConfig&] Harness configuration (warm-up, reps and related limits).
 * @param[in] out_dir [const std::string&] Output directory of the harness run.
 * @param[in] index [size_t] 0-based position of the config in the spec file.
 * @param[in] run_id [const std::string&] Run identifier of the harness run.
 * @param[in] work_path [const std::string&] Per-config scratch output directory.
 * @param[in,out] out [std::vector<ConfigResult>&] Receives the config's result when at least one pass succeeded.
 * @return [bool] false when neither pass succeeded; the harness then continues with the next config.
 */
bool runOneConfig( const std::vector<std::string>& tokens, const SystemParameters::HarnessConfig& cfg,
                   const std::string& out_dir, size_t index, const std::string& run_id,
                   const std::string& work_path, std::vector<ConfigResult>& out ) {
    const PassResult clean = runPass( tokens, cfg, work_path, false );
    cleanupWorkDir( work_path );
    const PassResult instr = runPass( tokens, cfg, work_path, true );
    if ( !clean.ok && !instr.ok ) return false;

    const PassResult& desc = instr.ok ? instr : clean;

    ConfigResult r;
    r.twin            = desc.twin;
    r.reservoir       = desc.reservoir;
    r.meta            = desc.meta;
    r.kernels         = instr.kernels;
    r.resolved_config = desc.resolved_config;
    r.effective_argv  = clean.ok ? clean.effective_argv : instr.effective_argv;
    r.label           = desc.label;
    r.runstring       = join( tokens );
    r.spec_index      = index;

    r.steps          = clean.steps;
    r.wall_median_us = clean.median_us;
    r.wall_mean_us   = clean.mean_us;
    r.instr_steps     = instr.steps;
    r.instr_median_us = instr.median_us;
    r.instr_mean_us   = instr.mean_us;

    const double headline = r.wall_median_us > 0.0 ? r.wall_median_us : r.instr_median_us;
    r.meta.measured_it_s = headline > 0.0 ? 1.0e6 / headline : 0.0;

    if ( cfg.detail ) {
        const auto base = ( std::filesystem::path( out_dir ) /
                            ( "config_" + std::to_string( index ) + "_benchmark_" + run_id ) ).string();
        BenchmarkExport::exportToJson( base + ".json", r.meta, r.kernels );
        BenchmarkExport::exportToCsv( base + ".csv", r.kernels );
        BenchmarkExport::exportSeriesCsv( base + "_series.csv" );
    }

    out.push_back( std::move( r ) );
    return true;
}

/**
 * @brief Prints the summary table, with `n/a` for a config whose breakdown is empty.
 * @param[in] results [const std::vector<ConfigResult>&] Results to print.
 */
void printTable( const std::vector<ConfigResult>& results ) {
    std::ostringstream out;
    out << "\n========== Benchmark Harness Summary ==========\n";
    out << std::left << std::setw( 26 ) << "config"
        << std::setw( 8 ) << "steps"
        << std::setw( 13 ) << "median_us"
        << std::setw( 13 ) << "mean_us"
        << std::setw( 13 ) << "instr_us"
        << std::setw( 12 ) << "observer"
        << std::setw( 14 ) << "kernel_us" << "\n";
    out << std::string( 99, '-' ) << "\n";
    for ( const auto& r : results ) {
        std::ostringstream obs;
        obs << std::fixed << std::setprecision( 1 ) << std::showpos << r.observerOverheadPct() << "%";
        out << std::left << std::setw( 26 ) << r.label
            << std::setw( 8 ) << r.steps
            << std::setw( 13 ) << std::fixed << std::setprecision( 3 ) << r.wall_median_us
            << std::setw( 13 ) << r.wall_mean_us
            << std::setw( 13 ) << r.instr_median_us
            << std::setw( 12 ) << obs.str();
        if ( r.kernels.empty() ) out << std::setw( 14 ) << "n/a";
        else                     out << std::setw( 14 ) << sumKernelMeans( r.kernels );
        out << "\n";
    }
    out << std::string( 99, '-' ) << "\n";
    out << "  median/mean = per-step wall time of the CLEAN pass (no --benchmark); this is the\n"
           "                number that should match a plain CLI run of the same runstring.\n"
           "  instr_us    = same measurement with --benchmark on, which is where kernel_us comes from.\n"
           "  observer    = how much the instrumentation itself costs. It is NOT comparable across\n"
           "                backends: CUDA carries per-kernel event nodes inside the captured graph,\n"
           "                Vulkan writes timestamps into an already-serial command buffer.\n"
           "  kernel_us   = sum of per-kernel means, measured during the instrumented pass.\n";

    for ( const auto& r : results )
        out << "\n" << BenchmarkExport::textSummary( r.meta, r.kernels ) << "\n";

    PHOENIX::print::raw( out.str() );
}

/**
 * @brief Appends one row per config to the versioned summary CSV.
 * The schema version lives in the file name, so an existing v1 file keeps its old column set and
 * is never appended to with a different one. An empty per-kernel breakdown is written as an empty
 * cell: a blank means "not measured", while 0.000 would read as a real, impossible measurement.
 * @param[in] out_dir [const std::string&] Output directory, ending in a path separator.
 * @param[in] run_id [const std::string&] Run identifier written to the first column.
 * @param[in] results [const std::vector<ConfigResult>&] Results to write, one row each.
 */
void appendSummaryCsv( const std::string& out_dir, const std::string& run_id,
                       const std::vector<ConfigResult>& results ) {
    const std::string path = out_dir + "benchmark_harness_v2.csv";
    const bool new_file = !std::filesystem::exists( path );
    std::ofstream f( path, std::ios::app );
    if ( !f.is_open() ) {
        PHOENIX::print::error( "Cannot write summary CSV " + path );
        return;
    }
    if ( new_file )
        f << "run_id,timestamp,git_commit,version,precision,gpu,grid,iterator,twin,reservoir,"
             "spec_index,config,steps,median_us_iter,mean_us_iter,kernel_us_iter,"
             "instr_median_us_iter,instr_mean_us_iter,observer_overhead_pct\n";
    f << std::fixed << std::setprecision( 3 );
    for ( const auto& r : results ) {
        f << run_id << "," << BenchmarkExport::csvEscape( r.meta.timestamp ) << ","
          << BenchmarkExport::csvEscape( r.meta.git_commit ) << ","
          << BenchmarkExport::csvEscape( r.meta.phoenix_version ) << ","
          << BenchmarkExport::csvEscape( r.meta.precision ) << ","
          << BenchmarkExport::csvEscape( r.meta.gpu_name ) << ","
          << r.meta.N_c << "x" << r.meta.N_r << ","
          << BenchmarkExport::csvEscape( r.meta.iterator ) << ","
          << ( r.twin ? "on" : "off" ) << ","
          << ( r.reservoir ? "on" : "off" ) << ","
          << r.spec_index << "," << BenchmarkExport::csvEscape( r.runstring ) << ","
          << r.steps << "," << r.wall_median_us << "," << r.wall_mean_us << ",";
        if ( !r.kernels.empty() ) f << sumKernelMeans( r.kernels );
        f << "," << r.instr_median_us << "," << r.instr_mean_us << "," << r.observerOverheadPct() << "\n";
    }
}

/**
 * @brief Writes the human-readable per-run report, one section per config.
 * @param[in] out_dir [const std::string&] Output directory, ending in a path separator.
 * @param[in] run_id [const std::string&] Run identifier used in the report name and header.
 * @param[in] cfg [const SystemParameters::HarnessConfig&] Harness configuration echoed in the report header.
 * @param[in] results [const std::vector<ConfigResult>&] Results to report, one section each.
 * @note The report repeats the effective runstring and the resolved config so a number can be
 * reproduced without guessing at the defaults.
 */
void writeReportFile( const std::string& out_dir, const std::string& run_id,
                      const SystemParameters::HarnessConfig& cfg,
                      const std::vector<ConfigResult>& results ) {
    const std::string path = out_dir + "benchmark_harness_" + run_id + ".txt";
    std::ofstream f( path );
    if ( !f.is_open() ) {
        PHOENIX::print::error( "Cannot write harness report " + path );
        return;
    }
    f << "========== PHOENIX Benchmark Harness Report ==========\n";
    if ( !results.empty() ) {
        f << "program version : " << results.front().meta.phoenix_version << "\n";
        f << "git commit      : " << results.front().meta.git_commit << "\n";
        f << "precision       : " << results.front().meta.precision << "\n";
        f << "device          : " << results.front().meta.gpu_name << "\n";
    }
    f << "run id          : " << run_id << "\n";
    f << "timestamp       : " << ( results.empty() ? std::string( "-" ) : results.front().meta.timestamp ) << "\n";
    f << "spec file       : " << cfg.spec << "\n";
    f << "warmup / reps   : " << cfg.warmup << " / " << cfg.reps << "\n";
    f << "results dir     : " << out_dir << "\n";
    f << "\nEach config is run TWICE: a clean pass (no --benchmark) for the headline wall time,\n"
         "and an instrumented pass (--benchmark) for the per-kernel breakdown. Only the clean\n"
         "pass is comparable to a plain CLI run. Per-kernel times come from CUDA events on the\n"
         "CUDA backend and from Vulkan timestamp queries on the Vulkan one, so the kernel sums\n"
         "are indicative across backends, not authoritative.\n";
    f << std::string( 78, '=' ) << "\n";

    for ( size_t i = 0; i < results.size(); ++i ) {
        const auto& r = results[i];
        f << "\n--- Config " << i + 1 << "/" << results.size() << ": " << r.label << " ---\n";
        f << "runstring (as written): " << r.runstring << "\n";
        f << "grid      : " << r.meta.N_c << " x " << r.meta.N_r << "\n";
        f << "iterator  : " << r.meta.iterator << "\n";
        f << "twin      : " << ( r.twin ? "on" : "off" ) << "\n";
        f << "reservoir : " << ( r.reservoir ? "on" : "off" ) << "\n";
        f << "steps     : " << r.steps << "\n";
        f << std::fixed << std::setprecision( 3 );
        f << "median us/iter : " << r.wall_median_us << "   (CLEAN pass, no --benchmark -- compare this to a CLI run)\n";
        f << "mean us/iter   : " << r.wall_mean_us << "\n";
        f << "instrumented   : " << r.instr_median_us << " median / " << r.instr_mean_us << " mean us/iter over "
          << r.instr_steps << " steps (--benchmark on)\n";
        f << "observer cost  : " << std::showpos << std::setprecision( 1 ) << r.observerOverheadPct() << "%"
          << std::noshowpos << std::setprecision( 3 )
          << "   (instrumentation overhead; NOT comparable across backends)\n";
        f << "kernel us/iter : ";
        if ( r.kernels.empty() ) f << "n/a (no kernel crossed the --benchmark read-back cadence)";
        else                     f << sumKernelMeans( r.kernels ) << " (sum of per-kernel means, instrumented pass)";
        f << "\n";

        f << "\neffective runstring (clean pass):\n  PHOENIX " << r.effective_argv << "\n";

        f << "\nresolved config:\n" << std::string( 78, '-' ) << "\n";
        f << r.resolved_config;
        if ( !r.resolved_config.empty() && r.resolved_config.back() != '\n' ) f << "\n";
        f << std::string( 78, '-' ) << "\n";

        f << "\n" << BenchmarkExport::textSummary( r.meta, r.kernels ) << "\n";
    }
}

}

int run( const SystemParameters& system ) {
    const auto& cfg = system.harness;

    std::string out_dir = cfg.path.empty() ? system.filehandler.outputPath + "benchmarks/"
                                           : cfg.path;
    if ( !out_dir.empty() && out_dir.back() != '/' && out_dir.back() != '\\' ) out_dir += '/';
    const std::string work_path = out_dir + "work/";

    std::error_code ec;
    std::filesystem::create_directories( out_dir, ec );
    if ( ec ) {
        PHOENIX::print::error( "Cannot create harness output dir " + out_dir );
        return 1;
    }

    std::ifstream spec( cfg.spec );
    if ( !spec.is_open() ) {
        PHOENIX::print::error( "Cannot open harness spec file " + cfg.spec );
        return 1;
    }

    std::vector<std::vector<std::string>> configs;
    std::string line;
    while ( std::getline( spec, line ) ) {
        auto toks = tokenize( line );
        if ( toks.empty() || toks[0][0] == '#' ) continue;
        configs.push_back( std::move( toks ) );
    }
    if ( configs.empty() ) {
        PHOENIX::print::error( "Harness spec contains no configs" );
        return 1;
    }

    const std::string run_id = BenchmarkExport::makeRunId();
    PHOENIX::print::info( "Benchmark harness: " + std::to_string( configs.size() ) + " config(s), warmup=" +
                                    std::to_string( cfg.warmup ) + ", reps=" + std::to_string( cfg.reps ) +
                                    ", results -> " + out_dir );

    std::vector<ConfigResult> results;
    size_t index = 0;
    for ( const auto& toks : configs ) {
        PHOENIX::print::info( "[" + std::to_string( index + 1 ) + "/" + std::to_string( configs.size() ) + "] " + join( toks ), PHOENIX::print::Style::Secondary );
        runOneConfig( toks, cfg, out_dir, index, run_id, work_path, results );
        cleanupWorkDir( work_path );
        index++;
    }

    if ( results.empty() ) {
        PHOENIX::print::error( "No config completed — aborting report" );
        return 1;
    }

    printTable( results );
    appendSummaryCsv( out_dir, run_id, results );
    writeReportFile( out_dir, run_id, cfg, results );
    PHOENIX::print::info( "Harness summary appended to " + out_dir + "benchmark_harness_v2.csv" );
    PHOENIX::print::info( "Harness report written to " + out_dir + "benchmark_harness_" + run_id + ".txt" );
    return 0;
}

}


