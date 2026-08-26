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
#include <cuda_runtime.h>

#include "misc/benchmark_export.hpp"
#include "misc/kernel_cost.hpp"
#include "misc/commandline_io.hpp"
#include "misc/timeit.hpp"
#include "solver/solver.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX::BenchHarness {

namespace {

struct ConfigResult {
    std::string label;
    std::string runstring;       // the spec line as written
    std::string resolved_config; // SystemParameters::toRunstring() after parsing
    std::string effective_argv;  // the FULL argv the harness ran, injections included
    bool twin      = false;
    bool reservoir = false;
    BenchmarkExport::Metadata meta;
    std::vector<BenchmarkExport::KernelStats> kernels;
    int    steps          = 0; // recorded steps (<= reps)

    // Headline wall time: the CLEAN pass, run WITHOUT --benchmark. This is the
    // number that must agree with a plain CLI run of the same runstring.
    double wall_median_us = 0.0;
    double wall_mean_us   = 0.0;

    // The instrumented pass (with --benchmark), which is where the per-kernel
    // breakdown comes from. Its wall time is reported separately rather than as
    // the headline because the instrumentation is not free -- and it is not
    // EQUALLY not-free across backends: CUDA carries per-kernel event nodes
    // inside the captured graph, which costs it far more than Vulkan's
    // in-command-buffer timestamps cost Vulkan. Reporting only this number made
    // the harness rank the two backends the opposite way round from a real run.
    int    instr_steps     = 0;
    double instr_median_us = 0.0;
    double instr_mean_us   = 0.0;

    // (instrumented - clean) / clean, in percent. The observer effect, made a
    // reported metric instead of a silent bias.
    double observerOverheadPct() const {
        if ( wall_median_us <= 0.0 || instr_median_us <= 0.0 ) return 0.0;
        return 100.0 * ( instr_median_us - wall_median_us ) / wall_median_us;
    }
};

std::vector<std::string> tokenize( const std::string& line ) {
    std::vector<std::string> out;
    std::istringstream iss( line );
    std::string tok;
    while ( iss >> tok ) out.push_back( tok );
    return out;
}

std::string join( const std::vector<std::string>& toks ) {
    std::string out;
    for ( const auto& t : toks ) {
        if ( !out.empty() ) out += ' ';
        out += t;
    }
    return out;
}

double medianOf( std::vector<double> v ) {
    if ( v.empty() ) return 0.0;
    const auto mid = v.begin() + v.size() / 2;
    std::nth_element( v.begin(), mid, v.end() );
    if ( v.size() % 2 == 1 ) return *mid;
    return ( *std::max_element( v.begin(), mid ) + *mid ) / 2.0;
}

double sumKernelMeans( const std::vector<BenchmarkExport::KernelStats>& kernels ) {
    double s = 0.0;
    for ( const auto& k : kernels ) s += k.mean_us;
    return s;
}

// Removes the per-config scratch output dir once its SystemParameters/FileHandler
// are destroyed (the async writer queue is drained on destruction). Only touches
// dirs the harness itself created — a runstring with its own --path is left alone.
void cleanupWorkDir( const std::string& work_path ) {
    std::error_code ec;
    for ( int attempt = 0; attempt < 5 && std::filesystem::exists( work_path, ec ); ++attempt ) {
        std::filesystem::remove_all( work_path, ec );
        if ( ec ) ec.clear();
        std::this_thread::sleep_for( std::chrono::milliseconds( 100 ) );
    }
}

// One measured run of a spec line. `instrumented` decides whether --benchmark is
// injected; everything else about the two passes is identical, which is the
// point -- the difference between their wall times IS the observer effect.
struct PassResult {
    bool ok = false;
    int    steps     = 0;
    double median_us = 0.0;
    double mean_us   = 0.0;
    // Filled from the instrumented pass only (the clean pass records no kernels).
    std::vector<BenchmarkExport::KernelStats> kernels;
    BenchmarkExport::Metadata meta;
    std::string resolved_config;
    std::string effective_argv;
    std::string label;
    bool twin      = false;
    bool reservoir = false;
};

PassResult runPass( const std::vector<std::string>& tokens, const SystemParameters::HarnessConfig& cfg,
                    const std::string& work_path, bool instrumented ) {
    PassResult pr;
    try {
        // Full runstring + scratch output, and --benchmark only on the
        // instrumented pass. The step count is capped by the drive loop
        // (warmup + reps), so only the bare flag is injected — the aggregation
        // below slices the warmup off the front.
        std::vector<std::string> args;
        args.reserve( tokens.size() + 5 );
        args.push_back( "phoenix" );
        for ( const auto& t : tokens ) args.push_back( t );
        if ( instrumented ) args.push_back( "--benchmark" );
        args.push_back( "--path" );
        args.push_back( work_path );

        // G3: what the harness ACTUALLY ran, injections included, so a reader can
        // paste it and reproduce the number instead of guessing at the defaults.
        pr.effective_argv = join( std::vector<std::string>( args.begin() + 1, args.end() ) );

        std::vector<char*> argv;
        argv.reserve( args.size() );
        for ( auto& a : args ) argv.push_back( a.data() );

        SystemParameters system( (int)argv.size(), argv.data() );
        cudaSetDevice( system.cuda_device );

        TimeIt::clear();
        // The cost model is per-configuration (bytes depend on the grid), so it
        // must not survive into the next config's report — nor from the clean
        // pass into the instrumented one.
        KernelCostStore::clear();
        auto solver = SolverFactory::create( system );
        solver->initialize();

        const int total_steps = cfg.warmup + cfg.reps;
        std::vector<double> wall;
        wall.reserve( cfg.reps );

        while ( system.p.t < system.t_max && system.iteration < total_steps ) {
            const auto t0 = std::chrono::high_resolution_clock::now();
            if ( !solver->iterate() ) break;
            const auto t1 = std::chrono::high_resolution_clock::now();
            if ( system.iteration > cfg.warmup )
                wall.push_back( std::chrono::duration<double, std::micro>( t1 - t0 ).count() );
        }
        solver->finalize();

        pr.steps     = (int)wall.size();
        pr.median_us = medianOf( wall );
        pr.mean_us   = pr.steps > 0 ? std::accumulate( wall.begin(), wall.end(), 0.0 ) / pr.steps : 0.0;

        pr.twin            = system.use_twin_mode;
        pr.reservoir       = system.use_reservoir;
        pr.meta            = BenchmarkExport::collectMetadata( system );
        pr.resolved_config = system.toRunstring();
        pr.label = std::to_string( system.p.N_c ) + "x" + std::to_string( system.p.N_r ) + " " + system.iterator +
                   ( system.use_twin_mode ? " tetm" : "" ) + ( system.use_reservoir ? " res" : "" );

        if ( instrumented ) {
            // Per-kernel breakdown from the existing instrumentation store.
            //
            // UNIT CONVERSION, and it is load-bearing: HarnessConfig::warmup counts
            // STEPS, while AggregateOptions::warmup counts SAMPLES. Those were the
            // same thing while every step produced a sample, but the plan's
            // timestamps are now read back only every --benchmark every steps. Passing
            // the step count straight through discarded far more samples than exist
            // (200 steps of warmup against ~70 samples), which dropped every kernel
            // from the report and left "kernel us/iter: 0.000".
            const int every = std::max( 1, system.benchmark.every );
            BenchmarkExport::AggregateOptions opts;
            opts.warmup = ( cfg.warmup + every - 1 ) / every;
            pr.kernels = BenchmarkExport::aggregateKernels( opts );
        }

        pr.ok = true;
        return pr;
    } catch ( const std::exception& e ) {
        std::cout << CLIO::prettyPrint( std::string( instrumented ? "Instrumented" : "Clean" ) +
                                        " pass failed: " + std::string( e.what() ), CLIO::Control::Error ) << std::endl;
        return pr;
    }
}

// Runs one spec line TWICE — once clean, once instrumented — and appends the
// merged result to `out`. Returns false on failure (reported, harness continues
// with the next config).
//
// Two passes rather than one because the instrumentation is not free and, worse,
// is not equally not-free across backends: injecting --benchmark into every
// config made the harness report a CUDA wall time ~80% above the same config's
// real CLI rate while barely moving Vulkan's, which inverted the ranking. The
// clean pass restores a headline number that matches the CLI; the instrumented
// pass still supplies the per-kernel breakdown, and the gap between them is
// reported as the observer overhead.
bool runOneConfig( const std::vector<std::string>& tokens, const SystemParameters::HarnessConfig& cfg,
                   const std::string& out_dir, size_t index, const std::string& run_id,
                   const std::string& work_path, std::vector<ConfigResult>& out ) {
    // Clean first: the instrumented pass clears TimeIt / KernelCostStore at its
    // start, so this ordering leaves the kernel store holding the instrumented
    // pass's data, which is the one the breakdown must come from.
    const PassResult clean = runPass( tokens, cfg, work_path, /*instrumented=*/false );
    cleanupWorkDir( work_path );
    const PassResult instr = runPass( tokens, cfg, work_path, /*instrumented=*/true );
    if ( !clean.ok && !instr.ok ) return false;

    // Metadata/labels come from whichever pass ran; they are identical by
    // construction apart from the injected flag.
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

    r.steps          = clean.steps;
    r.wall_median_us = clean.median_us;
    r.wall_mean_us   = clean.mean_us;
    r.instr_steps     = instr.steps;
    r.instr_median_us = instr.median_us;
    r.instr_mean_us   = instr.mean_us;

    // The harness times every step itself, so it knows the real rate exactly.
    // collectMetadata's generic figure does NOT apply here: it divides the
    // iteration count by TimeIt::totalRuntime(), which sums every recorded
    // timing. In a normal run that is dominated by the "Main-Loop" timer and
    // so approximates wall time, but this loop records no such timer -- the
    // sum was just the kernel times (0.049 s), giving an absurd 60270 it/s
    // against a real 4286.
    //
    // It is derived from the CLEAN pass: this figure is what gets compared
    // against a CLI run, and the instrumented pass is not that run.
    const double headline = r.wall_median_us > 0.0 ? r.wall_median_us : r.instr_median_us;
    r.meta.measured_it_s = headline > 0.0 ? 1.0e6 / headline : 0.0;

    // Optional deep-dive export, reusing the existing export primitives.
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

void printTable( const std::vector<ConfigResult>& results ) {
    std::cout << "\n========== Benchmark Harness Summary ==========\n";
    std::cout << std::left << std::setw( 26 ) << "config"
               << std::setw( 8 ) << "steps"
               << std::setw( 13 ) << "median_us"
               << std::setw( 13 ) << "mean_us"
               << std::setw( 13 ) << "instr_us"
               << std::setw( 12 ) << "observer"
               << std::setw( 14 ) << "kernel_us" << "\n";
    std::cout << std::string( 99, '-' ) << "\n";
    for ( const auto& r : results ) {
        std::ostringstream obs;
        obs << std::fixed << std::setprecision( 1 ) << std::showpos << r.observerOverheadPct() << "%";
        std::cout << std::left << std::setw( 26 ) << r.label
                  << std::setw( 8 ) << r.steps
                  << std::setw( 13 ) << std::fixed << std::setprecision( 3 ) << r.wall_median_us
                  << std::setw( 13 ) << r.wall_mean_us
                  << std::setw( 13 ) << r.instr_median_us
                  << std::setw( 12 ) << obs.str()
                  << std::setw( 14 ) << sumKernelMeans( r.kernels ) << "\n";
    }
    std::cout << std::string( 99, '-' ) << "\n";
    std::cout << "  median/mean = per-step wall time of the CLEAN pass (no --benchmark); this is the\n"
                 "                number that should match a plain CLI run of the same runstring.\n"
                 "  instr_us    = same measurement with --benchmark on, which is where kernel_us comes from.\n"
                 "  observer    = how much the instrumentation itself costs. It is NOT comparable across\n"
                 "                backends: CUDA carries per-kernel event nodes inside the captured graph,\n"
                 "                Vulkan writes timestamps into an already-serial command buffer.\n"
                 "  kernel_us   = sum of per-kernel means, measured during the instrumented pass.\n";

    // Per-config per-kernel breakdown (now includes medians).
    for ( const auto& r : results )
        std::cout << "\n" << BenchmarkExport::textSummary( r.meta, r.kernels ) << "\n";
}

void appendSummaryCsv( const std::string& out_dir, const std::string& run_id,
                       const std::vector<ConfigResult>& results ) {
    const std::string path = out_dir + "benchmark_harness.csv";
    const bool new_file = !std::filesystem::exists( path );
    std::ofstream f( path, std::ios::app );
    if ( !f.is_open() ) {
        std::cout << CLIO::prettyPrint( "Cannot write summary CSV " + path, CLIO::Control::Error ) << std::endl;
        return;
    }
    if ( new_file )
        f << "run_id,timestamp,git_commit,version,precision,gpu,grid,iterator,twin,reservoir,steps,median_us_iter,mean_us_iter,kernel_us_iter,instr_median_us_iter,instr_mean_us_iter,observer_overhead_pct\n";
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
          << r.steps << "," << r.wall_median_us << "," << r.wall_mean_us << ","
          << sumKernelMeans( r.kernels ) << ","
          << r.instr_median_us << "," << r.instr_mean_us << "," << r.observerOverheadPct() << "\n";
    }
}

// Human-readable per-run report (the "designated" benchmark results file): the
// complete runstring / resolved config, program version, and per-kernel stats.
void writeReportFile( const std::string& out_dir, const std::string& run_id,
                      const SystemParameters::HarnessConfig& cfg,
                      const std::vector<ConfigResult>& results ) {
    const std::string path = out_dir + "benchmark_harness_" + run_id + ".txt";
    std::ofstream f( path );
    if ( !f.is_open() ) {
        std::cout << CLIO::prettyPrint( "Cannot write harness report " + path, CLIO::Control::Error ) << std::endl;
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
        f << "kernel us/iter : " << sumKernelMeans( r.kernels ) << " (sum of per-kernel means, instrumented pass)\n";

        // The FULL argv the harness ran, injections and defaults included, so the
        // number above can be reproduced verbatim from a shell.
        f << "\neffective runstring (clean pass):\n  PHOENIX " << r.effective_argv << "\n";

        // Resolved configuration (all parameters after parsing/auto-calculation).
        f << "\nresolved config:\n" << std::string( 78, '-' ) << "\n";
        f << r.resolved_config;
        if ( !r.resolved_config.empty() && r.resolved_config.back() != '\n' ) f << "\n";
        f << std::string( 78, '-' ) << "\n";

        f << "\n" << BenchmarkExport::textSummary( r.meta, r.kernels ) << "\n";
    }
}

} // namespace

int run( const SystemParameters& system ) {
    const auto& cfg = system.harness;

    // Results dir: explicit `out` is an absolute path; empty defaults to the
    // configured data folder's benchmarks/ subfolder.
    std::string out_dir = cfg.path.empty() ? system.filehandler.outputPath + "benchmarks/"
                                           : cfg.path;
    if ( !out_dir.empty() && out_dir.back() != '/' && out_dir.back() != '\\' ) out_dir += '/';
    const std::string work_path = out_dir + "work/";

    std::error_code ec;
    std::filesystem::create_directories( out_dir, ec );
    if ( ec ) {
        std::cout << CLIO::prettyPrint( "Cannot create harness output dir " + out_dir, CLIO::Control::Error ) << std::endl;
        return 1;
    }

    std::ifstream spec( cfg.spec );
    if ( !spec.is_open() ) {
        std::cout << CLIO::prettyPrint( "Cannot open harness spec file " + cfg.spec, CLIO::Control::Error ) << std::endl;
        return 1;
    }

    std::vector<std::vector<std::string>> configs;
    std::string line;
    while ( std::getline( spec, line ) ) {
        auto toks = tokenize( line );
        if ( toks.empty() || toks[0][0] == '#' ) continue; // blank / comment
        configs.push_back( std::move( toks ) );
    }
    if ( configs.empty() ) {
        std::cout << CLIO::prettyPrint( "Harness spec contains no configs", CLIO::Control::Error ) << std::endl;
        return 1;
    }

    const std::string run_id = BenchmarkExport::makeRunId();
    std::cout << CLIO::prettyPrint( "Benchmark harness: " + std::to_string( configs.size() ) + " config(s), warmup=" +
                                    std::to_string( cfg.warmup ) + ", reps=" + std::to_string( cfg.reps ) +
                                    ", results -> " + out_dir, CLIO::Control::Info ) << std::endl;

    std::vector<ConfigResult> results;
    size_t index = 0;
    for ( const auto& toks : configs ) {
        std::cout << CLIO::prettyPrint( "[" + std::to_string( index + 1 ) + "/" + std::to_string( configs.size() ) + "] " + join( toks ), CLIO::Control::Secondary ) << std::endl;
        runOneConfig( toks, cfg, out_dir, index, run_id, work_path, results );
        // The config's SystemParameters is destroyed inside runOneConfig; the
        // FileHandler worker is joined by then, so the scratch dir can go.
        cleanupWorkDir( work_path );
        index++;
    }

    if ( results.empty() ) {
        std::cout << CLIO::prettyPrint( "No config completed — aborting report", CLIO::Control::Error ) << std::endl;
        return 1;
    }

    printTable( results );
    appendSummaryCsv( out_dir, run_id, results );
    writeReportFile( out_dir, run_id, cfg, results );
    std::cout << CLIO::prettyPrint( "Harness summary appended to " + out_dir + "benchmark_harness.csv", CLIO::Control::Info ) << std::endl;
    std::cout << CLIO::prettyPrint( "Harness report written to " + out_dir + "benchmark_harness_" + run_id + ".txt", CLIO::Control::Info ) << std::endl;
    return 0;
}

} // namespace PHOENIX::BenchHarness
