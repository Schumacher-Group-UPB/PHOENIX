#include "misc/benchmark_export.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <nlohmann/json.hpp>
#include "system/system_parameters.hpp"
#include "misc/timeit.hpp"
#include <cuda_runtime.h>

#ifndef PHOENIX_VERSION
    #define PHOENIX_VERSION "unknown"
#endif
#ifndef GIT_COMMIT
    #define GIT_COMMIT "unknown"
#endif

namespace PHOENIX::BenchmarkExport {

namespace {

std::tm utcNow( std::time_t t ) {
    std::tm utc{};
#ifdef _WIN32
    gmtime_s( &utc, &t );
#else
    gmtime_r( &t, &utc );
#endif
    return utc;
}

std::string iso8601Timestamp() {
    const std::time_t t = std::chrono::system_clock::to_time_t( std::chrono::system_clock::now() );
    const std::tm utc  = utcNow( t );
    char buf[32];
    std::strftime( buf, sizeof( buf ), "%Y-%m-%dT%H:%M:%SZ", &utc );
    return buf;
}


char toLower( char c ) {
    return ( c >= 'A' && c <= 'Z' ) ? char( c - 'A' + 'a' ) : c;
}

// Case-insensitive glob matching supporting '*' and '?'. Iterative backtracking
// matcher (no recursion), used for the --benchmark filter keyword.
bool globMatch( const std::string& pat, const std::string& text ) {
    size_t p = 0, t = 0, star = std::string::npos, mark = 0;
    while ( t < text.size() ) {
        if ( p < pat.size() && ( pat[p] == '?' || toLower( pat[p] ) == toLower( text[t] ) ) ) {
            p++;
            t++;
        } else if ( p < pat.size() && pat[p] == '*' ) {
            star = p++;
            mark = t;
        } else if ( star != std::string::npos ) {
            p = star + 1;
            t = ++mark;
        } else {
            return false;
        }
    }
    while ( p < pat.size() && pat[p] == '*' ) p++;
    return p == pat.size();
}

} // namespace

std::string makeRunId() {
    const std::time_t t = std::chrono::system_clock::to_time_t( std::chrono::system_clock::now() );
    const std::tm utc  = utcNow( t );
    char buf[24];
    std::strftime( buf, sizeof( buf ), "%Y%m%d_%H%M%S", &utc );
    return buf;
}

Metadata collectMetadata( const SystemParameters& system ) {
    Metadata m;
    m.git_commit       = GIT_COMMIT;
    m.precision        =
#ifdef USE_32_BIT_PRECISION
        "fp32";
#else
        "fp64";
#endif
    m.iterator         = system.iterator;
    m.timestamp        = iso8601Timestamp();
    m.phoenix_version  = PHOENIX_VERSION;
    m.N_c              = (int)system.p.N_c;
    m.N_r              = (int)system.p.N_r;

    int device = system.cuda_device;
    cudaGetDevice( &device );
    cudaDeviceProp prop;
    if ( cudaGetDeviceProperties( &prop, device ) == cudaSuccess )
        m.gpu_name = prop.name;
    else
        m.gpu_name = "Unknown CUDA device";
    return m;
}

std::vector<KernelStats> aggregateKernels( const AggregateOptions& opts ) {
    // Thread-safe copy: the solver thread appends to the TimeIt store while the
    // GUI/export code aggregates — never iterate the live store directly.
    const auto all = TimeIt::snapshot();

    std::vector<KernelStats> stats;
    for ( const auto& [key, vec] : all ) {
        if ( vec.empty() ) continue;
        if ( key == "Main-Loop" ) continue; // GUI/outer-loop timer, not a kernel
        if ( !opts.filter.empty() && !globMatch( opts.filter, key ) ) continue;

        // Slice the samples: skip warmup, then keep the last max_samples.
        const int n_total = (int)vec.size();
        int start = std::min( opts.warmup, n_total );
        int n = n_total - start;
        if ( opts.max_samples > 0 ) n = std::min( n, opts.max_samples );
        int off = n_total - n;
        if ( n <= 0 ) continue;

        KernelStats k;
        k.name  = key;
        k.calls = n;

        double sum = 0.0, mn = vec[off], mx = vec[off];
        for ( int i = off; i < off + n; ++i ) {
            sum += vec[i];
            mn = std::min( mn, vec[i] );
            mx = std::max( mx, vec[i] );
        }
        k.total_us = sum * 1e6;
        k.mean_us  = ( sum / n ) * 1e6;
        k.min_us   = mn * 1e6;
        k.max_us   = mx * 1e6;
        double var = 0.0;
        for ( int i = off; i < off + n; ++i ) {
            double d = vec[i] * 1e6 - k.mean_us;
            var += d * d;
        }
        k.std_us = n > 1 ? std::sqrt( var / ( n - 1 ) ) : 0.0;

        // Median over the same warmup-sliced window (nth_element, O(n)).
        std::vector<double> med( vec.begin() + off, vec.begin() + off + n );
        const auto mid = med.begin() + n / 2;
        std::nth_element( med.begin(), mid, med.end() );
        k.median_us = *mid * 1e6;
        if ( n % 2 == 0 ) {
            const auto prev = std::max_element( med.begin(), mid );
            k.median_us = ( *prev + *mid ) / 2.0 * 1e6;
        }

        stats.push_back( k );
    }
    return stats;
}

bool exportToJson( const std::string& path, const Metadata& meta, const std::vector<KernelStats>& kernels ) {
    nlohmann::json doc;

    // Fixed insertion order => stable key order for B2 diffing.
    doc["metadata"]["git_commit"]      = meta.git_commit;
    doc["metadata"]["precision"]       = meta.precision;
    doc["metadata"]["grid"]["N"]       = { meta.N_c, meta.N_r };
    doc["metadata"]["iterator"]        = meta.iterator;
    doc["metadata"]["gpu_name"]        = meta.gpu_name;
    doc["metadata"]["timestamp"]       = meta.timestamp;
    doc["metadata"]["phoenix_version"] = meta.phoenix_version;

    doc["kernels"] = nlohmann::json::array();
    for ( const auto& k : kernels ) {
        doc["kernels"].push_back( {
            { "name",     k.name },
            { "calls",    k.calls },
            { "mean_us",  k.mean_us },
            { "median_us", k.median_us },
            { "min_us",   k.min_us },
            { "max_us",   k.max_us },
            { "total_us", k.total_us }
        } );
    }

    double per_step = 0.0;
    for ( const auto& k : kernels ) per_step += k.mean_us;
    doc["totals"]["total_kernel_time_per_step_us"] = per_step;
    doc["totals"]["total_wall_time_s"]             = TimeIt::totalRuntime();

    std::ofstream f( path );
    if ( !f.is_open() ) return false;
    f << doc.dump( 2 );
    return f.good();
}

bool exportToCsv( const std::string& path, const std::vector<KernelStats>& kernels ) {
    std::ofstream f( path );
    if ( !f.is_open() ) return false;

    f << "kernel,calls,mean_us,median_us,min_us,max_us,total_us\n";
    f << std::fixed << std::setprecision( 3 );
    for ( const auto& k : kernels )
        f << csvEscape( k.name ) << "," << k.calls << "," << k.mean_us << "," << k.median_us << "," << k.min_us << ","
          << k.max_us << "," << k.total_us << "\n";
    return f.good();
}

bool exportSeriesCsv( const std::string& path, const std::string& filter ) {
    // Thread-safe copy (see aggregateKernels).
    const auto all = TimeIt::snapshot();
    std::ofstream f( path );
    if ( !f.is_open() ) return false;

    f << "kernel,sample,time_us\n";
    f << std::fixed << std::setprecision( 3 );
    for ( const auto& [key, vec] : all ) {
        if ( vec.empty() || key == "Main-Loop" ) continue;
        if ( !filter.empty() && !globMatch( filter, key ) ) continue;
        for ( size_t i = 0; i < vec.size(); ++i )
            f << csvEscape( key ) << "," << i << "," << vec[i] * 1e6 << "\n";
    }
    return f.good();
}

std::string exportRun( const SystemParameters& system, const std::string& dir ) {
    std::error_code ec;
    std::filesystem::create_directories( dir, ec );
    if ( ec ) return {};

    const auto run_id  = makeRunId();
    const auto meta    = collectMetadata( system );

    // Honor the benchmark config's export filter + warmup.
    AggregateOptions opts;
    opts.filter = system.benchmark.filter;
    opts.warmup = system.benchmark.warmup;
    const auto kernels = aggregateKernels( opts );

    const std::string json_path    = ( std::filesystem::path( dir ) / ( "benchmark_" + run_id + ".json" ) ).string();
    const std::string csv_path     = ( std::filesystem::path( dir ) / ( "benchmark_" + run_id + ".csv" ) ).string();
    const std::string series_path  = ( std::filesystem::path( dir ) / ( "benchmark_" + run_id + "_series.csv" ) ).string();

    if ( !exportToJson( json_path, meta, kernels ) ) return {};
    if ( !exportToCsv( csv_path, kernels ) ) return {};
    if ( !exportSeriesCsv( series_path, system.benchmark.filter ) ) return {};

    return run_id;
}

std::string textSummary( const Metadata& meta, const std::vector<KernelStats>& kernels ) {
    std::ostringstream ss;
    ss << "========== Benchmark Summary ==========\n";
    ss << "  device   : " << meta.gpu_name << "\n";
    ss << "  grid     : " << meta.N_c << " x " << meta.N_r << "\n";
    ss << "  iterator : " << meta.iterator << "\n";
    ss << "  precision: " << meta.precision << "\n";
    ss << "  commit   : " << meta.git_commit << "\n";
    ss << "  time     : " << meta.timestamp << "\n";
    ss << std::left << std::setw( 20 ) << "kernel"
       << std::setw( 8 ) << "calls"
       << std::setw( 12 ) << "mean_us"
       << std::setw( 12 ) << "median_us"
       << std::setw( 12 ) << "min_us"
       << std::setw( 12 ) << "max_us"
       << std::setw( 14 ) << "total_us" << "\n";
    ss << std::string( 78, '-' ) << "\n";
    for ( const auto& k : kernels ) {
        ss << std::left << std::setw( 20 ) << k.name
           << std::setw( 8 ) << k.calls
           << std::setw( 12 ) << std::fixed << std::setprecision( 3 ) << k.mean_us
           << std::setw( 12 ) << k.median_us
           << std::setw( 12 ) << k.min_us
           << std::setw( 12 ) << k.max_us
           << std::setw( 14 ) << k.total_us << "\n";
    }
    double per_step = 0.0;
    for ( const auto& k : kernels ) per_step += k.mean_us;
    ss << std::string( 78, '-' ) << "\n";
    ss << "  total kernel time per step: " << std::fixed << std::setprecision( 3 ) << per_step << " us\n";
    ss << "  total wall time           : " << TimeIt::totalRuntime() << " s\n";
    return ss.str();
}

} // namespace PHOENIX::BenchmarkExport
