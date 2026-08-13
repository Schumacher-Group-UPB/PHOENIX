#include "misc/benchmark_export.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <nlohmann/json.hpp>
#include "system/system_parameters.hpp"
#include "misc/timeit.hpp"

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

// CSV fields containing separators/quotes/newlines are double-quoted.
std::string csvEscape( const std::string& s ) {
    if ( s.find( ',' ) == std::string::npos && s.find( '"' ) == std::string::npos &&
         s.find( '\n' ) == std::string::npos )
        return s;
    std::string out = "\"";
    for ( char c : s ) {
        if ( c == '"' ) out += '"';
        out += c;
    }
    out += '"';
    return out;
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

#ifdef USE_CPU
    m.gpu_name = "CPU";
#else
    int device = system.cuda_device;
    cudaGetDevice( &device );
    cudaDeviceProp prop;
    if ( cudaGetDeviceProperties( &prop, device ) == cudaSuccess )
        m.gpu_name = prop.name;
    else
        m.gpu_name = "Unknown CUDA device";
#endif
    return m;
}

std::vector<KernelStats> aggregateKernels() {
    const auto& all   = TimeIt::getTimes();
    const auto& total = TimeIt::getTimesTotal();

    std::vector<KernelStats> stats;
    for ( const auto& [key, vec] : all ) {
        if ( vec.empty() ) continue;
        if ( key == "Main-Loop" ) continue; // GUI/outer-loop timer, not a kernel

        KernelStats k;
        k.name  = key;
        k.calls = (long long)vec.size();

        double sum = 0.0, mn = vec.front(), mx = vec.front();
        for ( double v : vec ) {
            sum += v;
            mn = std::min( mn, v );
            mx = std::max( mx, v );
        }
        k.total_us = sum * 1e6;
        k.mean_us  = k.calls ? ( sum / k.calls ) * 1e6 : 0.0;
        k.min_us   = mn * 1e6;
        k.max_us   = mx * 1e6;

        // Prefer the accumulated total for consistency with the window's
        // "Cumulative kernel wall time" readout.
        auto it = total.find( key );
        if ( it != total.end() ) k.total_us = it->second * 1e6;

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

    f << "kernel,calls,mean_us,min_us,max_us,total_us\n";
    f << std::fixed << std::setprecision( 3 );
    for ( const auto& k : kernels )
        f << csvEscape( k.name ) << "," << k.calls << "," << k.mean_us << "," << k.min_us << ","
          << k.max_us << "," << k.total_us << "\n";
    return f.good();
}

std::string exportRun( const SystemParameters& system, const std::string& dir ) {
    std::error_code ec;
    std::filesystem::create_directories( dir, ec );
    if ( ec ) return {};

    const auto run_id  = makeRunId();
    const auto meta    = collectMetadata( system );
    const auto kernels = aggregateKernels();

    const std::string json_path = ( std::filesystem::path( dir ) / ( "benchmark_" + run_id + ".json" ) ).string();
    const std::string csv_path  = ( std::filesystem::path( dir ) / ( "benchmark_" + run_id + ".csv" ) ).string();

    if ( !exportToJson( json_path, meta, kernels ) ) return {};
    if ( !exportToCsv( csv_path, kernels ) ) return {};

    return run_id;
}

} // namespace PHOENIX::BenchmarkExport
