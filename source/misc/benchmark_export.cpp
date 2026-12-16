/**
 * @file benchmark_export.cpp
 * @brief Collects the timing and cost stores into the benchmark export files.
 */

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
#include "compute/device.hpp"
#include "system/system_parameters.hpp"
#include "misc/commandline_io.hpp"
#include "misc/timeit.hpp"
#include "misc/kernel_cost.hpp"

#ifndef PHOENIX_VERSION
    /**
     * @brief Build version string; defaults to "unknown" when not supplied by the build.
     */
    #define PHOENIX_VERSION "unknown"
#endif
#ifndef GIT_COMMIT
    /**
     * @brief Git commit hash of the build; defaults to "unknown" when not supplied by the build.
     */
    #define GIT_COMMIT "unknown"
#endif

namespace PHOENIX::BenchmarkExport {

namespace {

/**
 * @brief Converts a time point to broken-down UTC.
 * @param[in] t [std::time_t] Seconds since the epoch.
 * @return [std::tm] UTC calendar time.
 */
std::tm utcNow( std::time_t t ) {
    std::tm utc{};
#ifdef _WIN32
    gmtime_s( &utc, &t );
#else
    gmtime_r( &t, &utc );
#endif
    return utc;
}

/**
 * @brief ISO 8601 UTC timestamp of the current instant.
 * @return [std::string] Timestamp with second resolution, e.g. "2026-11-10T14:03:00Z".
 */
std::string iso8601Timestamp() {
    const std::time_t t = std::chrono::system_clock::to_time_t( std::chrono::system_clock::now() );
    const std::tm utc  = utcNow( t );
    char buf[32];
    std::strftime( buf, sizeof( buf ), "%Y-%m-%dT%H:%M:%SZ", &utc );
    return buf;
}

/**
 * @brief Kernel-name glob matching shared with the CLI keyword filters.
 */
using PHOENIX::CLIO::globMatch;

}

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
    m.precision        = DSL::precisionCeilingName( system.precision );
    m.iterator         = system.iterator;
    m.timestamp        = iso8601Timestamp();
    m.phoenix_version  = PHOENIX_VERSION;
    m.N_c              = (int)system.p.N_c;
    m.N_r              = (int)system.p.N_r;
    m.preparation_s    = TimeIt::preparationSeconds();
    m.peak_is_override = system.benchmark.peak_gbs > 0.0;

    const double wall = TimeIt::wallElapsed() > 0.0 ? TimeIt::wallElapsed() : TimeIt::totalRuntime();
    const double steady_iters = double( system.iteration ) - double( TimeIt::wallStartIter() );
    if ( wall > 0.0 && steady_iters > 0.0 )
        m.measured_it_s = steady_iters / wall;

    const int device = Compute::Device::selected( system.backend, system.cuda_device );
    const auto dev   = Compute::Device::info( system.backend, device );
    m.gpu_name = dev.name.empty() ? "Unknown device" : dev.name;
    return m;
}

std::vector<KernelStats> aggregateKernels( const AggregateOptions& opts ) {
    const auto all = TimeIt::snapshot();

    std::vector<KernelStats> stats;
    for ( const auto& [key, vec] : all ) {
        if ( vec.empty() ) continue;
        if ( key == "Main-Loop" ) continue;
        if ( !opts.filter.empty() && !globMatch( opts.filter, key ) ) continue;

        const int n_total = (int)vec.size();
        const int start = std::min( opts.warmup, std::max( 0, n_total - 1 ) );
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

    const auto costs = KernelCostStore::snapshot();
    for ( KernelStats& k : stats ) {
        const auto it = costs.find( k.name );
        if ( it == costs.end() ) continue;
        k.read_bytes = it->second.read_bytes;
        k.write_bytes = it->second.write_bytes;
        k.loads = it->second.loads;
        k.stores = it->second.stores;
        k.fp_ops = it->second.fp_ops;
        k.elements = it->second.elements;
        k.launches_per_step = it->second.launches_per_step;
    }
    return stats;
}

Roofline computeRoofline( const std::vector<KernelStats>& stats, double measured_it_s ) {
    Roofline r;
    r.peak_gbs = KernelCostStore::peakBandwidthGBs();
    if ( stats.empty() ) return r;

    for ( const auto& k : stats ) {
        if ( k.launches_per_step == 0 ) continue;
        r.bytes_per_step += std::uint64_t( k.bytes() ) * k.launches_per_step;
        r.step_us += k.mean_us;
    }

    r.measured_it_s = measured_it_s;
    if ( r.measured_it_s <= 0.0 && r.step_us > 0.0 ) r.measured_it_s = 1.0e6 / r.step_us;

    if ( r.peak_gbs > 0.0 && r.bytes_per_step > 0 )
        r.theoretical_it_s = r.peak_gbs * 1.0e9 / double( r.bytes_per_step );
    if ( r.theoretical_it_s > 0.0 ) r.efficiency = r.measured_it_s / r.theoretical_it_s;
    return r;
}

bool exportToJson( const std::string& path, const Metadata& meta, const std::vector<KernelStats>& kernels ) {
    nlohmann::json doc;

    doc["metadata"]["git_commit"]      = meta.git_commit;
    doc["metadata"]["precision"]       = meta.precision;
    doc["metadata"]["grid"]["N"]       = { meta.N_c, meta.N_r };
    doc["metadata"]["iterator"]        = meta.iterator;
    doc["metadata"]["gpu_name"]        = meta.gpu_name;
    doc["metadata"]["timestamp"]       = meta.timestamp;
    doc["metadata"]["phoenix_version"] = meta.phoenix_version;
    doc["metadata"]["measured_it_s"]   = meta.measured_it_s;
    doc["metadata"]["preparation_s"]   = meta.preparation_s;

    doc["kernels"] = nlohmann::json::array();
    for ( const auto& k : kernels ) {
        doc["kernels"].push_back( {
            { "name",     k.name },
            { "calls",    k.calls },
            { "mean_us",  k.mean_us },
            { "median_us", k.median_us },
            { "min_us",   k.min_us },
            { "max_us",   k.max_us },
            { "total_us", k.total_us },
            { "cost", {
                { "read_bytes",   k.read_bytes },
                { "write_bytes",  k.write_bytes },
                { "achieved_gbs", k.achievedGBs() },
                { "ops_per_byte", k.intensity() },
                { "loads",        k.loads },
                { "stores",       k.stores },
                { "fp_ops",       k.fp_ops }
            } }
        } );
    }

    double per_step = 0.0;
    for ( const auto& k : kernels ) per_step += k.mean_us;
    doc["totals"]["total_kernel_time_per_step_us"] = per_step;
    doc["totals"]["total_wall_time_s"]             = TimeIt::wallElapsed() > 0.0 ? TimeIt::wallElapsed() : TimeIt::totalRuntime();
    doc["totals"]["preparation_s"]                 = TimeIt::preparationSeconds();

    const Roofline rl = computeRoofline( kernels, meta.measured_it_s );
    doc["totals"]["roofline"] = {
        { "measured_peak_gbs",  rl.peak_gbs },
        { "bandwidth_basis",    meta.peak_is_override ? "datasheet_override" : "measured_copy" },
        { "bytes_per_step",     rl.bytes_per_step },
        { "theoretical_it_s",   rl.theoretical_it_s },
        { "measured_it_s",      rl.measured_it_s },
        { "efficiency",         rl.efficiency },
        { "note", "theoretical_it_s assumes compulsory traffic at measured_peak_gbs; it is an upper bound" }
    };

    std::ofstream f( path );
    if ( !f.is_open() ) return false;
    f << doc.dump( 2 );
    return f.good();
}

bool exportToCsv( const std::string& path, const std::vector<KernelStats>& kernels ) {
    std::ofstream f( path );
    if ( !f.is_open() ) return false;

    f << "kernel,calls,mean_us,median_us,min_us,max_us,total_us,"
         "read_bytes,write_bytes,achieved_gbs,pct_of_measured_peak,loads,stores,fp_ops\n";
    f << std::fixed << std::setprecision( 3 );
    const double peak = KernelCostStore::peakBandwidthGBs();
    for ( const auto& k : kernels ) {
        const double achieved = k.achievedGBs();
        f << csvEscape( k.name ) << "," << k.calls << "," << k.mean_us << "," << k.median_us << "," << k.min_us << ","
          << k.max_us << "," << k.total_us << "," << k.read_bytes << "," << k.write_bytes << "," << achieved << ",";
        if ( peak > 0.0 ) f << ( achieved / peak * 100.0 );
        f << "," << k.loads << "," << k.stores << "," << k.fp_ops << "\n";
    }
    return f.good();
}

bool exportSeriesCsv( const std::string& path, const std::string& filter ) {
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
       << std::setw( 14 ) << "total_us"
       << std::setw( 12 ) << "MB/call"
       << std::setw( 10 ) << "GB/s"
       << std::setw( 15 ) << "%measured_peak" << "\n";
    ss << std::string( 115, '-' ) << "\n";
    const double peak = KernelCostStore::peakBandwidthGBs();
    for ( const auto& k : kernels ) {
        ss << std::left << std::setw( 20 ) << k.name
           << std::setw( 8 ) << k.calls
           << std::setw( 12 ) << std::fixed << std::setprecision( 3 ) << k.mean_us
           << std::setw( 12 ) << k.median_us
           << std::setw( 12 ) << k.min_us
           << std::setw( 12 ) << k.max_us
           << std::setw( 14 ) << k.total_us
           << std::setw( 12 ) << std::setprecision( 2 ) << ( double( k.bytes() ) / ( 1024.0 * 1024.0 ) )
           << std::setw( 10 ) << std::setprecision( 1 ) << k.achievedGBs();
        if ( peak > 0.0 ) ss << std::setw( 14 ) << std::setprecision( 0 ) << ( k.achievedGBs() / peak * 100.0 );
        else ss << std::setw( 15 ) << "-";
        ss << "\n";
    }
    double per_step = 0.0;
    for ( const auto& k : kernels ) per_step += k.mean_us;
    ss << std::string( 108, '-' ) << "\n";
    ss << "  total kernel time per step: " << std::fixed << std::setprecision( 3 ) << per_step << " us\n";
    ss << "  total wall time           : " << ( TimeIt::wallElapsed() > 0.0 ? TimeIt::wallElapsed() : TimeIt::totalRuntime() ) << " s\n";
    if ( TimeIt::preparationSeconds() > 0.0 )
        ss << "  preparation (first step)  : " << TimeIt::preparationSeconds() << " s\n";

    const Roofline rl = computeRoofline( kernels, meta.measured_it_s );
    if ( rl.bytes_per_step > 0 ) {
        ss << "  traffic per step          : " << std::setprecision( 2 )
           << ( double( rl.bytes_per_step ) / ( 1024.0 * 1024.0 ) ) << " MB\n";
        if ( rl.peak_gbs > 0.0 ) {
            ss << "  device bandwidth ("
               << ( meta.peak_is_override ? "datasheet/override" : "measured copy" ) << "): "
               << std::setprecision( 1 ) << rl.peak_gbs
               << " GB/s  (basis for %measured_peak)\n";
            ss << "  iterations/s  ideal/actual: " << std::setprecision( 0 ) << rl.theoretical_it_s
               << " / " << rl.measured_it_s << "   (" << std::setprecision( 1 )
               << ( rl.efficiency * 100.0 ) << "% of ideal)\n";
            ss << "  (ideal assumes one pass over each buffer at the measured bandwidth; it is an upper bound)\n";
        }

        if ( rl.peak_gbs > 0.0 ) {
            std::vector<const KernelStats*> worst;
            for ( const auto& k : kernels )
                if ( k.bytes() > 0 && k.mean_us > 0.0 ) worst.push_back( &k );
            std::sort( worst.begin(), worst.end(), []( const KernelStats* a, const KernelStats* b ) {
                return a->achievedGBs() < b->achievedGBs();
            } );
            if ( !worst.empty() ) {
                ss << "  furthest from measured peak:";
                for ( std::size_t i = 0; i < worst.size() && i < 3; ++i )
                    ss << " " << worst[i]->name << " (" << std::setprecision( 0 )
                       << ( worst[i]->achievedGBs() / rl.peak_gbs * 100.0 ) << "%)";
                ss << "\n";
            }
        }
    }
    return ss.str();
}

}
