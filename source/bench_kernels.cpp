/**
 * @file bench_kernels.cpp
 * @brief Isolated kernel benchmark: batch timing of the launch list one step produces.
 */

#include "bench_kernels.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef PHOENIX_BACKEND_CUDA
    #include <cuda_runtime.h>
#endif

#include "backend/dispatcher.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/kernel_timing.hpp"
#include "backend/reduce_plan.hpp"
#include "misc/benchmark_export.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/kernel_cost.hpp"
#include "solver/solver.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX::BenchKernels {

namespace {

/**
 * @brief A recorded launch: kernel key, bindings, launch shape and the labels it was issued under.
 */
using Captured = KernelRuntime::CapturedLaunch;

/**
 * @brief The cache-eviction sweep used for the cold column.
 * A batch of one kernel runs cache-hot, which no real step does, so the cold column runs an
 * eviction sweep between launches and subtracts the sweep's own cost measured the same way. The
 * sweep reuses Family::BandwidthProbe, the existing STREAM-style copy, over a buffer larger than
 * L2, so no new kernel or DSL source is needed. The subtraction is a noise-limited approximation:
 * the pair can overlap at the tail, the sweep leaves its own lines resident rather than empty,
 * and the sweep costs more than most kernels here, so cold is a small difference between two
 * large numbers. That is why the baseline is re-measured per row instead of once.
 */
struct Evictor {
    bool ready = false; ///< True once the sweep buffers and kernel are set up.
    KernelRuntime::Key key; ///< Kernel runtime key of the bandwidth-probe sweep kernel.
    KernelRuntime::MatrixBindings bindings; ///< Buffer bindings (`in`, `out`) of the sweep kernel.
    LaunchShape shape; ///< Launch shape of the sweep kernel.
    std::unique_ptr<Buffer> in; ///< Device buffer the sweep reads.
    std::unique_ptr<Buffer> out; ///< Device buffer the sweep writes.
};

constexpr int kColdBatch = 8; ///< Batch size for the cold measurements. @note The sweep-alone and the combined-pair timings share it so the two subtract like for like; a different batch would amortise the per-replay submit cost differently and leak that difference into the result.

/**
 * @brief Bytes the eviction sweep must touch to displace L2.
 * The capacity query is CUDA's. A Vulkan run has no standard equivalent, so it takes the 64 MB
 * fallback, which is larger than any consumer L2.
 * @param[in] system [const SystemParameters&] Run configuration, supplying the `flushmb` override.
 * @return [std::size_t] The `flushmb` override, twice the device's reported L2, or 64 MB.
 */
std::size_t evictionBytes( const SystemParameters& system ) {
    if ( system.benchmark.kernels.flushmb > 0 )
        return std::size_t( system.benchmark.kernels.flushmb ) * 1024 * 1024;

    int l2_bytes = 0;
#ifdef PHOENIX_BACKEND_CUDA
    if ( cudaDeviceGetAttribute( &l2_bytes, cudaDevAttrL2CacheSize, system.cuda_device ) == cudaSuccess && l2_bytes > 0 )
        return std::size_t( l2_bytes ) * 2;
#endif
    (void)l2_bytes;
    return 64ull * 1024 * 1024;
}

/**
 * @brief Builds the eviction sweep for the run's precision, or leaves it not-ready.
 * @param[in,out] solver [Solver&] Solver whose dispatcher allocates the sweep buffers and compiles the sweep kernel.
 * @param[in] system [const SystemParameters&] Run configuration, supplying precision and block size.
 * @return [Evictor] A not-ready evictor when any step throws; the cold column is then disabled with a
 * warning instead of failing the mode.
 */
Evictor makeEvictor( Solver& solver, const SystemParameters& system ) {
    Evictor ev;
    try {
        Dispatcher& disp = solver.dispatcher();
        KernelRuntime& jit = disp.jit();

        const DSL::VectorType elem = system.precision == DSL::PrecisionCeiling::FP64 ? DSL::VectorType::Complex64
                                                                                     : DSL::VectorType::Complex32;
        const std::size_t elem_bytes = DSL::vectorTypeSize( elem );
        const std::size_t count = evictionBytes( system ) / elem_bytes;

        ev.in = disp.getBuffer( count * elem_bytes, BufferPersistence::PersistentDevice, "kernbench_evict_in" );
        ev.out = disp.getBuffer( count * elem_bytes, BufferPersistence::PersistentDevice, "kernbench_evict_out" );
        void* in_addr = reinterpret_cast<void*>( ev.in->deviceAddress() );
        void* out_addr = reinterpret_cast<void*>( ev.out->deviceAddress() );
        if ( !in_addr || !out_addr ) return ev;
        ev.in->zeroDevice();

        ev.key.family = KernelRuntime::Family::BandwidthProbe;
        ev.key.elem = KernelRuntime::Elem::Complex;
        ev.key.n = int( count );
        jit.kernelSync( ev.key );

        ev.bindings.emplace( "in", DSL::SlangBuffer{ in_addr, count, elem_bytes } );
        ev.bindings.emplace( "out", DSL::SlangBuffer{ out_addr, count, elem_bytes } );
        ev.shape = defaultLaunchShape( system.block_size, std::uint32_t( count ) );
        ev.ready = true;
    } catch ( const std::exception& e ) {
        PHOENIX::print::warn( std::string( "Cold-cache measurement unavailable: " ) + e.what() );
        ev.ready = false;
    }
    return ev;
}

/**
 * @brief The `--benchmark kernels` warm-up, batch and rep counts.
 * @param[in] system [const SystemParameters&] Run configuration, supplying the benchmark warm-up, batch and rep counts.
 * @return [KernelTiming::Options] Timing options with warmup, batch and reps filled from the configuration.
 */
KernelTiming::Options timingOptions( const SystemParameters& system ) {
    KernelTiming::Options opts;
    opts.warmup = system.benchmark.kernels.warmup;
    opts.batch = system.benchmark.kernels.batch;
    opts.reps = system.benchmark.kernels.reps;
    return opts;
}

/**
 * @brief Measures one row hot and, when the evictor is ready, cold.
 * The sweep is re-measured immediately before each pair rather than reused from the evictor's
 * construction. Because cold is a small difference between two large numbers, a single
 * setup-time baseline let clock and thermal drift put ±100% scatter on kernels whose traffic is
 * identical; one extra measurement per row removes that term. A cold median below the sweep's
 * jitter is clamped to 0.01 us so the report never shows a negative time.
 * @param[in,out] disp [Dispatcher&] Dispatcher that times the batches.
 * @param[in] system [const SystemParameters&] Run configuration, supplying the timing options and the cold-measurement switch.
 * @param[in] ev [const Evictor&] Eviction sweep; cold timing is skipped when it is not ready.
 * @param[in] record [const std::function<void( StreamHandle )>&] The launch sequence to time; it is issued through the supplied stream handle.
 * @param[in,out] row [Row&] Row receiving the hot and cold samples.
 * @param[in,out] baseline_out [double*] Receives this row's eviction-sweep cost, whose spread across rows becomes
 * the cold column's noise floor.
 */
void measureOne( Dispatcher& disp, const SystemParameters& system, const Evictor& ev,
              const std::function<void( StreamHandle )>& record, Row& row, double* baseline_out = nullptr ) {
    const KernelTiming::Options opts = timingOptions( system );
    row.hot = disp.timeBatched( record, opts );

    if ( !system.benchmark.kernels.cold || !ev.ready ) return;

    KernelRuntime& jit = disp.jit();
    KernelTiming::Options cold_opts = opts;
    cold_opts.batch = kColdBatch;

    const KernelTiming::Sample alone = disp.timeBatched(
        [&]( StreamHandle s ) { jit.launch( ev.key, ev.bindings, 0, ev.shape, "kernbench_evict", 0, s ); }, cold_opts );
    if ( !alone.valid() ) return;
    if ( baseline_out ) *baseline_out = alone.median_us;

    const KernelTiming::Sample combined = disp.timeBatched(
        [&]( StreamHandle s ) {
            jit.launch( ev.key, ev.bindings, 0, ev.shape, "kernbench_evict", 0, s );
            record( s );
        },
        cold_opts );

    if ( !combined.valid() ) return;
    row.cold.launches = combined.launches;
    row.cold.median_us = std::max( 0.01, combined.median_us - alone.median_us );
    row.cold.min_us = std::max( 0.0, combined.min_us - alone.median_us );
    row.cold.max_us = std::max( 0.0, combined.max_us - alone.median_us );
}

/**
 * @brief Renders one report section.
 * @param[in] title [const std::string&] Section heading.
 * @param[in] rows [const std::vector<Row>&] Measured rows of the section.
 * @param[in] cold_on [bool] `true` to print the cold columns.
 * @param[in] peak_gbs [double] Measured peak bandwidth in GB/s; the percent-of-peak column is blank when it is not positive.
 * @return [std::string] The formatted section table.
 * @note A cold median at or below its hot one is flagged in the row rather than left for the
 * reader to interpret: eviction cannot make a kernel faster, so it means the subtraction was
 * swamped by the sweep's jitter.
 */
std::string sectionTable( const std::string& title, const std::vector<Row>& rows, bool cold_on, double peak_gbs ) {
    std::ostringstream ss;
    ss << "\n--- " << title << " ---\n";
    if ( rows.empty() ) {
        ss << "  (none for this configuration)\n";
        return ss.str();
    }
    ss << std::left << std::setw( 26 ) << "kernel" << std::right << std::setw( 7 ) << "n/step"
       << std::setw( 12 ) << "hot_us" << std::setw( 12 ) << "cold_us" << std::setw( 11 ) << "MB/call"
       << std::setw( 11 ) << "hot_GB/s" << std::setw( 12 ) << "cold_GB/s" << std::setw( 15 ) << "%measured_peak" << "\n";
    ss << std::string( 106, '-' ) << "\n";
    ss << std::fixed;
    for ( const auto& r : rows ) {
        ss << std::left << std::setw( 26 ) << r.name << std::right << std::setw( 7 ) << r.launches_per_step
           << std::setw( 12 ) << std::setprecision( 3 ) << r.hot.median_us;
        if ( cold_on && r.cold.valid() )
            ss << std::setw( 12 ) << std::setprecision( 3 ) << r.cold.median_us;
        else
            ss << std::setw( 12 ) << "-";
        ss << std::setw( 11 ) << std::setprecision( 2 ) << double( r.bytes_per_call ) / ( 1024.0 * 1024.0 )
           << std::setw( 11 ) << std::setprecision( 1 ) << r.gbs( r.hot.median_us );
        if ( cold_on && r.cold.valid() ) {
            const double cg = r.gbs( r.cold.median_us );
            ss << std::setw( 12 ) << std::setprecision( 1 ) << cg;
            if ( peak_gbs > 0.0 && cg > 0.0 )
                ss << std::setw( 14 ) << std::setprecision( 0 ) << ( cg / peak_gbs * 100.0 ) << "%";
            else
                ss << std::setw( 15 ) << "-";
        } else {
            ss << std::setw( 12 ) << "-" << std::setw( 15 ) << "-";
        }
        if ( !r.note.empty() ) ss << "  " << r.note;
        if ( cold_on && r.cold.valid() && r.cold.median_us <= r.hot.median_us )
            ss << "  [cold within noise]";
        ss << "\n";
    }
    return ss.str();
}

}

double Results::hotStepTotalUs() const {
    double t = 0.0;
    for ( const auto& r : step ) t += r.hotStepUs();
    return t;
}

double Results::coldStepTotalUs() const {
    double t = 0.0;
    for ( const auto& r : step ) t += r.coldStepUs();
    return t;
}

Results measure( Solver& solver_ref, SystemParameters& system ) {
    const auto& cfg = system.benchmark.kernels;
    Results out;

    Solver* solver = &solver_ref;
    try {
        Dispatcher& disp = solver->dispatcher();
        KernelRuntime& jit = disp.jit();

        disp.invalidate();

        std::vector<Captured> captured;
        jit.beginLaunchCapture( &captured );
        const Type::real saved_tmax = solver->system.t_max;
        if ( !( solver->system.p.t < saved_tmax ) )
            solver->system.t_max = solver->system.p.t + ( solver->system.p.dt > 0 ? solver->system.p.dt : 1.0 );
        solver->iterate();
        solver->system.t_max = saved_tmax;
        jit.endLaunchCapture();
        disp.synchronizeDevice();

        if ( captured.empty() ) {
            PHOENIX::print::error( "No kernel launches captured — nothing to benchmark." );
            return out;
        }

        std::vector<std::string> order;
        std::map<std::string, int> counts;
        std::map<std::string, const Captured*> representative;
        for ( const auto& c : captured ) {
            if ( !counts.count( c.label ) ) {
                order.push_back( c.label );
                representative[c.label] = &c;
            }
            counts[c.label]++;
        }

        out.captured_launches = int( captured.size() );
        out.distinct_kernels = int( order.size() );
        PHOENIX::print::info( "Captured " + std::to_string( captured.size() ) + " launches in one step (" +
                                        std::to_string( order.size() ) + " distinct kernels)" );

        const Evictor evictor = makeEvictor( *solver, system );
        if ( cfg.cold && !evictor.ready )
            PHOENIX::print::warn( "Cold column disabled (evictor unavailable)" );
        out.cold_available = cfg.cold && evictor.ready;

        std::vector<double> baselines;
        const auto noteBaseline = [&baselines]( double b ) {
            if ( b > 0.0 ) baselines.push_back( b );
        };

        std::vector<Row>& step_rows = out.step;
        for ( const auto& label : order ) {
            if ( !system.benchmark.filter.empty() && label.find( system.benchmark.filter ) == std::string::npos )
                continue;
            const Captured& c = *representative[label];
            Row row;
            row.section = "step";
            row.name = label;
            row.launches_per_step = counts[label];
            row.cost_keys = { label };
            double baseline = 0.0;
            measureOne( disp, system, evictor, [&]( StreamHandle s ) { jit.replayCaptured( c, s ); }, row, &baseline );
            noteBaseline( baseline );
            PHOENIX::print::info( "  " + label + ": " + CLIO::to_str( row.hot.median_us ) + " us", PHOENIX::print::Style::Secondary );
            step_rows.push_back( std::move( row ) );
        }

        std::vector<Row>& sweep_rows = out.sweep;
        const Captured* sum_template = nullptr;
        for ( const auto& c : captured )
            if ( c.key.family == KernelRuntime::Family::SumToInput ) { sum_template = &c; break; }

        if ( sum_template ) {
            const int used_order = int( sum_template->key.weights.size() );
            out.iterator_sum_order = used_order;
            const int max_order = cfg.maxorder > 0 ? cfg.maxorder : int( solver->maximum_k_used() );
            for ( int n = 1; n <= max_order; ++n ) {
                Captured c = *sum_template;
                c.key.weights.assign( size_t( n ), 1.0 );
                c.key.stage = n;
                const size_t stage_stride = size_t( system.p.subgrid_N2_with_halo );
                auto kbind = c.matrices.find( "k" );
                if ( kbind != c.matrices.end() ) kbind->second.count = size_t( n ) * stage_stride;
                c.prefix = "sum_order";
                c.label_index = Type::uint32( n );
                c.label = c.prefix + std::to_string( n );
                const std::string cost_key = c.label;

                Row row;
                row.section = "sum";
                row.name = "sum order " + std::to_string( n );
                row.launches_per_step = 1;
                if ( n == used_order ) row.note = "<- used by --solver " + system.iterator;
                try {
                    row.cost_keys = { cost_key };
                    double baseline = 0.0;
                    measureOne( disp, system, evictor, [&]( StreamHandle s ) { jit.replayCaptured( c, s ); }, row, &baseline );
                    noteBaseline( baseline );
                    sweep_rows.push_back( std::move( row ) );
                } catch ( const std::exception& e ) {
                    PHOENIX::print::warn( "  sum order " + std::to_string( n ) + " skipped: " + e.what() );
                    break;
                }
            }
        }

        std::vector<Row>& reduce_rows = out.reduce;
        try {
            if ( solver->matrix.components().empty() )
                throw std::runtime_error( "system declares no state component" );
            auto& wf = *solver->matrix.components().front().current;
            const Type::uint32 count = Type::uint32( system.p.subgrid_N2_with_halo );
            const DSL::VectorType elem = wf.deviceElemType();
            auto scratch = disp.getBuffer( Reduce::scratchBytes( count ), BufferPersistence::PersistentDevice, "kernbench_reduce" );
            void* partials = reinterpret_cast<void*>( scratch->deviceAddress() );
            void* data = wf.getDevicePtr();
            if ( !data ) throw std::runtime_error( "wavefunction has no device allocation" );

            const struct { const char* name; Reduce::Kind kind; } kinds[] = {
                { "reduce norm", Reduce::Kind::Norm },
                { "reduce sum", Reduce::Kind::Sum },
                { "reduce extrema", Reduce::Kind::Extrema },
                { "reduce stats", Reduce::Kind::Stats },
            };
            for ( const auto& k : kinds ) {
                const Reduce::Plan plan = Reduce::makePlan( elem, count, k.kind );
                KernelRuntime::MatrixBindings mb;
                mb.emplace( "data", DSL::SlangBuffer{ data, count } );
                mb.emplace( "partials", DSL::SlangBuffer{ partials, plan.partial_count } );
                KernelRuntime::MatrixBindings fm;
                fm.emplace( "partials", DSL::SlangBuffer{ partials, plan.partial_count } );
                fm.emplace( "out", DSL::SlangBuffer{ partials, plan.partial_count } );

                const std::string base = k.kind == Reduce::Kind::Extrema ? "extrema" : "reduce";
                const std::string p1 = base + "_p1_" + k.name;
                const std::string p2 = base + "_p2_" + k.name;

                Row row;
                row.section = "reduce";
                row.name = k.name;
                row.note = "both passes";
                row.cost_keys = { p1, p2 };
                double baseline = 0.0;
                measureOne( disp, system, evictor,
                         [&]( StreamHandle s ) {
                             jit.launch( plan.blocks, mb, 0, plan.pass1, p1.c_str(), 0, s );
                             jit.launch( plan.finish, fm, 0, plan.pass2, p2.c_str(), 0, s );
                         },
                         row, &baseline );
                noteBaseline( baseline );
                reduce_rows.push_back( std::move( row ) );
            }
        } catch ( const std::exception& e ) {
            PHOENIX::print::warn( std::string( "Reduction section skipped: " ) + e.what() );
        }

        {
            const auto costs = KernelCostStore::snapshot();
            const auto resolve = [&]( std::vector<Row>& rows ) {
                for ( auto& r : rows ) {
                    std::uint64_t total = 0;
                    for ( const auto& key : r.cost_keys ) {
                        auto it = costs.find( key );
                        if ( it != costs.end() ) total += it->second.bytes();
                    }
                    r.bytes_per_call = total;
                }
            };
            resolve( step_rows );
            resolve( sweep_rows );
            resolve( reduce_rows );
        }

        if ( baselines.size() > 1 ) {
            const auto mm = std::minmax_element( baselines.begin(), baselines.end() );
            out.cold_noise_floor_us = *mm.second - *mm.first;
        }

        out.peak_gbs = KernelCostStore::peakBandwidthGBs();
    } catch ( const std::exception& e ) {
        PHOENIX::print::error( std::string( "Kernel measurement failed: " ) + e.what() );
    }
    return out;
}

std::string formatReport( const Results& results, const SystemParameters& system, const std::string& run_id ) {
    const auto& cfg = system.benchmark.kernels;
    const std::vector<Row>& step_rows = results.step;
    const double peak_gbs = results.peak_gbs;
    const auto meta = BenchmarkExport::collectMetadata( system );

    std::ostringstream report;
    {
        report << "========== PHOENIX Isolated Kernel Benchmark ==========\n";
        report << "program version : " << meta.phoenix_version << "\n";
        report << "git commit      : " << meta.git_commit << "\n";
        report << "precision       : " << meta.precision << "\n";
        report << "device          : " << meta.gpu_name << "\n";
        report << "grid / iterator : " << meta.N_c << " x " << meta.N_r << "  " << meta.iterator << "\n";
        report << "run id          : " << run_id << "\n";
        report << "protocol        : " << cfg.warmup << " warm-up + " << cfg.reps
               << " timed replays of a batch of " << cfg.batch << " launches, median\n";
        report << "\n"
                  "  hot_us  = back-to-back launches, working set resident in L2 (best case).\n"
                  "  cold_us = L2 evicted between launches, the sweep's own cost subtracted.\n"
                  "            [cold within noise] = came out at or below hot, i.e. no\n"
                  "            measurable cache penalty rather than a speed-up.\n"
                  "  n/step  = launches per solver step (subgrids).\n"
                  "  %measured_peak = cold GB/s vs the bandwidth basis printed below: the\n"
                  "            MEASURED copy probe by default, or a --benchmark peak\n"
                  "            datasheet/override figure. Hot is omitted here: an\n"
                  "            L2-resident kernel legitimately exceeds DRAM bandwidth.\n";

        report << sectionTable( "Step kernels (as launched by this configuration)", step_rows, results.cold_available, peak_gbs );
        report << sectionTable( "Summation order sweep", results.sweep, results.cold_available, peak_gbs );
        report << sectionTable( "Reductions", results.reduce, results.cold_available, peak_gbs );

        const double hot_step = results.hotStepTotalUs();
        const double cold_step = results.coldStepTotalUs();
        report << "\n--- Per-step totals (step kernels only) ---\n";
        report << std::fixed << std::setprecision( 3 );
        report << "  sum of hot  x n/step : " << hot_step << " us\n";
        if ( results.cold_available ) {
            report << "  sum of cold x n/step : " << cold_step << " us\n";
            report << "  cold resolution      : +/- " << results.cold_noise_floor_us
                   << " us (drift of the eviction baseline across kernels)\n";
        }
        report << "\n  Hot excludes host work, parameter uploads and submission, so it must come\n"
                  "  in below a real per-step wall time. Cold is an upper bound.\n";

        if ( peak_gbs > 0.0 ) {
            const bool overridden = system.benchmark.peak_gbs > 0.0;
            report << "\n  device bandwidth (" << ( overridden ? "datasheet/override" : "measured copy" )
                   << ", basis for %measured_peak): "
                   << std::setprecision( 1 ) << peak_gbs << " GB/s\n";
        }
        report << "  FFT not measured: its interface takes no stream, so it cannot be batched.\n";

    }
    return report.str();
}

namespace {

/**
 * @brief Appends every row to the cross-commit tracking CSV.
 * @param[in] out_dir [const std::string&] Output directory, ending in a path separator.
 * @param[in] run_id [const std::string&] Run identifier written to the first column.
 * @param[in] results [const Results&] Measured rows to append.
 * @param[in] meta [const BenchmarkExport::Metadata&] Run metadata supplying timestamp, commit, precision, GPU, grid size and iterator.
 * @note Best-effort by design: losing the CSV must not lose the run.
 */
void appendCsv( const std::string& out_dir, const std::string& run_id, const Results& results,
                const BenchmarkExport::Metadata& meta ) {
    const std::string csv_path = out_dir + "kernel_bench.csv";
    const bool new_file = !std::filesystem::exists( csv_path );
    std::ofstream c( csv_path, std::ios::app );
    if ( !c.is_open() ) return;
    if ( new_file )
        c << "run_id,timestamp,git_commit,precision,gpu,grid,iterator,section,kernel,launches_per_step,hot_us,cold_us,bytes_per_call\n";
    c << std::fixed << std::setprecision( 3 );
    const auto emit = [&]( const std::vector<Row>& rows ) {
        for ( const auto& r : rows )
            c << run_id << "," << BenchmarkExport::csvEscape( meta.timestamp ) << ","
              << BenchmarkExport::csvEscape( meta.git_commit ) << "," << BenchmarkExport::csvEscape( meta.precision ) << ","
              << BenchmarkExport::csvEscape( meta.gpu_name ) << "," << meta.N_c << "x" << meta.N_r << ","
              << BenchmarkExport::csvEscape( meta.iterator ) << "," << r.section << ","
              << BenchmarkExport::csvEscape( r.name ) << "," << r.launches_per_step << ","
              << r.hot.median_us << "," << ( r.cold.valid() ? r.cold.median_us : 0.0 ) << ","
              << r.bytes_per_call << "\n";
    };
    emit( results.step );
    emit( results.sweep );
    emit( results.reduce );
}

}

int run( SystemParameters& system ) {
    PHOENIX::print::warn( "Isolated kernel benchmark — does not simulate; results are discarded." );

    if ( system.batch_mode != BatchMode::Off ) {
        PHOENIX::print::info( "Kernel benchmark: plan batching disabled for the measurement (one plan = one step)." );
        system.batch_mode = BatchMode::Off;
        system.batch_steps = 1;
    }

    std::string out_dir = system.benchmark.path.empty() ? system.filehandler.outputPath + "benchmarks/" : system.benchmark.path;
    if ( !out_dir.empty() && out_dir.back() != '/' && out_dir.back() != '\\' ) out_dir += '/';
    std::error_code ec;
    std::filesystem::create_directories( out_dir, ec );

    try {
        auto solver = SolverFactory::create( system );
        solver->initialize();

        const Results results = measure( *solver, system );
        if ( results.step.empty() ) return 1;

        const std::string run_id = BenchmarkExport::makeRunId();
        const std::string text = formatReport( results, system, run_id );
        PHOENIX::print::raw( text + "\n" );

        const std::string path = out_dir + "kernel_bench_" + run_id + ".txt";
        std::ofstream f( path );
        if ( f.is_open() ) {
            f << text;
            PHOENIX::print::info( "Kernel benchmark report written to " + path );
        } else {
            PHOENIX::print::error( "Cannot write kernel benchmark report " + path );
        }

        appendCsv( out_dir, run_id, results, BenchmarkExport::collectMetadata( system ) );

        solver->finalize();
        return 0;
    } catch ( const std::exception& e ) {
        PHOENIX::print::error( std::string( "Isolated kernel benchmark failed: " ) + e.what() );
        return 1;
    }
}

}
