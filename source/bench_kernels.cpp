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
    #include <cuda_runtime.h> // the L2-capacity query in evictionBytes()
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

using Captured = KernelRuntime::CapturedLaunch;

// A batch of the same kernel runs cache-HOT: every launch after the first finds
// its working set in L2. A real step does not look like that — the kernels around
// this one evict it. So the cold column runs an eviction sweep between launches
// and subtracts the sweep's own cost, measured the same way.
//
// The sweep reuses Family::BandwidthProbe (the existing STREAM-style copy) over a
// buffer larger than L2, so there is no new kernel and no new DSL source.
//
// SUBTRACTION IS AN APPROXIMATION, and a noise-limited one. The pair
// (evict, kernel) is not exactly (evict) + (kernel) run separately: the two can
// overlap at the tail, and the eviction leaves the cache holding ITS lines rather
// than merely empty. The sweep also costs more than most of these kernels, so
// cold is a small difference between two larger numbers. The baseline is therefore
// re-measured per kernel (see measureOne) and the spread of those baselines is
// reported as the column's noise floor.
struct Evictor {
    bool ready = false;
    KernelRuntime::Key key;
    KernelRuntime::MatrixBindings bindings;
    LaunchShape shape;
    std::unique_ptr<Buffer> in;
    std::unique_ptr<Buffer> out;
};

// Batch size for the cold measurements. Shared by the sweep-alone and the
// combined-pair timings so the two subtract like for like: a different batch
// would amortise the per-replay submit cost differently between them and put
// that difference straight into the result. Larger than the sweep's natural
// batch because averaging more pairs per replay is the only lever available
// against the subtraction's noise.
constexpr int kColdBatch = 8;

// Bytes to sweep: enough that the sweep itself cannot sit in L2.
std::size_t evictionBytes( const SystemParameters& system ) {
    if ( system.benchmark.kernels.flushmb > 0 )
        return std::size_t( system.benchmark.kernels.flushmb ) * 1024 * 1024;

    // 2x the device's L2 so a full sweep certainly displaces it. The query is
    // CUDA's; a Vulkan run has no standard equivalent, and on the machines this
    // targets it names the same physical device anyway. When it fails or the
    // backend is not CUDA, 64 MB is larger than any consumer L2 by a wide margin.
    int l2_bytes = 0;
#ifdef PHOENIX_BACKEND_CUDA
    if ( cudaDeviceGetAttribute( &l2_bytes, cudaDevAttrL2CacheSize, system.cuda_device ) == cudaSuccess && l2_bytes > 0 )
        return std::size_t( l2_bytes ) * 2;
#endif
    (void)l2_bytes;
    return 64ull * 1024 * 1024;
}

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

KernelTiming::Options timingOptions( const SystemParameters& system ) {
    KernelTiming::Options opts;
    opts.warmup = system.benchmark.kernels.warmup;
    opts.batch = system.benchmark.kernels.batch;
    opts.reps = system.benchmark.kernels.reps;
    return opts;
}

// Measures `record` hot, and (when the evictor is ready) cold.
//
// `baseline_out` receives the eviction sweep's cost as measured FOR THIS ROW.
// The caller uses the spread of those across rows as the cold column's noise
// floor, which is the only honest way to report how much of the column is real.
void measureOne( Dispatcher& disp, const SystemParameters& system, const Evictor& ev,
              const std::function<void( StreamHandle )>& record, Row& row, double* baseline_out = nullptr ) {
    const KernelTiming::Options opts = timingOptions( system );
    row.hot = disp.timeBatched( record, opts );

    if ( !system.benchmark.kernels.cold || !ev.ready ) return;

    KernelRuntime& jit = disp.jit();
    // Same batch as the sweep-alone measurement — see kColdBatch.
    KernelTiming::Options cold_opts = opts;
    cold_opts.batch = kColdBatch;

    // Re-measure the sweep IMMEDIATELY before the pair, rather than reusing the
    // one taken when the evictor was built.
    //
    // The sweep costs more than most of these kernels, so cold is a small
    // difference between two larger numbers and any drift between the two goes
    // straight into the answer. With a single setup-time baseline, clock and
    // thermal drift over the course of a run produced ±100% scatter across
    // kernels that are byte-for-byte identical in traffic. A contemporaneous
    // baseline costs one extra measurement per kernel and removes that term.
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
    // Clamp at a small positive value: a kernel far cheaper than the sweep's own
    // run-to-run jitter can land below it, and a negative "time" in the report
    // would be worse than an obviously-tiny one.
    row.cold.median_us = std::max( 0.01, combined.median_us - alone.median_us );
    row.cold.min_us = std::max( 0.0, combined.min_us - alone.median_us );
    row.cold.max_us = std::max( 0.0, combined.max_us - alone.median_us );
}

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
        // Cold below hot is physically impossible — evicting the cache cannot
        // make a kernel faster. It means the subtraction was swamped, so say so
        // rather than let the reader take the number at face value.
        if ( cold_on && r.cold.valid() && r.cold.median_us <= r.hot.median_us )
            ss << "  [cold within noise]";
        ss << "\n";
    }
    return ss.str();
}

} // namespace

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
    // Caught HERE rather than left to the caller: one of the two callers is the
    // GUI render loop, where an escaping exception takes the window down mid-frame.
    // A partial Results is a usable outcome — whatever sections completed are
    // still valid measurements.
    try {
        Dispatcher& disp = solver->dispatcher();
        KernelRuntime& jit = disp.jit();

        // Rather than rebuilding bindings per kernel family by hand (which would
        // drift from the solver the first time a verb changed), arm the capture
        // sink and take one ordinary step. What comes back is exactly what a step
        // launches: the right kernels, bindings, shapes and baked feature flags for
        // THIS runstring.
        //
        // invalidate() must come FIRST. solverSequence only walks the verb sequence
        // when it (re-)records the plan; once a plan exists it replays it, and a
        // replay issues no launch() calls at all — so with a plan already recorded
        // the sink would capture nothing.
        disp.invalidate();

        std::vector<Captured> captured;
        jit.beginLaunchCapture( &captured );
        // `--benchmark kernels` never produces physics, and `--tmax 0` is a
        // legal way to say "do not simulate" in this mode. Solver::iterate()
        // declines to step once t >= t_max, so give it one step of headroom for
        // the capture only and restore the user's value afterwards.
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

        // Collapse by label. A kernel launched once per subgrid appears once per
        // subgrid; they are the same kernel on different data, so one is
        // measured and the count is carried as launches_per_step.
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

        // Every per-row eviction baseline, collected as they are measured. Their
        // SPREAD is the cold column's resolution: the sweep is subtracted from
        // each pair, so however much that baseline moves between rows is error
        // the column cannot see through.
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
            row.cost_keys = { label }; // captured labels ARE the store keys
            double baseline = 0.0;
            measureOne( disp, system, evictor, [&]( StreamHandle s ) { jit.replayCaptured( c, s ); }, row, &baseline );
            noteBaseline( baseline );
            PHOENIX::print::info( "  " + label + ": " + CLIO::to_str( row.hot.median_us ) + " us", PHOENIX::print::Style::Secondary );
            step_rows.push_back( std::move( row ) );
        }

        // The sum kernel's cost grows with the number of K terms it folds, and that
        // is what an iterator's order buys or costs. Key::weights is a RUNTIME field,
        // so orders the current --solver scheme never uses can still be synthesized from
        // a captured descriptor by varying it.
        std::vector<Row>& sweep_rows = out.sweep;
        const Captured* sum_template = nullptr;
        for ( const auto& c : captured )
            if ( c.key.family == KernelRuntime::Family::SumToInput ) { sum_template = &c; break; }

        if ( sum_template ) {
            const int used_order = int( sum_template->key.weights.size() );
            out.iterator_sum_order = used_order;
            const int max_order = cfg.maxorder > 0 ? cfg.maxorder : int( solver->maximum_k_used() );
            for ( int n = 1; n <= max_order; ++n ) {
                Captured c = *sum_template; // copy: bindings and shape are reused as-is
                c.key.weights.assign( size_t( n ), 1.0 );
                c.key.stage = n;
                // Re-declare the K binding for the order being measured. The
                // captured template was bound for the run's own order (one stage
                // for an RK4 intermediate sum), so leaving it would have the
                // higher orders index past their declared range — and the byte
                // count would keep reporting the template's traffic.
                const size_t stage_stride = size_t( system.p.subgrid_N2_with_halo );
                auto kbind = c.matrices.find( "k" );
                if ( kbind != c.matrices.end() ) kbind->second.count = size_t( n ) * stage_stride;
                c.prefix = "sum_order";
                c.label_index = Type::uint32( n );
                // The cost store is keyed by prefix+label_index, which is what
                // launch() publishes under — not by the display name.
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
                    // An order beyond what the run's K matrices can feed is a
                    // legitimate stop, not a failure of the whole mode: the
                    // captured bindings carry the real K array, sized for this
                    // iterator's k_max.
                    PHOENIX::print::warn( "  sum order " + std::to_string( n ) + " skipped: " + e.what() );
                    break;
                }
            }
        }

        // Not reachable by capturing one step: reductions run on output and adaptive
        // steps, not every step. Driven directly, reusing the same Reduce::makePlan
        // the dispatcher's own reduce verbs use.
        std::vector<Row>& reduce_rows = out.reduce;
        try {
            if ( solver->matrix.components().empty() )
                throw std::runtime_error( "system declares no state component" );
            auto& wf = *solver->matrix.components().front().current;
            // One subgrid's worth, which is what is contiguous at getDevicePtr():
            // the wavefunction is stored per subgrid with halo, so a full-grid
            // count would run off the end of subgrid 0 whenever --solver subgrid > 1.
            const Type::uint32 count = Type::uint32( system.p.subgrid_N2_with_halo );
            const DSL::VectorType elem = wf.deviceElemType();
            auto scratch = disp.getBuffer( Reduce::scratchBytes( count ), BufferPersistence::PersistentDevice, "kernbench_reduce" );
            void* partials = reinterpret_cast<void*>( scratch->deviceAddress() );
            // getDevicePtr() hands back the device ADDRESS, not Buffer::devicePtr()
            // (which is null by design on Vulkan) — see device_matrix.hpp.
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

                // Distinct prefixes per pass. KernelCostStore::record OVERWRITES
                // by name, so launching both under one prefix would leave only
                // the second pass's byte count — and pass 2 folds a handful of
                // partials while pass 1 sweeps the whole grid, so the surviving
                // number would understate the traffic by orders of magnitude.
                const std::string base = k.kind == Reduce::Kind::Extrema ? "extrema" : "reduce";
                const std::string p1 = base + "_p1_" + k.name;
                const std::string p2 = base + "_p2_" + k.name;

                Row row;
                row.section = "reduce";
                row.name = k.name;
                row.note = "both passes";
                // Both passes are timed together, so the traffic is both passes'.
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

        // Now, not earlier: a kernel variant publishes its byte count the first time
        // it is LAUNCHED, so the sweep orders and the reduction passes only exist in
        // the store once the measurements above have run.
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

        // The cold column can only resolve differences larger than how much the
        // eviction sweep itself moved between rows.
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

        // The headline cross-check: what one step's kernels cost, isolated.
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

// Appends every row to the tracking CSV, so a kernel can be followed across
// commits. Best-effort: losing the CSV must not lose the run.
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

} // namespace

int run( SystemParameters& system ) {
    PHOENIX::print::warn( "Isolated kernel benchmark — does not simulate; results are discarded." );

    // Plan batching must be OFF here: with `--solver batch auto` the captured
    // "step" is a whole PLAN (up to 16 steps), so `n/step` would report the plan
    // length and every per-step total would be off by that factor. The launch
    // count is the measurement's denominator, so it is forced rather than left
    // to a flag the user has to remember.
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

} // namespace PHOENIX::BenchKernels
