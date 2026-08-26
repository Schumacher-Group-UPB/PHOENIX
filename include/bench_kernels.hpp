#pragma once

// Isolated kernel benchmark (`--benchmark kernels`): measures each GPU kernel on
// its own, accurately, instead of sampling them inside a live simulation.
//
// WHY THIS EXISTS, when --benchmark already reports per-kernel times.
//
// The runtime benchmark timestamps kernels in situ, by writing timing markers
// into the solver's execution plan. That instrumentation is not free, and — the
// part that matters — it is not equally not-free across backends: on CUDA the
// markers become event-record nodes inside the captured graph that the driver
// cannot pipeline across, costing ~+105% on a 512^2 RK4 step, while on Vulkan
// they are timestamp writes into an already-serial command buffer, costing
// ~+12%. The result was per-kernel CUDA numbers whose SUM (138.9 us) exceeded
// the same config's real per-step wall time (104.4 us), which is impossible, and
// a cross-backend comparison that came out backwards.
//
// This mode measures the same kernels with no observer effect at all, because it
// times BATCHES rather than individual launches (see backend/kernel_timing.hpp):
// no events, no timestamp queries, no per-launch synchronization on either
// backend. What it gives up is context — a kernel here runs on its own, not
// between the neighbours that would evict its cache lines — which is why it
// reports a cache-cold column alongside the hot one rather than a single number.
//
// The two are complements, not rivals: --benchmark stays the live readout of a
// running simulation, this is the authoritative measurement of a kernel.
//
// The runstring is an ORDINARY one. Every parameter the solver accepts (pump,
// pulse, potential, initial state, precision, iterator, subgrids) is parsed and
// applied, because what gets benchmarked is whatever kernels that configuration
// implies — feature flags are baked into the kernels at codegen, so a run with
// a reservoir does not measure the same physics kernel as one without.
//
// No physics is produced: the mode runs one step to learn the launch list, then
// re-runs individual kernels on whatever the buffers happen to hold. The values
// are meaningless and nothing is written but the report.
//
// The implementation lives in source/bench_kernels.cu (nvcc) because it drives
// Solver (solver.hpp is not host-compiler-safe).

#include <cstdint>
#include <string>
#include <vector>

#include "backend/kernel_timing.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {
class Solver;
}

namespace PHOENIX::BenchKernels {

// One measured kernel.
struct Row {
    std::string section;       // "step" | "sum" | "reduce"
    std::string name;
    KernelTiming::Sample hot;
    KernelTiming::Sample cold; // launches == 0 when the cold measurement is off
    int launches_per_step = 1; // how many times a real step runs this kernel
    std::uint64_t bytes_per_call = 0;
    std::vector<std::string> cost_keys; // KernelCostStore names, resolved after measuring
    std::string note;

    // Per-STEP cost, which is what compares against a per-step wall time.
    double hotStepUs() const {
        return hot.median_us * double( launches_per_step );
    }
    double coldStepUs() const {
        return cold.valid() ? cold.median_us * double( launches_per_step ) : 0.0;
    }
    double gbs( double us ) const {
        return us > 0.0 && bytes_per_call > 0 ? double( bytes_per_call ) / ( us * 1.0e-6 ) / 1.0e9 : 0.0;
    }
    // Cold at or below hot cannot be real — evicting the cache does not make a
    // kernel faster — so it means the subtraction was swamped by the eviction
    // sweep's own jitter. Callers must present these as "no measurable penalty",
    // never as a speed-up.
    bool coldWithinNoise() const {
        return cold.valid() && cold.median_us <= hot.median_us;
    }
};

struct Results {
    std::vector<Row> step;   // the kernels this configuration's step launches
    std::vector<Row> sweep;  // summation order sweep
    std::vector<Row> reduce; // reductions
    double peak_gbs = 0.0;
    double cold_noise_floor_us = 0.0; // spread of the eviction sweep itself
    bool cold_available = false;
    int captured_launches = 0;
    int distinct_kernels = 0;
    int iterator_sum_order = 0; // which sweep order this run's --iterator uses

    double hotStepTotalUs() const;
    double coldStepTotalUs() const;
};

// Measure every kernel `solver`'s configuration uses. The solver must already be
// initialize()d; this neither creates nor destroys it and never enters the
// simulation loop.
//
// Shared by the `--benchmark kernels` run mode and the GUI's benchmarking window
// so the two can never drift into measuring different things. The GUI calls it
// with the solver thread parked (ScopedSolverPause): it drives the dispatcher
// directly, so nothing else may be touching the device.
//
// It takes ONE ordinary step to learn the launch list, so the solver's state
// advances by a step and its recorded plan is torn down. Harmless for the run
// mode, and for the GUI it means the simulation resumes one step further on with
// a plan that re-records itself — not that its physics is corrupted.
Results measure( Solver& solver, SystemParameters& system );

// The human-readable report, as written to kernel_bench_<run_id>.txt.
std::string formatReport( const Results& results, const SystemParameters& system, const std::string& run_id );

// Builds the system, measures it, writes the report to the resolved results dir
// (system.benchmark.path, or <system.filehandler.outputPath>/benchmarks/ when
// empty) and returns a process exit code. Never enters the simulation loop.
int run( SystemParameters& system );

} // namespace PHOENIX::BenchKernels
