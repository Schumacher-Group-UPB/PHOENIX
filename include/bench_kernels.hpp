#pragma once

/**
 * @file bench_kernels.hpp
 * @brief Isolated kernel benchmark (`--benchmark kernels`): measures each GPU
 *        kernel on its own, accurately, instead of sampling them inside a live
 *        simulation.
 *
 * WHY THIS EXISTS, when --benchmark already reports per-kernel times. The
 * runtime benchmark timestamps kernels in situ, by writing timing markers into
 * the solver's execution plan. That instrumentation is not free, and it is not
 * equally not-free across backends: on CUDA the markers become event-record
 * nodes inside the captured graph that the driver cannot pipeline across, while
 * on Vulkan they are timestamp writes into an already-serial command buffer.
 * The per-kernel numbers are therefore inflated by an amount that differs per
 * backend, which makes them unusable for cross-backend comparison.
 *
 * This mode measures the same kernels with no observer effect at all, because it
 * times BATCHES rather than individual launches (see backend/kernel_timing.hpp):
 * no events, no timestamp queries, no per-launch synchronization on either
 * backend. What it gives up is context — a kernel here runs on its own, not
 * between the neighbours that would evict its cache lines — which is why it
 * reports a cache-cold column alongside the hot one rather than a single number.
 *
 * The two are complements, not rivals: --benchmark stays the live readout of a
 * running simulation, this is the authoritative measurement of a kernel.
 *
 * The runstring is an ORDINARY one. Every parameter the solver accepts (pump,
 * pulse, potential, initial state, precision, iterator, subgrids) is parsed and
 * applied, because what gets benchmarked is whatever kernels that configuration
 * implies — feature flags are baked into the kernels at codegen, so a run with
 * a reservoir does not measure the same physics kernel as one without.
 *
 * No physics is produced: the mode runs one step to learn the launch list, then
 * re-runs individual kernels on whatever the buffers happen to hold. The values
 * are meaningless and nothing is written but the report.
 *
 * The implementation lives in source/bench_kernels.cpp; it drives Solver
 * (solver.hpp is host-compiler safe).
 */

#include <cstdint>
#include <string>
#include <vector>

#include "backend/kernel_timing.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {
class Solver;
}

/**
 * @brief Isolated kernel benchmark run mode.
 */
namespace PHOENIX::BenchKernels {

/**
 * @brief One measured kernel.
 */
struct Row {
    std::string section;       ///< "step" | "sum" | "reduce"
    std::string name;          ///< display name
    KernelTiming::Sample hot;  ///< cache-hot measurement
    KernelTiming::Sample cold; ///< cache-cold measurement; launches == 0 when off
    int launches_per_step = 1; ///< how many times a real step runs this kernel
    std::uint64_t bytes_per_call = 0;   ///< compulsory traffic per launch
    std::vector<std::string> cost_keys; ///< KernelCostStore names, resolved after measuring
    std::string note;                   ///< extra report annotation

    /**
     * @brief Per-STEP hot cost, which is what compares against a per-step wall time.
     * @return hot median us times launches_per_step.
     */
    double hotStepUs() const {
        return hot.median_us * double( launches_per_step );
    }
    /**
     * @brief Per-STEP cold cost.
     * @return cold median us times launches_per_step, or 0 when cold is unavailable.
     */
    double coldStepUs() const {
        return cold.valid() ? cold.median_us * double( launches_per_step ) : 0.0;
    }
    /**
     * @brief Achieved bandwidth for a given per-launch time.
     * @param us  per-launch time in microseconds.
     * @return GB/s, or 0 when @p us or bytes_per_call is non-positive.
     */
    double gbs( double us ) const {
        return us > 0.0 && bytes_per_call > 0 ? double( bytes_per_call ) / ( us * 1.0e-6 ) / 1.0e9 : 0.0;
    }
    /**
     * @brief Whether the cold measurement is inside the eviction sweep's noise.
     *
     * Cold at or below hot cannot be real — evicting the cache does not make a
     * kernel faster — so it means the subtraction was swamped by the eviction
     * sweep's own jitter. Callers must present these as "no measurable penalty",
     * never as a speed-up.
     *
     * @return true when cold is valid and its median does not exceed hot's.
     */
    bool coldWithinNoise() const {
        return cold.valid() && cold.median_us <= hot.median_us;
    }
};

/**
 * @brief Everything one measurement pass produced.
 */
struct Results {
    std::vector<Row> step;   ///< the kernels this configuration's step launches
    std::vector<Row> sweep;  ///< summation order sweep
    std::vector<Row> reduce; ///< reductions
    double peak_gbs = 0.0;   ///< measured-copy (or --benchmark peak override) bandwidth: the roofline for %measured_peak
    double cold_noise_floor_us = 0.0; ///< spread of the eviction sweep itself
    bool cold_available = false;      ///< whether the cold column was measured
    int captured_launches = 0;        ///< launches seen in the one captured step
    int distinct_kernels = 0;         ///< distinct kernels among them
    int iterator_sum_order = 0;       ///< which sweep order this run's --solver scheme uses

    /** @brief Sum of per-step hot costs over the step kernels. */
    double hotStepTotalUs() const;
    /** @brief Sum of per-step cold costs over the step kernels. */
    double coldStepTotalUs() const;
};

/**
 * @brief Measure every kernel @p solver's configuration uses.
 *
 * The solver must already be initialize()d; this neither creates nor destroys
 * it and never enters the simulation loop.
 *
 * Shared by the `--benchmark kernels` run mode and the GUI's benchmarking window
 * so the two can never drift into measuring different things. The GUI calls it
 * with the solver thread parked (ScopedSolverPause): it drives the dispatcher
 * directly, so nothing else may be touching the device.
 *
 * It takes ONE ordinary step to learn the launch list, so the solver's state
 * advances by a step and its recorded plan is torn down. Harmless for the run
 * mode, and for the GUI it means the simulation resumes one step further on with
 * a plan that re-records itself — not that its physics is corrupted.
 *
 * @param solver  an initialized solver.
 * @param system  the run configuration the solver was built from.
 * @return the measured rows; a partial result is usable if a section failed.
 */
Results measure( Solver& solver, SystemParameters& system );

/**
 * @brief The human-readable report, as written to kernel_bench_<run_id>.txt.
 * @param results  the measurements to render.
 * @param system   the run configuration.
 * @param run_id   the run identifier used in the header.
 * @return the report text.
 */
std::string formatReport( const Results& results, const SystemParameters& system, const std::string& run_id );

/**
 * @brief Builds the system, measures it, writes the report to the resolved
 *        results dir (system.benchmark.path, or
 *        `<system.filehandler.outputPath>/benchmarks/` when empty).
 *
 * Never enters the simulation loop.
 *
 * @param system  the parsed run configuration.
 * @return a process exit code.
 */
int run( SystemParameters& system );

} // namespace PHOENIX::BenchKernels
