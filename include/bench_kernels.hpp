#pragma once

/**
 * @file bench_kernels.hpp
 * @brief Isolated kernel benchmark (`--benchmark kernels`): measures each GPU kernel on
 * its own instead of sampling it inside a live simulation.
 * The runtime `--benchmark` timestamps kernels in situ by writing markers into the
 * execution plan. That instrumentation costs differently per backend (CUDA event-record
 * nodes break graph pipelining; Vulkan uses timestamp writes in an already-serial command
 * buffer), so its per-kernel numbers are inflated by a backend-dependent amount and are
 * unusable for cross-backend comparison. This mode times BATCHES rather than individual
 * launches, so it has no observer effect; it gives up context, which is why it reports a
 * cache-cold column beside the hot one.
 *
 * The runstring is an ordinary one: every parameter the solver accepts is parsed and
 * applied, because feature flags are baked into the kernels at codegen. No physics is
 * produced and nothing is written but the report.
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
     * @return [double] hot median us times launches_per_step.
     */
    double hotStepUs() const {
        return hot.median_us * double( launches_per_step );
    }
    /**
     * @brief Per-STEP cold cost.
     * @return [double] cold median us times launches_per_step, or 0 when cold is unavailable.
     */
    double coldStepUs() const {
        return cold.valid() ? cold.median_us * double( launches_per_step ) : 0.0;
    }
    /**
     * @brief Achieved bandwidth for a given per-launch time.
     * @param[in] us [double] per-launch time in microseconds.
     * @return [double] GB/s, or 0 when @p us or bytes_per_call is non-positive.
     */
    double gbs( double us ) const {
        return us > 0.0 && bytes_per_call > 0 ? double( bytes_per_call ) / ( us * 1.0e-6 ) / 1.0e9 : 0.0;
    }
    /**
     * @brief Whether the cold measurement is inside the eviction sweep's noise.
     * @return [bool] true when cold is valid and its median does not exceed hot's.
     * @note Cold at or below hot cannot be real — evicting the cache does not make a
     * kernel faster — so it means the subtraction was swamped by the sweep's own
     * jitter. Present these as "no measurable penalty", never as a speed-up.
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

    /**
     * @brief Sum of per-step hot costs over the step kernels.
     * @return [double] Hot step cost in microseconds, summed over the step kernels.
     */
    double hotStepTotalUs() const;
    /**
     * @brief Sum of per-step cold costs over the step kernels.
     * @return [double] Cold step cost in microseconds, summed over the step kernels.
     */
    double coldStepTotalUs() const;
};

/**
 * @brief Measure every kernel @p solver's configuration uses.
 * The launch list is captured, not rebuilt by hand, so it cannot drift from the solver: the
 * capture sink is armed and one ordinary step is taken, which is why the solver's state advances
 * by a step and its plan is torn down afterwards. invalidate() must precede the capture, because
 * solverSequence only walks the verbs while recording and a replay issues no launch at all. A
 * `--time 0` run is legal here, so t_max is temporarily extended by one step for the capture and
 * restored. Launches are collapsed by label: a kernel launched once per subgrid is the same
 * kernel on different data, so it is measured once and its count carried as launches_per_step.
 * The summation sweep re-declares the K binding per order, because the captured template is bound
 * for the run's own order and higher orders would index past it. Byte counts are resolved from
 * the cost store only after the measurements, since a kernel variant publishes its traffic on its
 * first launch. A throwing section skips only itself: the caller may be the GUI render loop,
 * where an escaping exception would take the window down mid-frame.
 * @param[in,out] solver [Solver&] an initialized solver.
 * @param[in,out] system [SystemParameters&] the run configuration the solver was built from.
 * @return [Results] the measured rows; a partial result is usable if a section failed.
 * @warning The GUI calls this with the solver thread parked (ScopedSolverPause): it
 * drives the dispatcher directly, so nothing else may be touching the device.
 * @note Shared by the `--benchmark kernels` run mode and the GUI's benchmarking window,
 * so the two can never drift into measuring different things. It takes ONE ordinary step
 * to learn the launch list, so the solver's state advances by a step and its recorded
 * plan is torn down; the plan then re-records itself.
 */
Results measure( Solver& solver, SystemParameters& system );

/**
 * @brief Renders the full report: header, the three sections and the per-step totals.
 * @param[in] results [const Results&] Measured kernel rows.
 * @param[in] system [const SystemParameters&] Run configuration the results were measured with.
 * @param[in] run_id [const std::string&] the run identifier used in the header.
 * @return [std::string] the report text.
 * @note The totals are the cross-check against a real per-step wall time: hot excludes host work,
 * parameter uploads and submission, so it must land below one, and cold is an upper bound. FFT is
 * left out because its interface takes no stream, so it cannot be batched.
 */
std::string formatReport( const Results& results, const SystemParameters& system, const std::string& run_id );

/**
 * @brief Builds the system, measures it, writes the report to the resolved results dir.
 * Plan batching is forced off before the solver is built, because the captured "step" would
 * otherwise be a whole plan of up to 16 steps and every per-step figure would be off by that
 * factor; the launch count is the measurement's denominator, so it is not left to a flag the
 * caller has to remember.
 * @param[in,out] system [SystemParameters&] the parsed run configuration.
 * @return [int] 0 when the step section measured something, 1 otherwise.
 * @note The results dir is system.benchmark.path, or
 * `<system.filehandler.outputPath>/benchmarks/` when empty. Never enters the simulation
 * loop.
 */
int run( SystemParameters& system );

}
