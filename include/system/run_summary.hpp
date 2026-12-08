#pragma once

/**
 * @file run_summary.hpp
 * @brief End-of-run statistics shared by the `manifest.json` `summary` object and the GUI Run Summary window.
 */

#include <cstdint>
#include <string>
#include <vector>

#include "analysis/matrix_stats.hpp"

namespace PHOENIX {

class SystemParameters;

/**
 * @brief Final statistics of one matrix.
 * @note `is_complex` decides which fields are meaningful: a real-valued matrix has no imaginary part, so its value range is the Re range.
 */
struct RunSummaryMatrix {
    std::string                         label;             ///< Matrix label.
    bool                                is_complex = true; ///< Complex vs. real-valued matrix.
    PHOENIX::Analysis::MatrixStatsFrame stats;             ///< Strided final-frame statistics.
};

/**
 * @brief The clock, memory and configuration figures of a finished run.
 * Plain data without pointers into the session. `matrices` is filled by the headless session; the GUI window keeps its own richer rows instead.
 */
struct RunSummary {
    bool        valid     = false; ///< Whether a finished run was captured.
    bool        failed    = false; ///< The session ended in the Failed state.
    bool        completed = false; ///< The run reached t_max (as opposed to stopped early).
    std::string error;             ///< Session error, when failed.

    double        t_reached = 0.0; ///< Simulation time reached, in ps.
    double        t_max     = 0.0; ///< Requested end time, in ps.
    double        dt        = 0.0; ///< Final timestep, in ps.
    std::uint64_t iterations = 0;  ///< Total completed solver iterations.

    double        preparation_s = 0.0; ///< First-step preparation (JIT + warm-up), in seconds.
    double        wall_s        = 0.0; ///< Steady-state wall clock, excluding preparation, in seconds.
    double        steady_sim_s  = 0.0; ///< Simulation time covered by the steady window, in ps.
    std::uint64_t steady_iters  = 0;   ///< Iterations covered by the steady window.

    int         N_c = 0, N_r = 0;               ///< Grid dimensions.
    int         subgrid_c = 0, subgrid_r = 0;   ///< Subgrid layout.
    double      L_x = 0.0, L_y = 0.0;           ///< Physical box size.
    double      device_mb = 0.0, host_mb = 0.0; ///< Peak matrix memory.
    std::string backend;                        ///< Compute backend name.
    std::string precision;                      ///< JIT precision ceiling.
    std::string rng_engine;                     ///< RNG engine name.
    std::string random_seed;                    ///< RNG seed, formatted.
    std::string device_name;                    ///< Selected device name.
    std::string output_path;                    ///< Per-run output directory.
    std::string zone_summary;                   ///< Refinement zone summary (SystemParameters::zoneSummary()); empty without zones.

    std::vector<RunSummaryMatrix> matrices; ///< Per-matrix final statistics (headless capture only).
};

/**
 * @brief Captures the end-of-run figures from the system parameters and the stored timing values.
 * Reaching t_max is the only completion signal that survives a stop, because a manual Stop and a natural end both fold the worker to Finished.
 * @param[in] system [const SystemParameters&] Parameters whose clock, grid, backend and output path are recorded.
 * @param[in] failed [bool] Whether the session ended in the Failed state.
 * @param[in] error [const std::string&] Session error text, recorded when @p failed.
 * @return [RunSummary] The summary with `valid` set and `matrices` empty.
 */
RunSummary captureRunSummary( const SystemParameters& system, bool failed, const std::string& error );

}
