#pragma once

/**
 * @file output_plan.hpp
 * @brief Structured `--process output` phases: initial, interval series, final, matrices, at.
 *
 * Interval snapshots land in `matrices/<batch>/series/` and history frames in
 * `matrices/<batch>/`, so one folder never mixes two geometries or cadences.
 */

#include <string>
#include <vector>

#include "system/cadence.hpp"

namespace PHOENIX {

/**
 * @brief One configured output phase.
 */
struct OutputRule {
    bool configured = false;              ///< the user named this phase
    bool enabled = true;                  ///< false = `--process output <phase> never`
    std::vector<std::string> keys;        ///< selection tokens; empty = inherit the global selection
    Cadence cadence{ 0.0, CadenceUnit::Picoseconds, true }; ///< Interval/Matrices only

    std::string format; ///< Per-output format override (canonical extension: npy/ash/txt). Empty = inherit global.
    bool        format_set = false; ///< True when `type` was given for this phase.
    int  precision = -1; ///< Per-output text precision override; -1 = inherit global.
    bool precision_set = false; ///< True when a precision override was given for this phase.

    /**
     * @brief True when this phase names its own selection.
     * @return [bool] Whether `keys` is non-empty.
     */
    bool hasKeys() const { return !keys.empty(); }
};

/**
 * @brief The output phases plus the per-invocation batch folder.
 */
struct OutputPlan {
    OutputRule initial;      ///< `--process output initial`
    OutputRule interval;     ///< `--process output interval`
    OutputRule final_rule;   ///< `--process output final`
    OutputRule matrices;     ///< `--process output matrices` (history)
    OutputRule at_rule;      ///< `--process output [<selection>] at <times>`: selection and format of the `at` dumps
    std::vector<AtTime> at_times; ///< Times of the `at` dumps, in the order given; percentages resolve against `t_max`
    std::string batch;       ///< `matrices/<batch>/`; empty = auto (`batch_000`, `batch_001`, ...)

    std::string global_format; ///< Run-wide format (canonical extension) from `--process output type <fmt>` outside any phase.
    bool        global_format_set = false; ///< True when a run-wide format was given.
    int         global_precision = -1; ///< Run-wide text precision from `--process output precision <n>` outside any phase.
    bool        global_precision_set = false; ///< True when a run-wide precision was given.

    /**
     * @brief True when any phase word was used.
     * @return [bool] True when initial, interval, final or matrices was configured.
     */
    bool hasPhases() const {
        return initial.configured || interval.configured || final_rule.configured || matrices.configured;
    }
    /**
     * @brief True when a periodic full-matrix series is requested.
     * @return [bool] True when the interval phase was configured.
     */
    bool hasInterval() const { return interval.configured; }
};

}


