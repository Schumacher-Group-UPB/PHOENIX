#pragma once

/**
 * @file output_plan.hpp
 * @brief Structured `--output` phases: initial, interval series, final, matrices.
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
    bool enabled = true;                  ///< false = `--output <phase> never`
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
 * @brief The four output phases plus the per-invocation batch folder.
 */
struct OutputPlan {
    OutputRule initial;      ///< `--output initial`
    OutputRule interval;     ///< `--output interval`
    OutputRule final_rule;   ///< `--output final`
    OutputRule matrices;     ///< `--output matrices` (history)
    std::string batch;       ///< `matrices/<batch>/`; empty = auto (`batch_000`, `batch_001`, ...)

    std::string global_format; ///< Run-wide format (canonical extension) from `--output type <fmt>` outside any phase.
    bool        global_format_set = false; ///< True when a run-wide format was given.
    int         global_precision = -1; ///< Run-wide text precision from `--output precision <n>` outside any phase.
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


