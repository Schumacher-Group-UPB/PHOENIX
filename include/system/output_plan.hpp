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
    std::vector<std::string> keys;        ///< selection tokens; empty = inherit the legacy selection
    Cadence cadence{ 0.0, CadenceUnit::Picoseconds, true }; ///< Interval/Matrices only

    std::string format; ///< Per-output format override (canonical extension: npy/ash/txt). Empty = inherit global.
    bool        format_set = false; ///< TODO
    int  precision = -1; ///< Per-output text precision override; -1 = inherit global.
    bool precision_set = false; ///< TODO

    /**
     * @brief TODO
     * @return [bool] TODO
     */
    bool hasKeys() const { return !keys.empty(); }
};

/**
 * @brief The four output phases plus the per-invocation batch folder.
 */
struct OutputPlan {
    bool legacy = true;      ///< no phase word was used: behave exactly as before
    OutputRule initial;      ///< `--output initial`
    OutputRule interval;     ///< `--output interval`
    OutputRule final_rule;   ///< `--output final`
    OutputRule matrices;     ///< `--output matrices` (history)
    std::string batch;       ///< `matrices/<batch>/`; empty = auto (`batch_000`, `batch_001`, ...)

    std::string legacy_format; ///< Format/precision for a bare selection block (no phase word).
    bool        legacy_format_set = false; ///< TODO
    int         legacy_precision = -1; ///< TODO
    bool        legacy_precision_set = false; ///< TODO

    /**
     * @brief True when any phase word was used.
     * @return [bool] TODO
     */
    bool hasPhases() const {
        return initial.configured || interval.configured || final_rule.configured || matrices.configured;
    }
    /**
     * @brief True when a periodic full-matrix series is requested.
     * @return [bool] TODO
     */
    bool hasInterval() const { return interval.configured; }
};

}


