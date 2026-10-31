#pragma once

/**
 * @file output_plan.hpp
 * @brief Structured `--output` phases: initial, interval series, final, matrices.
 *
 * The legacy grammar (a bare selection list plus an `every <X>` cadence) is
 * still the default: it selects what the start-up dump and the end-of-run dump
 * write, and paces the measurement channels. It never produced a matrix
 * *series* - `every 5 ps all` wrote `initial_*` once and `psi` once at the end -
 * because matrix files were never a channel.
 *
 * This plan adds explicit phases on top, without changing a legacy block:
 *
 *   --output initial  <keys...>                     dump at t = 0
 *   --output final    <keys...>                     dump at the end
 *   --output interval [matrices] every <X> <keys...> periodic full-matrix series
 *   --output matrices [every <X>] [zone ...] [interval n] [time t0] [end t1]
 *                     [batch <name>] <keys...>       history frames
 *
 * Interval snapshots and history frames land in `matrices/<batch>/series/` and
 * `matrices/<batch>/`, so a rerun in the same folder never mixes two
 * geometries or two cadences in one directory.
 *
 * Host-only and backend-neutral.
 */

#include <string>
#include <vector>

#include "system/cadence.hpp"

namespace PHOENIX {

/** @brief One configured output phase. */
struct OutputRule {
    bool configured = false;              ///< the user named this phase
    bool enabled = true;                  ///< false = `--output <phase> never`
    std::vector<std::string> keys;        ///< selection tokens; empty = inherit the legacy selection
    Cadence cadence{ 0.0, CadenceUnit::Picoseconds, true }; ///< Interval/Matrices only

    /** @brief Per-output format override (canonical extension: npy/ash/txt). Empty = inherit global. */
    std::string format;
    bool        format_set = false;
    /** @brief Per-output text precision override; -1 = inherit global. */
    int  precision = -1;
    bool precision_set = false;

    bool hasKeys() const { return !keys.empty(); }
};

/** @brief The four output phases plus the per-invocation batch folder. */
struct OutputPlan {
    bool legacy = true;      ///< no phase word was used: behave exactly as before
    OutputRule initial;      ///< `--output initial`
    OutputRule interval;     ///< `--output interval`
    OutputRule final_rule;   ///< `--output final`
    OutputRule matrices;     ///< `--output matrices` (history)
    std::string batch;       ///< `matrices/<batch>/`; empty = auto (`batch_000`, `batch_001`, ...)

    /** @brief Format/precision for a bare selection block (no phase word). */
    std::string legacy_format;
    bool        legacy_format_set = false;
    int         legacy_precision = -1;
    bool        legacy_precision_set = false;

    /** @brief True when any phase word was used. */
    bool hasPhases() const {
        return initial.configured || interval.configured || final_rule.configured || matrices.configured;
    }
    /** @brief True when a periodic full-matrix series is requested. */
    bool hasInterval() const { return interval.configured; }
};

} // namespace PHOENIX

