#pragma once

/**
 * @file compare_config.hpp
 * @brief `--compare` post-hoc matrix comparison configuration.
 */

#include <string>

namespace PHOENIX {

/**
 * @brief Post-hoc comparison of two matrix files: writes `compare_<name>.csv` and a delta matrix, then exits.
 */
struct CompareConfig {
    std::string a, b;               ///< Matrix files; empty `a` means the mode is off.
    std::string delta = "diff";     ///< Delta kind: diff | abs | phase | abs2.
    bool        normalize = false;  ///< Normalise both fields to the largest |z|^2 before differencing.
    std::string name;               ///< Output label; empty derives `<stem A>_vs_<stem B>`.

    /**
     * @brief Whether `--compare` was given.
     * @return [bool] True when a first file is set.
     */
    bool enabled() const { return !a.empty(); }
};
}
