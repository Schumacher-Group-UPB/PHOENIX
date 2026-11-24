#pragma once

/**
 * @file compare_mode.hpp
 * @brief The `--compare` run mode: post-hoc comparison of two matrix files.
 */

namespace PHOENIX {
class SystemParameters;

/**
 * @brief Post-hoc matrix comparison run mode.
 */
namespace CompareMode {

/**
 * @brief Compares the two matrix files named by `--compare` and writes `compare_<name>.csv` and the delta matrix into the output path.
 * @param[in] system [const SystemParameters&] Parsed configuration; `compare` selects files, delta kind and label, `filehandler.outputPath` the target directory.
 * @return [int] 0 on success, 1 when a file cannot be read, the grids differ or an output cannot be written.
 */
int run( const SystemParameters& system );

}
}
