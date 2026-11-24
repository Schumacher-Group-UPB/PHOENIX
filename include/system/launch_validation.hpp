#pragma once

/**
 * @file launch_validation.hpp
 * @brief Pre-launch checks of a parsed configuration, shared by `--validate` and the GUI Setup Validate button.
 */

#include <string>
#include <vector>

namespace PHOENIX {

class SystemParameters;

/**
 * @brief Outcome of checkLaunch().
 */
struct LaunchChecks {
    std::vector<std::string> errors;   ///< Fatal problems that block the launch.
    std::vector<std::string> warnings; ///< Non-fatal problems to surface to the user.
};

/**
 * @brief Checks that a parsed configuration can start a run on this machine.
 * Verifies the grid and subgrid divisibility, the end time, step and cadences, the solver scheme, and the
 * backend, precision and device index against what this binary and machine provide. The parser's own
 * validation has already run when @p system exists, so these are the checks that need the solver factory,
 * the backend registry and the device list.
 * @param[in] system [const SystemParameters&] A successfully parsed configuration.
 * @return [LaunchChecks] The errors and warnings; the launch may proceed when `errors` is empty.
 * @note Subgrid divisibility only bites for an explicit `--solver subgrid`, because the automatic layout always picks a divisor.
 */
LaunchChecks checkLaunch( const SystemParameters& system );

}
