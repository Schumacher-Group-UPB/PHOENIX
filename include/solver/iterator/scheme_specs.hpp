#pragma once

/**
 * @file scheme_specs.hpp
 * @brief Host-only catalog of the coefficient data of every registered Runge-Kutta scheme.
 */

#include <string>
#include <vector>

#include "solver/iterator/step_plan.hpp"

namespace PHOENIX {

/**
 * @brief The spec (tableau, embedded shape, adaptivity) of a registered Runge-Kutta scheme.
 * @param[in] key [const std::string&] Solver name as registered with REGISTER_SOLVER, e.g. "RK4".
 * @return [const SchemeSpec&] The scheme's spec; the reference stays valid for the program's lifetime.
 * @throws std::out_of_range when no scheme is registered under @p key.
 */
const SchemeSpec& schemeSpec( const std::string& key );

/**
 * @brief Names of all schemes that have a Runge-Kutta spec, in lexicographic order.
 * @return [std::vector<std::string>] The registered keys (SSFM is not a Runge-Kutta scheme and has none).
 */
std::vector<std::string> schemeKeys();

}
