#pragma once

/**
 * @file slangc_locator.hpp
 * @brief Discovery of the slangc executable the JIT compile path shells out to.
 */

#include <string>

namespace PHOENIX {

/**
 * @brief Locates the slangc executable, optionally reporting that it came from the bundle.
 * Precedence is beside the executable, then PHOENIX_SLANGC, then PATH, then the baked in-tree
 * path, so an extracted bundle works unchanged while a system install is still honoured.
 * @param[in,out] bundled [bool*] When non-null, set true when the hit was beside the executable rather than from the environment.
 * @return [std::string] The path, or an empty string when nothing was found; the caller reports that.
 */
std::string resolveSlangc( bool* bundled = nullptr );

}
