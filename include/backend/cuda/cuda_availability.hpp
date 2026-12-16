#pragma once

/**
 * @file cuda_availability.hpp
 * @brief CUDA runtime discovery and availability probing for a multi-backend binary.
 *
 * The CUDA runtime libraries are delay-loaded, so the executable starts on a machine without the
 * CUDA toolkit; the dispatcher asks runtimeAvailable() before any CUDA call.
 */

#include <string>

namespace PHOENIX::CUDA {

/**
 * @brief The CUDA toolkit root to load the runtime from.
 * PHOENIX_CUDA wins so a user can point the binary at another toolkit. The baked root is used only
 * while it still contains an include directory, so a copied release falls back to the environment
 * rather than a stale path.
 * @return [std::string] `PHOENIX_CUDA` when set, else the build-time toolkit when it still exists, else
 * `CUDA_PATH` on Windows / `CUDA_HOME` elsewhere; empty when none is available.
 */
std::string toolkitRoot();

/**
 * @brief True when the CUDA runtime libraries can be loaded.
 * @return [bool] On Windows, whether the delay-loaded imports resolved from toolkitRoot() or the default
 * DLL search; on other platforms always true. Cached after the first call.
 * @note The dynamic loader would have refused to start the process without libcudart, cufft and
 * nvrtc, so reaching this point means they are present.
 */
bool runtimeAvailable();

}
