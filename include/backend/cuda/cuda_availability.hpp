#pragma once

/**
 * @file cuda_availability.hpp
 * @brief CUDA runtime discovery/availability for a multi-backend binary.
 *
 * PHOENIX links the CUDA runtime libraries (cudart/cufft/curand/nvrtc) as
 * delay-loaded imports on Windows, so the executable STARTS on a machine that
 * has no CUDA toolkit. Before any CUDA call the dispatcher asks
 * runtimeAvailable(); a missing runtime then becomes a clean error (or a
 * fallback to Vulkan) instead of a load-time crash.
 *
 * Host-only and CUDA-header-free, so it compiles without the CUDA language.
 */

#include <string>

namespace PHOENIX::CUDA {

/**
 * @brief The CUDA toolkit root to search first.
 *
 * `PHOENIX_CUDA` when set, else the toolkit this binary was built against
 * (when it still exists), else `CUDA_PATH` (Windows) / `CUDA_HOME` (other
 * platforms). Empty when none is available; the loader then falls back to the
 * normal DLL search (PATH).
 */
std::string toolkitRoot();

/**
 * @brief True when the CUDA runtime libraries can be loaded.
 *
 * Windows: pre-loads them from `toolkitRoot()/bin/x64` (CUDA 13+) or
 * `toolkitRoot()/bin` (CUDA 12.x), then the default DLL search, and keeps them
 * resident, so the delay-loaded imports resolve and an absent toolkit is
 * detected without crashing. Other platforms: always true — the dynamic linker
 * would not have started the process without them.
 *
 * Cached after the first call.
 */
bool runtimeAvailable();

} // namespace PHOENIX::CUDA
