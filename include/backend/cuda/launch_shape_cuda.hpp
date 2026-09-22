#pragma once

/**
 * @file launch_shape_cuda.hpp
 * @brief dim3 -> LaunchShape, the one conversion CUDA call sites need.
 *
 * Solver::getLaunchParameters keeps returning a {block, grid} dim3 pair (it is
 * CUDA-side code and the CUDA launch takes dim3 anyway); the neutral
 * KernelRuntime::launch speaks LaunchShape. Converting right at the launch
 * boundary keeps every call site a one-liner and keeps dim3 out of the neutral
 * runtime.
 */

#include <vector_types.h> // dim3

#include "backend/launch_types.hpp"
#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief Convert a CUDA {grid, block} dim3 pair into a neutral LaunchShape.
 */
inline LaunchShape toShape( dim3 grid, dim3 block ) {
    return LaunchShape{ grid.x, grid.y, grid.z, block.x, block.y, block.z };
}

} // namespace PHOENIX
