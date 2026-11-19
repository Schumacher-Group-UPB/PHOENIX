#pragma once

/**
 * @file launch_shape_cuda.hpp
 * @brief dim3 to LaunchShape, the one conversion CUDA call sites need.
 *
 * Solver::getLaunchParameters still returns a {block, grid} dim3 pair, so the conversion happens
 * at the launch boundary and dim3 stays out of the neutral runtime.
 */

#include <vector_types.h>

#include "backend/launch_types.hpp"
#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief Converts a CUDA {grid, block} dim3 pair into a neutral LaunchShape.
 * @param[in] grid [dim3] Grid dimensions in blocks.
 * @param[in] block [dim3] Block dimensions in threads.
 * @return [LaunchShape] The equivalent neutral shape.
 */
inline LaunchShape toShape( dim3 grid, dim3 block ) {
    return LaunchShape{ grid.x, grid.y, grid.z, block.x, block.y, block.z };
}

}
