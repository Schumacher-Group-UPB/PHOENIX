#pragma once

/**
 * @file launch_types.hpp
 * @brief Backend-neutral launch vocabulary.
 *
 * The step verbs and the kernel runtime speak these types rather than CUDA's dim3, so
 * one implementation serves every backend.
 */

#include <cstdint>

namespace PHOENIX {

/**
 * @brief A kernel launch geometry.
 * @note `g*` counts groups/blocks and `b*` is the group extent. PHOENIX launches 1-D
 * grids of 1-D blocks, but all three axes are carried so the shape maps onto both
 * cuLaunchKernel and vkCmdDispatch without a lossy conversion.
 */
struct LaunchShape {
    std::uint32_t gx = 1, gy = 1, gz = 1; ///< number of groups/blocks per axis
    std::uint32_t bx = 1, by = 1, bz = 1; ///< group/block extent per axis
};

/**
 * @brief Opaque handle for the backend's submission context.
 * @note A cudaStream_t on CUDA, the recording VkCommandBuffer on Vulkan; never
 * dereferenced by neutral code.
 */
using StreamHandle = void*;

/**
 * @brief The standard launch geometry: a 1-D grid of 1-D blocks covering @p N_c * @p N_r.
 * @param[in] block_size [std::uint32_t] Threads per block.
 * @param[in] N_c [std::uint32_t] Number of columns to cover.
 * @param[in] N_r [std::uint32_t] Number of rows to cover; defaults to 1.
 * @return [LaunchShape] Grid and block dimensions.
 * @note This is the single source of truth for that formula; backend-neutral callers use
 * it instead of naming dim3.
 */
inline LaunchShape defaultLaunchShape( std::uint32_t block_size, std::uint32_t N_c, std::uint32_t N_r = 1 ) {
    LaunchShape shape;
    shape.bx = block_size;
    shape.gx = ( N_c * N_r + block_size ) / block_size;
    return shape;
}

/**
 * @brief A device memory address.
 * @note The raw device pointer on CUDA, the VK_KHR_buffer_device_address on Vulkan; one
 * argument layout then serves both backends.
 */
using DeviceAddress = std::uint64_t;

}
