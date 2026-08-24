#pragma once

// Backend-neutral launch vocabulary.
//
// The dispatcher verbs and the kernel runtime speak these types instead of
// CUDA's dim3 / cudaStream_t, so the (backend-neutral) step verbs can be shared
// by every backend. CUDA converts them back to dim3 / cudaStream_t at the
// launch site; Vulkan maps the shape onto vkCmdDispatch and the stream handle
// onto the command buffer currently being recorded.

#include <cstdint>

namespace PHOENIX {

// A kernel launch geometry: `g*` is the number of groups/blocks, `b*` the
// group/block extent. PHOENIX only ever launches 1-D grids of 1-D blocks today
// (the DSL prologue derives the 2-D addressing from a linear thread id), but
// the three axes are carried so the shape maps onto both cuLaunchKernel and
// vkCmdDispatch without a lossy conversion.
struct LaunchShape {
    std::uint32_t gx = 1, gy = 1, gz = 1;
    std::uint32_t bx = 1, by = 1, bz = 1;
};

// Opaque handle for the backend's submission context: a cudaStream_t on CUDA,
// the recording VkCommandBuffer on Vulkan. Never dereferenced by neutral code.
using StreamHandle = void*;

// PHOENIX's standard launch geometry: a 1-D grid of 1-D blocks covering
// `N_c * N_r` elements at the run's block size. This is the single source of
// truth for that formula — Solver::getLaunchParameters returns the same shape
// as a {block, grid} dim3 pair, and the backend-neutral dispatcher verbs call
// this directly so they never have to name dim3.
inline LaunchShape defaultLaunchShape( std::uint32_t block_size, std::uint32_t N_c, std::uint32_t N_r = 1 ) {
    LaunchShape shape;
    shape.bx = block_size;
    shape.gx = ( N_c * N_r + block_size ) / block_size;
    return shape;
}

// A device memory address. On CUDA this is the raw device pointer value; on
// Vulkan the VK_KHR_buffer_device_address of the allocation. Kernel argument
// lists carry these, which is what lets the two backends share one argument
// layout.
using DeviceAddress = std::uint64_t;

} // namespace PHOENIX
