#pragma once
#include "cuda/typedef.cuh"
#include "solver/solver.hpp"

#include "kernel/kernel_gp_compute.cuh"

/**
 * Contains the Kernels required for the Runge Kutta Solver
 * These Kernels rely on Solver::KernelArguments and Solver::InputOutput
 * to access the necessary data.
 */

namespace PHOENIX::Kernel {

// The stochastic noise kernels (Philox/cuRAND) live on the backend RNG object
// (source/backend/cuda/rng_cuda.cu); the kernels below only consume the noise
// buffer produced by it (args.dev_ptrs.random_number).

} // namespace PHOENIX::Kernel
