#pragma once

/**
 * @file cuda_error.hpp
 * @brief The one CUDA runtime error check.
 *
 * Non-recoverable by definition: a failed cudaMalloc/cudaMemcpy/cudaFree means
 * the run's device state is untrustworthy, so it is reported through
 * PHOENIX::fatal (pretty message + throw) and the run aborts rather than letting
 * a failed copy silently corrupt a simulation.
 */

#include <cuda_runtime.h>

#include <string>

#include "misc/commandline_io.hpp"

namespace PHOENIX {

/**
 * @brief Reports a failed CUDA call and aborts the run.
 */
inline void checkCudaError( cudaError_t err, const std::string& what ) {
    if ( err != cudaSuccess )
        fatal( what + " failed: " + cudaGetErrorString( err ) );
}

} // namespace PHOENIX
