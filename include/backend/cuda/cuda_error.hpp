#pragma once

/**
 * @file cuda_error.hpp
 * @brief The one CUDA runtime error check.
 */

#include <cuda_runtime.h>

#include <string>

#include "misc/commandline_io.hpp"

namespace PHOENIX {

/**
 * @brief Reports a failed CUDA call through PHOENIX::fatal, aborting the run.
 * @param[in] err [cudaError_t] Result of the CUDA call; cudaSuccess is a no-op.
 * @param[in] what [const std::string&] Description of the failed operation, included in the message.
 * @note A failed cudaMalloc, copy or free leaves the device state untrustworthy, so there is no
 * recoverable path.
 */
inline void checkCudaError( cudaError_t err, const std::string& what ) {
    if ( err != cudaSuccess )
        fatal( what + " failed: " + cudaGetErrorString( err ) );
}

}
