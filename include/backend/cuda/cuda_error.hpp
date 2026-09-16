#pragma once

// The one CUDA runtime error check. Non-recoverable by definition: a failed
// cudaMalloc/cudaMemcpy/cudaFree means the run's device state is no longer
// trustworthy, so it is reported through PHOENIX::fatal (pretty message + throw)
// and the run aborts. This replaces the old log-and-continue checkCudaError that
// let a failed copy silently corrupt a simulation.
//
// This is the surviving replacement for cuda_macro.cuh, which also carried the
// AOT-era launch/index macros; those were dead once the kernels moved to the DSL
// JIT and have been removed.

#include <cuda_runtime.h>

#include <string>

#include "misc/commandline_io.hpp"

namespace PHOENIX {

// Reports a failed CUDA call and aborts the run.
inline void checkCudaError( cudaError_t err, const std::string& what ) {
    if ( err != cudaSuccess )
        fatal( what + " failed: " + cudaGetErrorString( err ) );
}

} // namespace PHOENIX
