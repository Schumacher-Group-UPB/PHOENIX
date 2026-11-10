/**
 * @file autotuner_cuda.cu
 * @brief CUDA realisation of the shared Autotuner: the device block-size limit.
 */

#include "backend/cuda/autotuner_cuda.hpp"

#include <cuda_runtime.h>

#include "solver/solver.hpp"

namespace PHOENIX {

Type::uint32 AutotunerCUDA::maxThreadsPerBlock() const {
    int max_threads = 1024;
    cudaDeviceGetAttribute( &max_threads, cudaDevAttrMaxThreadsPerBlock, solver_.system.cuda_device );
    return Type::uint32( max_threads );
}

}
