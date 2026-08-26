// CUDA half of the autotuner (include/backend/cuda/autotuner_cuda.hpp).
// Two overrides; everything else is in source/backend/autotuner.cu.

#include "backend/cuda/autotuner_cuda.hpp"

#include <cuda_runtime.h>

#include "solver/solver.hpp"

namespace PHOENIX {

Type::uint32 AutotunerCUDA::maxThreadsPerBlock() const {
    // 1024 is the floor for every architecture PHOENIX supports, so it is the
    // safe answer if the query fails rather than a guess that could admit an
    // unlaunchable candidate.
    int max_threads = 1024;
    cudaDeviceGetAttribute( &max_threads, cudaDevAttrMaxThreadsPerBlock, solver_.system.cuda_device );
    return Type::uint32( max_threads );
}

} // namespace PHOENIX
