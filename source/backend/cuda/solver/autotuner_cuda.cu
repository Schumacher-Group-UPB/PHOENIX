// CUDA half of the autotuner (include/backend/cuda/autotuner_cuda.hpp).
// Three overrides; everything else is in source/backend/autotuner.cu.

#include "backend/cuda/autotuner_cuda.hpp"

#include <algorithm>
#include <vector>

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

double AutotunerCUDA::timeKernel( const std::function<void()>& launch ) {
    const auto& cfg = solver_.system.autotune;
    const int warmup = std::max( 0, cfg.warmup );
    const int reps = std::max( 1, cfg.reps );

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    cudaEventCreateWithFlags( &ev_start, cudaEventDefault );
    cudaEventCreateWithFlags( &ev_stop, cudaEventDefault );

    // The warm-up is not just cache priming: the first launch of a variant also
    // pays its module load, and clocks need a moment to reach their boost state.
    // Timing that would rank candidates by their compile cost, not their speed.
    for ( int i = 0; i < warmup; ++i ) launch();
    cudaDeviceSynchronize();

    std::vector<double> us;
    us.reserve( reps );
    for ( int i = 0; i < reps; ++i ) {
        cudaEventRecord( ev_start, 0 );
        launch();
        cudaEventRecord( ev_stop, 0 );
        cudaEventSynchronize( ev_stop );
        float ms = 0.0f;
        cudaEventElapsedTime( &ms, ev_start, ev_stop );
        us.push_back( double( ms ) * 1000.0 );
    }
    cudaEventDestroy( ev_start );
    cudaEventDestroy( ev_stop );

    return medianOf( std::move( us ) );
}

} // namespace PHOENIX
