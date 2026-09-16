#include "backend/cuda/dispatcher_cuda.hpp"
#include "backend/cuda/autotuner_cuda.hpp"
#include "backend/cuda/buffer_cuda.hpp"
#include "backend/cuda/fft_cuda.hpp"
#include "backend/cuda/rng_cuda.hpp"
#include "backend/cuda/kernel_runtime_cuda.hpp"

#include <iostream>
#include <string>
#include <vector>

#include "misc/commandline_io.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

DispatcherCUDA::DispatcherCUDA( Solver& solver ) : Dispatcher( solver ) {
    kernels_ = std::make_unique<KernelRuntimeCUDA>( solver, *this );
}

DispatcherCUDA::~DispatcherCUDA() {
    teardownPlan();
    // The timing events outlive individual plans (a re-record reuses them), so
    // they are released here rather than in teardownPlan.
    for ( cudaEvent_t ev : timestamps_ )
        if ( ev ) cudaEventDestroy( ev );
    timestamps_.clear();
}

// ---- Plan primitives: the CUDA-graph half of Dispatcher::solverSequence - //

void DispatcherCUDA::beginPlanRecord() {
    cudaStreamCreate( &stream_ );
    kernels_->beginCapture();
    cudaStreamBeginCapture( stream_, cudaStreamCaptureModeGlobal );
    plan_recording_ = true;
    if ( !planRecordQuiet() )
        std::cout << PHOENIX::CLIO::prettyPrint( "Capturing CUDA Graph", PHOENIX::CLIO::Control::Secondary | PHOENIX::CLIO::Control::Info ) << std::endl;
}

void DispatcherCUDA::endPlanRecord() {
    plan_recording_ = false;
    cudaStreamEndCapture( stream_, &graph_ );
    kernels_->endCapture();
    cudaGraphInstantiate( &instance_, graph_, NULL, NULL, 0 );
    graph_created_ = true;
    solverMarkParametersClean( solver_ );
    // Node count for the note only; a local vector, not a member — nothing else
    // needs the nodes.
    size_t num_nodes = 0;
    cudaGraphGetNodes( graph_, nullptr, &num_nodes );
    std::vector<cudaGraphNode_t> nodes( num_nodes );
    cudaGraphGetNodes( graph_, nodes.data(), &num_nodes );
    if ( !planRecordQuiet() )
        std::cout << PHOENIX::CLIO::prettyPrint( "CUDA Graph created with " + std::to_string( num_nodes ) + " nodes", PHOENIX::CLIO::Control::Secondary | PHOENIX::CLIO::Control::Info ) << std::endl;
}

void DispatcherCUDA::synchronizeDevice() {
    cudaDeviceSynchronize();
}

// ---- per-kernel timing (see Dispatcher for the design) ------------------- //

unsigned DispatcherCUDA::timestampCapacity() const {
    return KernelTiming::kMaxTimestampSlots;
}

void DispatcherCUDA::ensureTimestamps( unsigned index ) {
    while ( timestamps_.size() <= index ) {
        cudaEvent_t ev = nullptr;
        // Timing enabled (the default): cudaEventDisableTiming would make these
        // usable as dependencies only, which is the opposite of the point.
        cudaEventCreateWithFlags( &ev, cudaEventDefault );
        timestamps_.push_back( ev );
    }
}

void DispatcherCUDA::recordTimestamp( unsigned index ) {
    if ( index >= KernelTiming::kMaxTimestampSlots ) return;
    ensureTimestamps( index );
    // On the PLAN stream, not the default one. Recording on stream 0 while a
    // capture is in progress on another stream is what made the old code
    // impossible to capture, and forced the whole graph bypass.
    //
    // cudaEventRecordExternal is REQUIRED while capturing: without it the event
    // becomes internal to the graph, usable only as a dependency between its
    // nodes, and cudaEventElapsedTime from outside reports 0. That is exactly
    // what the first attempt did -- every captured kernel timed as 0.0 us while
    // the one kernel launched outside the plan timed correctly.
    if ( plan_recording_ )
        cudaEventRecordWithFlags( timestamps_[index], static_cast<cudaStream_t>( planStream() ),
                                  cudaEventRecordExternal );
    else
        cudaEventRecord( timestamps_[index], static_cast<cudaStream_t>( planStream() ) );
}

void DispatcherCUDA::resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) {
    out_us.assign( pair_count, 0.0 );
    for ( unsigned i = 0; i < pair_count; ++i ) {
        const unsigned a = 2 * ( first + i ), b = a + 1;
        if ( b >= timestamps_.size() ) break;
        float ms = 0.f;
        // A pair that was never recorded returns an error rather than a time;
        // leaving the slot at 0 is right, it simply did not run this step.
        if ( cudaEventElapsedTime( &ms, timestamps_[a], timestamps_[b] ) == cudaSuccess )
            out_us[i] = double( ms ) * 1000.0;
    }
}

void DispatcherCUDA::replayPlan() {
    cudaGraphLaunch( instance_, stream_ );
}

void DispatcherCUDA::invalidate() {
    solverMarkParametersDirty( solver_ );
}

std::unique_ptr<Buffer> DispatcherCUDA::getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) {
    return std::make_unique<BufferCUDA>( bytes, flags, name, stream_ );
}

std::unique_ptr<Autotuner> DispatcherCUDA::makeAutotuner() {
    return std::make_unique<AutotunerCUDA>( solver_ );
}

std::unique_ptr<Compute::Device::FFT> DispatcherCUDA::getFFT() {
    return std::make_unique<FFTCUDA>( solver_.system.precision );
}

std::unique_ptr<Compute::Device::RNG> DispatcherCUDA::getRNG() {
    const auto engine = solver_.system.rng_engine == "curand" ? RngCUDA::Engine::Curand : RngCUDA::Engine::Philox;
    return std::make_unique<RngCUDA>( *kernels_, *this, engine, solver_.system.block_size );
}

// The reduction verbs are backend-neutral now (Dispatcher::reduceNorm /
// reduceExtrema / reduceSum in source/backend/dispatcher.cpp), so CUDA supplies
// nothing for them: the two-pass launches go through kernels_->launch and the
// partials live in a Buffer from getBuffer(). See include/backend/reduce_plan.hpp.

// ---- Full-grid <-> subgrid halo transfers ------------------------------ //


void DispatcherCUDA::haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                     const HaloTransferGeometry& geometry, StreamHandle stream ) {
    launchHaloGridTransfer( KernelRuntime::Family::HaloToFull, full_grid, subgrid_ptrs, elem, geometry, stream );
}

void DispatcherCUDA::fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                      const HaloTransferGeometry& geometry, StreamHandle stream ) {
    launchHaloGridTransfer( KernelRuntime::Family::HaloToSubgrid, full_grid, subgrid_ptrs, elem, geometry, stream );
}

void DispatcherCUDA::teardownPlan() {
    if ( instance_ ) cudaGraphExecDestroy( instance_ );
    if ( graph_ )    cudaGraphDestroy( graph_ );
    if ( stream_ )   cudaStreamDestroy( stream_ );
    instance_      = nullptr;
    graph_         = nullptr;
    stream_        = nullptr;
    graph_created_ = false;
    // Per-subgrid launch argument lists reference the old subgrid pointer
    // layouts; drop them so they are rebuilt for the re-recorded plan. The
    // reduce scratch is a persistent Buffer now, so it is not freed here.
    kernels_->invalidate();
}

} // namespace PHOENIX
