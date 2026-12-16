/**
 * @file dispatcher_cuda.cu
 * @brief CUDA realisation of the Dispatcher: the graph plan primitives and the factories.
 */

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
#include "misc/print.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

DispatcherCUDA::DispatcherCUDA( Solver& solver ) : Dispatcher( solver ) {
    kernels_ = std::make_unique<KernelRuntimeCUDA>( solver, *this );
}

DispatcherCUDA::~DispatcherCUDA() {
    teardownPlan();
    for ( cudaEvent_t ev : timestamps_ )
        if ( ev ) cudaEventDestroy( ev );
    timestamps_.clear();
}

void DispatcherCUDA::beginPlanRecord() {
    cudaStreamCreate( &stream_ );
    kernels_->beginCapture();
    cudaStreamBeginCapture( stream_, cudaStreamCaptureModeGlobal );
    plan_recording_ = true;
    if ( !planRecordQuiet() )
        PHOENIX::print::debug( "Capturing CUDA Graph", PHOENIX::print::Style::Secondary );
}

void DispatcherCUDA::endPlanRecord() {
    plan_recording_ = false;
    cudaStreamEndCapture( stream_, &graph_ );
    kernels_->endCapture();
    cudaGraphInstantiate( &instance_, graph_, NULL, NULL, 0 );
    graph_created_ = true;
    solverMarkParametersClean( solver_ );
    size_t num_nodes = 0;
    cudaGraphGetNodes( graph_, nullptr, &num_nodes );
    std::vector<cudaGraphNode_t> nodes( num_nodes );
    cudaGraphGetNodes( graph_, nodes.data(), &num_nodes );
    if ( !planRecordQuiet() )
        PHOENIX::print::debug( "CUDA Graph created with " + std::to_string( num_nodes ) + " nodes", PHOENIX::print::Style::Secondary );
}

void DispatcherCUDA::synchronizeDevice() {
    cudaDeviceSynchronize();
}

unsigned DispatcherCUDA::timestampCapacity() const {
    return KernelTiming::kMaxTimestampSlots;
}

void DispatcherCUDA::ensureTimestamps( unsigned index ) {
    while ( timestamps_.size() <= index ) {
        cudaEvent_t ev = nullptr;
        cudaEventCreateWithFlags( &ev, cudaEventDefault );
        timestamps_.push_back( ev );
    }
}

void DispatcherCUDA::recordTimestamp( unsigned index ) {
    if ( index >= KernelTiming::kMaxTimestampSlots ) return;
    ensureTimestamps( index );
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

long long DispatcherCUDA::fusedSharedMemoryBudget() const {
    int bytes = 48 * 1024;
    if ( cudaDeviceGetAttribute( &bytes, cudaDevAttrMaxSharedMemoryPerBlock, solver_.system.cuda_device ) != cudaSuccess )
        bytes = 48 * 1024;
    return bytes;
}

int DispatcherCUDA::deviceMultiprocessorCount() const {
    int count = 0;
    cudaDeviceGetAttribute( &count, cudaDevAttrMultiProcessorCount, solver_.system.cuda_device );
    return count;
}

std::unique_ptr<Compute::Device::FFT> DispatcherCUDA::getFFT() {
    return std::make_unique<FFTCUDA>( solver_.system.precision );
}

std::unique_ptr<Compute::Device::RNG> DispatcherCUDA::getRNG() {
    const auto engine = solver_.system.rng_engine == "curand" ? RngCUDA::Engine::Curand : RngCUDA::Engine::Philox;
    return std::make_unique<RngCUDA>( *kernels_, *this, engine, solver_.system.block_size );
}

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
    kernels_->invalidate();
}

}
