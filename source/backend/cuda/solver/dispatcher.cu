#include "backend/cuda/dispatcher_cuda.hpp"
#include "backend/cuda/buffer_cuda.hpp"
#include "backend/cuda/fft_cuda.hpp"
#include "backend/cuda/rng_cuda.hpp"

#include <iostream>
#include <string>
#include <vector>

#include "misc/commandline_io.hpp"

namespace PHOENIX {

DispatcherCUDA::DispatcherCUDA( Solver& solver ) : solver_( solver ) {}

DispatcherCUDA::~DispatcherCUDA() {
    teardown();
}

void DispatcherCUDA::solverSequence( bool with_graph, const SequenceContent& content ) {
    auto& system = solver_.system;
    const bool eff_with_graph = with_graph && !system.benchmarkingActive();

    // Record when: first call, benchmarking bypass (run kernels directly), or
    // runtime parameter changes. Otherwise replay the recorded plan.
    if ( not graph_created_ or not eff_with_graph or solver_.parameters_are_dirty.load() ) {
        if ( graph_created_ and solver_.parameters_are_dirty.load() )
            teardown();

        std::vector<Solver::KernelArguments> v_kernel_arguments;
        const Type::uint32 num_subgrids = system.p.subgrids_columns * system.p.subgrids_rows;
        v_kernel_arguments.reserve( num_subgrids );
        for ( Type::uint32 subgrid = 0; subgrid < num_subgrids; subgrid++ )
            v_kernel_arguments.push_back( solver_.generateKernelArguments( subgrid ) );

        if ( eff_with_graph ) {
            cudaStreamCreate( &stream_ );
            cudaStreamBeginCapture( stream_, cudaStreamCaptureModeGlobal );
            std::cout << PHOENIX::CLIO::prettyPrint( "Capturing CUDA Graph", PHOENIX::CLIO::Control::Secondary | PHOENIX::CLIO::Control::Info ) << std::endl;
        }

        if ( system.use_twin_mode ) {
            synchronizeHalos( stream_, solver_.matrix.wavefunction_plus.getSubgridDevicePtrs() );
            synchronizeHalos( stream_, solver_.matrix.wavefunction_minus.getSubgridDevicePtrs() );
            if ( system.use_reservoir ) {
                synchronizeHalos( stream_, solver_.matrix.reservoir_plus.getSubgridDevicePtrs() );
                synchronizeHalos( stream_, solver_.matrix.reservoir_minus.getSubgridDevicePtrs() );
            }
        } else {
            synchronizeHalos( stream_, solver_.matrix.wavefunction_plus.getSubgridDevicePtrs() );
            if ( system.use_reservoir )
                synchronizeHalos( stream_, solver_.matrix.reservoir_plus.getSubgridDevicePtrs() );
        }

        for ( Type::uint32 subgrid = 0; subgrid < num_subgrids; subgrid++ ) {
            current_subgrid_ = subgrid;
            current_args_    = &v_kernel_arguments[subgrid];
            content();
        }
        current_args_ = nullptr;

        if ( eff_with_graph ) {
            cudaStreamEndCapture( stream_, &graph_ );
            cudaGraphInstantiate( &instance_, graph_, NULL, NULL, 0 );
            graph_created_ = true;
            solver_.parameters_are_dirty.store( false );
            cudaGraphGetNodes( graph_, nullptr, &num_nodes_ );
            delete[] nodes_;
            nodes_ = new cudaGraphNode_t[num_nodes_];
            cudaGraphGetNodes( graph_, nodes_, &num_nodes_ );
            std::cout << PHOENIX::CLIO::prettyPrint( "CUDA Graph created with " + std::to_string( num_nodes_ ) + " nodes", PHOENIX::CLIO::Control::Secondary | PHOENIX::CLIO::Control::Info ) << std::endl;
        }
    } else {
        cudaGraphLaunch( instance_, stream_ );
    }
}

void DispatcherCUDA::invalidate() {
    solver_.parameters_are_dirty.store( true );
}

std::unique_ptr<Buffer> DispatcherCUDA::getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) {
    return std::make_unique<BufferCUDA>( bytes, flags, name, stream_ );
}

std::unique_ptr<Compute::Device::FFT> DispatcherCUDA::getFFT() {
    return std::make_unique<FFTCUDA>();
}

std::unique_ptr<Compute::Device::RNG> DispatcherCUDA::getRNG() {
    const auto engine = solver_.system.rng_engine == "curand" ? RngCUDA::Engine::Curand : RngCUDA::Engine::Philox;
    return std::make_unique<RngCUDA>( engine, solver_.system.block_size );
}

void DispatcherCUDA::teardown() {
    if ( instance_ ) cudaGraphExecDestroy( instance_ );
    if ( graph_ )    cudaGraphDestroy( graph_ );
    if ( stream_ )   cudaStreamDestroy( stream_ );
    delete[] nodes_;
    instance_      = nullptr;
    graph_         = nullptr;
    stream_        = nullptr;
    nodes_         = nullptr;
    num_nodes_     = 0;
    graph_created_ = false;
}

CUDAMatrix<Type::complex>& DispatcherCUDA::select( KInput in, bool minus ) {
    auto& matrix = solver_.matrix;
    switch ( in ) {
        case KInput::Wavefunction:       return minus ? matrix.wavefunction_minus       : matrix.wavefunction_plus;
        case KInput::BufferWavefunction: return minus ? matrix.buffer_wavefunction_minus : matrix.buffer_wavefunction_plus;
        case KInput::Reservoir:          return minus ? matrix.reservoir_minus          : matrix.reservoir_plus;
        case KInput::BufferReservoir:    return minus ? matrix.buffer_reservoir_minus    : matrix.buffer_reservoir_plus;
    }
    return matrix.wavefunction_plus;
}

} // namespace PHOENIX
