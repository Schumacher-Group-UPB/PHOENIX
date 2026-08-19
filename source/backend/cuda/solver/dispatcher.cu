#include "backend/cuda/dispatcher_cuda.hpp"
#include "backend/cuda/buffer_cuda.hpp"
#include "backend/cuda/fft_cuda.hpp"
#include "backend/cuda/rng_cuda.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "misc/commandline_io.hpp"

namespace PHOENIX {

DispatcherCUDA::DispatcherCUDA( Solver& solver )
    : solver_( solver ), jit_( std::make_unique<JitRuntime>( solver, *this ) ) {}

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

        const Type::uint32 num_subgrids = system.p.subgrids_columns * system.p.subgrids_rows;

        // JIT compile warm-up (subplan 15): run the verb sequence once in
        // prepare mode BEFORE the stream capture so every DSL kernel is
        // compiled and its scalar buffers + argument lists allocated outside
        // the capture (a cudaMalloc / cudaMemcpy inside stream capture is
        // illegal). Prepare mode performs no GPU work. In non-graph mode
        // (adaptive/benchmarking) there is no capture, so the real run below
        // compiles on the fly.
        if ( eff_with_graph ) {
            jit_->beginPrepare();
            for ( Type::uint32 subgrid = 0; subgrid < num_subgrids; subgrid++ ) {
                current_subgrid_ = subgrid;
                content();
            }
            jit_->endPrepare();
        }

        if ( eff_with_graph ) {
            cudaStreamCreate( &stream_ );
            jit_->beginCapture();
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
            content();
        }

        if ( eff_with_graph ) {
            cudaStreamEndCapture( stream_, &graph_ );
            jit_->endCapture();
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

// ------------------------------------------------------------------------ //
// ---- Named-parameter verbs (D-28/H3, subplan 14) ----------------------- //
// ------------------------------------------------------------------------ //
// Backend-neutral (DeviceArguments is Buffer-based); the param Buffers are
// created through the backend's getBuffer (PersistentDevice, H6). Created
// lazily on first use (e.g. Solver::updateKernelTime) — never inside a
// recorded CUDA-graph capture (cudaMalloc is illegal there).

DeviceArguments& Dispatcher::parameters() {
    if ( !params_ )
        params_ = std::make_unique<DeviceArguments>(
            [this]( size_t bytes, BufferPersistence flags, const std::string& name ) {
                return getBuffer( bytes, flags, name );
            } );
    return *params_;
}

DeviceArguments::Index Dispatcher::createParameter( const std::string& name, DSL::VectorType type, double value ) {
    return parameters().createParameter( name, type, value );
}

void Dispatcher::setParameter( const std::string& name, double value ) {
    parameters().setParameter( name, value );
}

double Dispatcher::getParameter( const std::string& name ) const {
    if ( !params_ )
        throw std::out_of_range( "Dispatcher::getParameter: no parameters created yet ('" + name + "')" );
    return params_->getParameter( name );
}

// ------------------------------------------------------------------------ //
// ---- Reduction verbs (I-5 / D-33) ------------------------------------- //
// ------------------------------------------------------------------------ //
// Deterministic two-pass block reduction (kernel_reduce.cuh): pass 1 writes
// one partial per block, pass 2 (single block) reduces the partials, then the
// result is copied back. Launches on the default stream (0), exactly like the
// Thrust reductions they replace — legacy-stream ordering keeps them ordered
// with the recorded-plan stream without extra synchronization.

namespace {

// Number of pass-1 blocks for `count` elements at the fixed reduce block size.
inline Type::uint32 reduceBlockCount( Type::uint32 count ) {
    return ( count + Kernel::Reduce::kReduceBlockSize - 1 ) / Kernel::Reduce::kReduceBlockSize;
}

} // namespace

void DispatcherCUDA::ensureReduceScratch( size_t bytes ) {
    if ( reduce_scratch_bytes_ >= bytes ) return;
    if ( reduce_scratch_ ) cudaFree( reduce_scratch_ );
    cudaMalloc( &reduce_scratch_, bytes );
    reduce_scratch_bytes_ = bytes;
}

template <typename T, typename Acc, typename Map>
Acc DispatcherCUDA::runReduceSum( const void* base, Type::uint32 count ) {
    const Type::uint32 num_blocks = reduceBlockCount( count );
    const dim3 block( Kernel::Reduce::kReduceBlockSize, 1, 1 );
    const dim3 grid( num_blocks, 1, 1 );
    Acc* partials = static_cast<Acc*>( reduce_scratch_ );

    launch( Kernel::Reduce::reduce_sum_blocks<T, Acc, Map>, "reduce", 0, grid, block, 0, static_cast<const T*>( base ), partials, count );
    launch( Kernel::Reduce::reduce_sum_finish<Acc>, "reduce", 0, dim3( 1, 1, 1 ), block, 0, partials, partials, num_blocks );

    Acc result{};
    cudaMemcpy( &result, partials, sizeof( Acc ), cudaMemcpyDeviceToHost );
    return result;
}

template <typename T>
std::pair<Type::real, Type::real> DispatcherCUDA::runReduceExtrema( const void* base, Type::uint32 count ) {
    const Type::uint32 num_blocks = reduceBlockCount( count );
    const dim3 block( Kernel::Reduce::kReduceBlockSize, 1, 1 );
    const dim3 grid( num_blocks, 1, 1 );
    auto* partials = static_cast<Kernel::Reduce::MinMax*>( reduce_scratch_ );

    launch( Kernel::Reduce::reduce_extrema_blocks<T>, "extrema", 0, grid, block, 0, static_cast<const T*>( base ), partials, count );
    launch( Kernel::Reduce::reduce_extrema_finish, "extrema", 0, dim3( 1, 1, 1 ), block, 0, partials, partials, num_blocks );

    Kernel::Reduce::MinMax result{};
    cudaMemcpy( &result, partials, sizeof( Kernel::Reduce::MinMax ), cudaMemcpyDeviceToHost );
    return { result.lo, result.hi };
}

Type::real DispatcherCUDA::reduceNorm( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset ) {
    if ( count == 0 ) return Type::real( 0 );
    const void* base = static_cast<const char*>( buffer.devicePtr() ) + static_cast<size_t>( offset ) * element_size;
    ensureReduceScratch( reduceBlockCount( count ) * sizeof( Kernel::Reduce::MinMax ) );
    if ( element_size == sizeof( Type::complex ) )
        return runReduceSum<Type::complex, Type::real, Kernel::Reduce::MapAbs2>( base, count );
    return runReduceSum<Type::real, Type::real, Kernel::Reduce::MapAbs2>( base, count );
}

std::pair<Type::real, Type::real> DispatcherCUDA::reduceExtrema( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset ) {
    if ( count == 0 ) return { std::numeric_limits<Type::real>::max(), std::numeric_limits<Type::real>::lowest() };
    const void* base = static_cast<const char*>( buffer.devicePtr() ) + static_cast<size_t>( offset ) * element_size;
    ensureReduceScratch( reduceBlockCount( count ) * sizeof( Kernel::Reduce::MinMax ) );
    if ( element_size == sizeof( Type::complex ) )
        return runReduceExtrema<Type::complex>( base, count );
    return runReduceExtrema<Type::real>( base, count );
}

Type::complex DispatcherCUDA::reduceSum( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset ) {
    if ( count == 0 ) return Type::complex( 0, 0 );
    const void* base = static_cast<const char*>( buffer.devicePtr() ) + static_cast<size_t>( offset ) * element_size;
    ensureReduceScratch( reduceBlockCount( count ) * sizeof( Kernel::Reduce::MinMax ) );
    if ( element_size == sizeof( Type::complex ) )
        return runReduceSum<Type::complex, Type::complex, Kernel::Reduce::MapIdentity>( base, count );
    return Type::complex( runReduceSum<Type::real, Type::real, Kernel::Reduce::MapIdentity>( base, count ), Type::real( 0 ) );
}

void DispatcherCUDA::teardown() {
    if ( instance_ ) cudaGraphExecDestroy( instance_ );
    if ( graph_ )    cudaGraphDestroy( graph_ );
    if ( stream_ )   cudaStreamDestroy( stream_ );
    if ( reduce_scratch_ ) cudaFree( reduce_scratch_ );
    delete[] nodes_;
    instance_           = nullptr;
    graph_              = nullptr;
    stream_             = nullptr;
    reduce_scratch_     = nullptr;
    reduce_scratch_bytes_ = 0;
    nodes_              = nullptr;
    num_nodes_          = 0;
    graph_created_      = false;
    // Per-subgrid launch argument lists reference the old subgrid pointer
    // layouts; drop them so they are rebuilt for the re-recorded plan.
    jit_->invalidate();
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
