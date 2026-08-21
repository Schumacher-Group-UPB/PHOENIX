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

    // Subplan 17: install any finished async compiles and (via the dirty flag
    // set there) re-record with them. Runs before the record/replay decision —
    // outside any stream capture — so the arglist purge it performs is safe.
    jit_->installReadyKernels();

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
    return std::make_unique<RngCUDA>( *jit_, engine, solver_.system.block_size );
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
// Deterministic two-pass block reduction (DSL kernels, subplan 16): pass 1
// writes one partial per block, pass 2 (single block) reduces the partials,
// then the result is copied back. Launches on the default stream (0), exactly
// like the Thrust reductions they replace — legacy-stream ordering keeps them
// ordered with the recorded-plan stream without extra synchronization.

namespace {

// Number of pass-1 blocks for `count` elements at the fixed reduce block size.
inline Type::uint32 reduceBlockCount( Type::uint32 count ) {
    return ( count + Reduce::kBlockSize - 1 ) / Reduce::kBlockSize;
}

} // namespace

void DispatcherCUDA::ensureReduceScratch( size_t bytes ) {
    if ( reduce_scratch_bytes_ >= bytes ) return;
    if ( reduce_scratch_ ) cudaFree( reduce_scratch_ );
    cudaMalloc( &reduce_scratch_, bytes );
    reduce_scratch_bytes_ = bytes;
}

template <typename T, typename Acc>
Acc DispatcherCUDA::runReduceSum( const void* base, Type::uint32 count, bool abs2 ) {
    const Type::uint32 num_blocks = reduceBlockCount( count );
    const dim3 block( Reduce::kBlockSize, 1, 1 );
    const dim3 grid( num_blocks, 1, 1 );
    Acc* partials = static_cast<Acc*>( reduce_scratch_ );

    // Pass 1: per-block partials. The DSL source depends on the element type
    // (complex vs real) and the map (|.|^2 vs identity).
    JitRuntime::Key blocks;
    blocks.family = JitRuntime::Family::ReduceBlocks;
    blocks.elem = sizeof( T ) == sizeof( Type::complex ) ? JitRuntime::Elem::Complex : JitRuntime::Elem::Real;
    blocks.map = abs2 ? JitRuntime::ReduceMap::Abs2 : JitRuntime::ReduceMap::Sum;
    blocks.n = int( count );
    JitRuntime::MatrixBindings mb;
    mb.emplace( "data", DSL::SlangBuffer{ base, count } );
    mb.emplace( "partials", DSL::SlangBuffer{ partials, num_blocks } );
    jit_->launch( blocks, mb, 0, grid, block, "reduce", 0, 0 );

    // Pass 2: single block folds the partials in place (out aliases partials,
    // exactly like the retired AOT `reduce_sum_finish`).
    JitRuntime::Key finish;
    finish.family = JitRuntime::Family::ReduceFinish;
    finish.elem = std::is_same_v<Acc, Type::complex> ? JitRuntime::Elem::Complex : JitRuntime::Elem::Real;
    finish.n = int( num_blocks );
    JitRuntime::MatrixBindings fm;
    fm.emplace( "partials", DSL::SlangBuffer{ partials, num_blocks } );
    fm.emplace( "out", DSL::SlangBuffer{ partials, num_blocks } );
    jit_->launch( finish, fm, 0, dim3( 1, 1, 1 ), block, "reduce", 0, 0 );

    Acc result{};
    cudaMemcpy( &result, partials, sizeof( Acc ), cudaMemcpyDeviceToHost );
    return result;
}

template <typename T>
std::pair<Type::real, Type::real> DispatcherCUDA::runReduceExtrema( const void* base, Type::uint32 count ) {
    const Type::uint32 num_blocks = reduceBlockCount( count );
    const dim3 block( Reduce::kBlockSize, 1, 1 );
    const dim3 grid( num_blocks, 1, 1 );
    auto* partials = static_cast<Reduce::MinMax*>( reduce_scratch_ );
    // The {min, max} pair is stored as two consecutive reals per block (the
    // DSL layout), so the buffer is 2 * num_blocks reals wide.
    const Type::uint32 partial_count = num_blocks * 2;

    JitRuntime::Key blocks;
    blocks.family = JitRuntime::Family::ReduceExtremaBlocks;
    blocks.elem = sizeof( T ) == sizeof( Type::complex ) ? JitRuntime::Elem::Complex : JitRuntime::Elem::Real;
    blocks.n = int( count );
    JitRuntime::MatrixBindings mb;
    mb.emplace( "data", DSL::SlangBuffer{ base, count } );
    mb.emplace( "partials", DSL::SlangBuffer{ partials, partial_count } );
    jit_->launch( blocks, mb, 0, grid, block, "extrema", 0, 0 );

    JitRuntime::Key finish;
    finish.family = JitRuntime::Family::ReduceExtremaFinish;
    finish.n = int( num_blocks );
    JitRuntime::MatrixBindings fm;
    fm.emplace( "partials", DSL::SlangBuffer{ partials, partial_count } );
    fm.emplace( "out", DSL::SlangBuffer{ partials, partial_count } );
    jit_->launch( finish, fm, 0, dim3( 1, 1, 1 ), block, "extrema", 0, 0 );

    Reduce::MinMax result{};
    cudaMemcpy( &result, partials, sizeof( Reduce::MinMax ), cudaMemcpyDeviceToHost );
    return { result.lo, result.hi };
}

Type::real DispatcherCUDA::reduceNorm( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset ) {
    if ( count == 0 ) return Type::real( 0 );
    const void* base = static_cast<const char*>( buffer.devicePtr() ) + static_cast<size_t>( offset ) * element_size;
    ensureReduceScratch( reduceBlockCount( count ) * sizeof( Reduce::MinMax ) );
    if ( element_size == sizeof( Type::complex ) )
        return runReduceSum<Type::complex, Type::real>( base, count, true );
    return runReduceSum<Type::real, Type::real>( base, count, true );
}

std::pair<Type::real, Type::real> DispatcherCUDA::reduceExtrema( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset ) {
    if ( count == 0 ) return { std::numeric_limits<Type::real>::max(), std::numeric_limits<Type::real>::lowest() };
    const void* base = static_cast<const char*>( buffer.devicePtr() ) + static_cast<size_t>( offset ) * element_size;
    ensureReduceScratch( reduceBlockCount( count ) * sizeof( Reduce::MinMax ) );
    if ( element_size == sizeof( Type::complex ) )
        return runReduceExtrema<Type::complex>( base, count );
    return runReduceExtrema<Type::real>( base, count );
}

Type::complex DispatcherCUDA::reduceSum( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset ) {
    if ( count == 0 ) return Type::complex( 0, 0 );
    const void* base = static_cast<const char*>( buffer.devicePtr() ) + static_cast<size_t>( offset ) * element_size;
    ensureReduceScratch( reduceBlockCount( count ) * sizeof( Reduce::MinMax ) );
    if ( element_size == sizeof( Type::complex ) )
        return runReduceSum<Type::complex, Type::complex>( base, count, false );
    return Type::complex( runReduceSum<Type::real, Type::real>( base, count, false ), Type::real( 0 ) );
}

// ------------------------------------------------------------------------ //
// ---- Full-grid <-> subgrid halo transfers (subplan 16) ----------------- //
// ------------------------------------------------------------------------ //

void DispatcherCUDA::launchHaloGridTransfer( JitRuntime::Family family, void* full_grid, void* subgrid_ptrs,
                                             size_t element_size, const HaloTransferGeometry& geometry, Type::stream_t stream ) {
    auto [block, grid] = solver_.getLaunchParameters( geometry.full_cols, geometry.full_rows );

    JitRuntime::Key key;
    key.family = family;
    key.elem = element_size == sizeof( Type::complex ) ? JitRuntime::Elem::Complex : JitRuntime::Elem::Real;
    key.grid = geometry; // the matrix's own layout -> baked into the kernel

    JitRuntime::MatrixBindings m;
    m.emplace( "full_grid", DSL::SlangBuffer{ full_grid, size_t( geometry.full_cols ) * geometry.full_rows } );
    m.emplace( "subgrids", DSL::SlangBuffer{ subgrid_ptrs,
                                             size_t( geometry.subgrids_columns ) * geometry.subgrids_rows } );
    jit_->launch( key, m, 0, grid, block,
                  family == JitRuntime::Family::HaloToFull ? "halo_to_full" : "full_to_halo", 0, stream );
}

void DispatcherCUDA::haloToFullGrid( void* full_grid, void* subgrid_ptrs, size_t element_size,
                                     const HaloTransferGeometry& geometry, Type::stream_t stream ) {
    launchHaloGridTransfer( JitRuntime::Family::HaloToFull, full_grid, subgrid_ptrs, element_size, geometry, stream );
}

void DispatcherCUDA::fullGridToHalos( void* full_grid, void* subgrid_ptrs, size_t element_size,
                                      const HaloTransferGeometry& geometry, Type::stream_t stream ) {
    launchHaloGridTransfer( JitRuntime::Family::HaloToSubgrid, full_grid, subgrid_ptrs, element_size, geometry, stream );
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
