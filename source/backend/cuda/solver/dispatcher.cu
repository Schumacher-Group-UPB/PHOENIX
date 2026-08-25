#include "backend/cuda/dispatcher_cuda.hpp"
#include "backend/cuda/autotuner_cuda.hpp"
#include "backend/cuda/buffer_cuda.hpp"
#include "backend/cuda/fft_cuda.hpp"
#include "backend/cuda/rng_cuda.hpp"
#include "backend/cuda/kernel_runtime_cuda.hpp"

#include <cuda_fp16.h>

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "misc/commandline_io.hpp"

namespace PHOENIX {

DispatcherCUDA::DispatcherCUDA( Solver& solver ) : Dispatcher( solver ) {
    kernels_ = std::make_unique<KernelRuntimeCUDA>( solver, *this );
}

DispatcherCUDA::~DispatcherCUDA() {
    teardownPlan();
}

// ------------------------------------------------------------------------ //
// ---- Plan primitives: the CUDA-graph half of Dispatcher::solverSequence - //
// ------------------------------------------------------------------------ //

void DispatcherCUDA::beginPlanRecord() {
    cudaStreamCreate( &stream_ );
    kernels_->beginCapture();
    cudaStreamBeginCapture( stream_, cudaStreamCaptureModeGlobal );
    std::cout << PHOENIX::CLIO::prettyPrint( "Capturing CUDA Graph", PHOENIX::CLIO::Control::Secondary | PHOENIX::CLIO::Control::Info ) << std::endl;
}

void DispatcherCUDA::endPlanRecord() {
    cudaStreamEndCapture( stream_, &graph_ );
    kernels_->endCapture();
    cudaGraphInstantiate( &instance_, graph_, NULL, NULL, 0 );
    graph_created_ = true;
    solver_.parameters_are_dirty.store( false );
    cudaGraphGetNodes( graph_, nullptr, &num_nodes_ );
    delete[] nodes_;
    nodes_ = new cudaGraphNode_t[num_nodes_];
    cudaGraphGetNodes( graph_, nodes_, &num_nodes_ );
    std::cout << PHOENIX::CLIO::prettyPrint( "CUDA Graph created with " + std::to_string( num_nodes_ ) + " nodes", PHOENIX::CLIO::Control::Secondary | PHOENIX::CLIO::Control::Info ) << std::endl;
}

void DispatcherCUDA::replayPlan() {
    cudaGraphLaunch( instance_, stream_ );
}

void DispatcherCUDA::invalidate() {
    solver_.parameters_are_dirty.store( true );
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

// ------------------------------------------------------------------------ //
// ---- Reduction verbs --------------------------------------------------- //
// ------------------------------------------------------------------------ //
// Deterministic two-pass block reduction (DSL kernels): pass 1 writes one
// partial per block, pass 2 (single block) reduces the partials, then the
// result is copied back. Launches on the default stream (0), exactly like the
// Thrust reductions they replace — legacy-stream ordering keeps them
// ordered with the recorded-plan stream without extra synchronization.
//
// The kernel-family / launch-shape / partial-count selection is backend-neutral
// and lives in Reduce::makePlan (include/backend/reduce_plan.hpp); what remains
// here is the CUDA launch pair and the typed device -> host readback.

namespace {

// The real component type of a device element C++ type (the partial readback
// type for the abs2/extrema reductions): complex<T> -> T, plain reals -> T.
template <typename T>
struct ReduceRealOf {
    using type = T;
};
template <typename R>
struct ReduceRealOf<thrust::complex<R>> {
    using type = R;
};

} // namespace

void DispatcherCUDA::ensureReduceScratch( size_t bytes ) {
    if ( reduce_scratch_bytes_ >= bytes ) return;
    if ( reduce_scratch_ ) cudaFree( reduce_scratch_ );
    cudaMalloc( &reduce_scratch_, bytes );
    reduce_scratch_bytes_ = bytes;
}

template <typename T, typename Acc>
Acc DispatcherCUDA::runReduceSum( const Reduce::Plan& plan, const void* base, Type::uint32 count ) {
    Acc* partials = static_cast<Acc*>( reduce_scratch_ );

    // Pass 1: per-block partials. The DSL source depends on the element type
    // (complex vs real) and the map (|.|^2 vs identity).
    KernelRuntime::MatrixBindings mb;
    mb.emplace( "data", DSL::SlangBuffer{ base, count } );
    mb.emplace( "partials", DSL::SlangBuffer{ partials, plan.num_blocks } );
    kernels_->launch( plan.blocks, mb, 0, plan.pass1, "reduce", 0, 0 );

    // Pass 2: single block folds the partials in place (out aliases partials,
    // exactly like the retired AOT `reduce_sum_finish`).
    KernelRuntime::MatrixBindings fm;
    fm.emplace( "partials", DSL::SlangBuffer{ partials, plan.num_blocks } );
    fm.emplace( "out", DSL::SlangBuffer{ partials, plan.num_blocks } );
    kernels_->launch( plan.finish, fm, 0, plan.pass2, "reduce", 0, 0 );

    // Read back at the DEVICE precision: complex sums read the device complex
    // type; the abs2 (and real-sum) partials are reals of the device precision.
    if constexpr ( std::is_same_v<Acc, Type::complex> ) {
        T result{};
        cudaMemcpy( &result, partials, sizeof( T ), cudaMemcpyDeviceToHost );
        return Acc( result.real(), result.imag() );
    } else {
        using RealT = typename ReduceRealOf<T>::type;
        RealT result{};
        cudaMemcpy( &result, partials, sizeof( RealT ), cudaMemcpyDeviceToHost );
        if constexpr ( std::is_same_v<RealT, __half> )
            return static_cast<Type::real>( __half2float( result ) );
        else
            return static_cast<Type::real>( result );
    }
}

template <typename T>
std::pair<Type::real, Type::real> DispatcherCUDA::runReduceExtrema( const Reduce::Plan& plan, const void* base, Type::uint32 count ) {
    auto* partials = static_cast<Reduce::MinMax*>( reduce_scratch_ );
    // The {min, max} pair is stored as two consecutive reals per block (the
    // DSL layout), so the buffer is 2 * num_blocks reals wide.
    KernelRuntime::MatrixBindings mb;
    mb.emplace( "data", DSL::SlangBuffer{ base, count } );
    mb.emplace( "partials", DSL::SlangBuffer{ partials, plan.partial_count } );
    kernels_->launch( plan.blocks, mb, 0, plan.pass1, "extrema", 0, 0 );

    KernelRuntime::MatrixBindings fm;
    fm.emplace( "partials", DSL::SlangBuffer{ partials, plan.partial_count } );
    fm.emplace( "out", DSL::SlangBuffer{ partials, plan.partial_count } );
    kernels_->launch( plan.finish, fm, 0, plan.pass2, "extrema", 0, 0 );

    // Read the {lo, hi} pair at the device real precision.
    using RealT = typename ReduceRealOf<T>::type;
    RealT lo{};
    RealT hi{};
    cudaMemcpy( &lo, partials, sizeof( RealT ), cudaMemcpyDeviceToHost );
    cudaMemcpy( &hi, reinterpret_cast<unsigned char*>( partials ) + sizeof( RealT ), sizeof( RealT ), cudaMemcpyDeviceToHost );
    if constexpr ( std::is_same_v<RealT, __half> )
        return { static_cast<Type::real>( __half2float( lo ) ), static_cast<Type::real>( __half2float( hi ) ) };
    else
        return { static_cast<Type::real>( lo ), static_cast<Type::real>( hi ) };
}

Type::real DispatcherCUDA::reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset ) {
    if ( count == 0 ) return Type::real( 0 );
    const size_t element_size = DSL::vectorTypeSize( elem );
    const void* base = static_cast<const char*>( buffer.devicePtr() ) + static_cast<size_t>( offset ) * element_size;
    ensureReduceScratch( Reduce::scratchBytes( count ) );
    const Reduce::Plan plan = Reduce::makePlan( elem, count, Reduce::Kind::Norm );
    switch ( elem ) {
        case DSL::VectorType::Complex64: return runReduceSum<thrust::complex<double>, Type::real>( plan, base, count );
        case DSL::VectorType::Complex32: return runReduceSum<thrust::complex<float>, Type::real>( plan, base, count );
        case DSL::VectorType::Float64:   return runReduceSum<double, Type::real>( plan, base, count );
        case DSL::VectorType::Float32:   return runReduceSum<float, Type::real>( plan, base, count );
        case DSL::VectorType::Float16:   return runReduceSum<__half, Type::real>( plan, base, count );
        default: throw std::runtime_error( "DispatcherCUDA::reduceNorm: unsupported device element type "
                                           + std::string( DSL::vectorTypeName( elem ) ) );
    }
}

std::pair<Type::real, Type::real> DispatcherCUDA::reduceExtrema( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset ) {
    if ( count == 0 ) return { std::numeric_limits<Type::real>::max(), std::numeric_limits<Type::real>::lowest() };
    const size_t element_size = DSL::vectorTypeSize( elem );
    const void* base = static_cast<const char*>( buffer.devicePtr() ) + static_cast<size_t>( offset ) * element_size;
    ensureReduceScratch( Reduce::scratchBytes( count ) );
    const Reduce::Plan plan = Reduce::makePlan( elem, count, Reduce::Kind::Extrema );
    switch ( elem ) {
        case DSL::VectorType::Complex64: return runReduceExtrema<thrust::complex<double>>( plan, base, count );
        case DSL::VectorType::Complex32: return runReduceExtrema<thrust::complex<float>>( plan, base, count );
        case DSL::VectorType::Float64:   return runReduceExtrema<double>( plan, base, count );
        case DSL::VectorType::Float32:   return runReduceExtrema<float>( plan, base, count );
        case DSL::VectorType::Float16:   return runReduceExtrema<__half>( plan, base, count );
        default: throw std::runtime_error( "DispatcherCUDA::reduceExtrema: unsupported device element type "
                                           + std::string( DSL::vectorTypeName( elem ) ) );
    }
}

Type::complex DispatcherCUDA::reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset ) {
    if ( count == 0 ) return Type::complex( 0, 0 );
    const size_t element_size = DSL::vectorTypeSize( elem );
    const void* base = static_cast<const char*>( buffer.devicePtr() ) + static_cast<size_t>( offset ) * element_size;
    ensureReduceScratch( Reduce::scratchBytes( count ) );
    const Reduce::Plan plan = Reduce::makePlan( elem, count, Reduce::Kind::Sum );
    switch ( elem ) {
        case DSL::VectorType::Complex64: return runReduceSum<thrust::complex<double>, Type::complex>( plan, base, count );
        case DSL::VectorType::Complex32: return runReduceSum<thrust::complex<float>, Type::complex>( plan, base, count );
        case DSL::VectorType::Float64:   return Type::complex( runReduceSum<double, Type::real>( plan, base, count ), Type::real( 0 ) );
        case DSL::VectorType::Float32:   return Type::complex( runReduceSum<float, Type::real>( plan, base, count ), Type::real( 0 ) );
        case DSL::VectorType::Float16:   return Type::complex( runReduceSum<__half, Type::real>( plan, base, count ), Type::real( 0 ) );
        default: throw std::runtime_error( "DispatcherCUDA::reduceSum: unsupported device element type "
                                           + std::string( DSL::vectorTypeName( elem ) ) );
    }
}

// ------------------------------------------------------------------------ //
// ---- Full-grid <-> subgrid halo transfers ------------------------------ //
// ------------------------------------------------------------------------ //

void DispatcherCUDA::launchHaloGridTransfer( KernelRuntime::Family family, void* full_grid, void* subgrid_ptrs,
                                             DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream ) {
    auto [block, grid] = solver_.getLaunchParameters( geometry.full_cols, geometry.full_rows );

    KernelRuntime::Key key;
    key.family = family;
    key.elem = Reduce::elemFamily( elem );
    key.grid = geometry; // the matrix's own layout -> baked into the kernel

    KernelRuntime::MatrixBindings m;
    m.emplace( "full_grid", DSL::SlangBuffer{ full_grid, size_t( geometry.full_cols ) * geometry.full_rows } );
    m.emplace( "subgrids", DSL::SlangBuffer{ subgrid_ptrs,
                                             size_t( geometry.subgrids_columns ) * geometry.subgrids_rows } );
    kernels_->launch( key, m, 0, toShape( grid, block ),
                      family == KernelRuntime::Family::HaloToFull ? "halo_to_full" : "full_to_halo", 0, stream );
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
    kernels_->invalidate();
}

} // namespace PHOENIX
