#pragma once

#include "backend/dispatcher.hpp"
#include "cuda/typedef.cuh"
#include "cuda/cuda_macro.cuh"
#include "cuda/dispatch.cuh"
#include "kernel/kernel_reduce.cuh"
#include "solver/solver.hpp"
#include "kernel/kernel_compute.cuh"
#include "kernel/kernel_summation.cuh"
#include "kernel/kernel_halo.cuh"
#include "misc/bench_sink.hpp"

#include <string>
#include <utility>

namespace PHOENIX {

// Selects the input matrix set for the calculateK step (current state vs the
// buffer state, wavefunction vs reservoir) without the old token-pasting macro.
enum class KInput : int { Wavefunction, BufferWavefunction, Reservoir, BufferReservoir };

// CUDA execution-plan dispatcher (I-4/I-6). Owns the CUDA-graph state that used
// to live on Solver; the RK step verbs are templated so the Butcher weights stay
// compile-time arguments. The subgrid loop runs inside the recorded plan.
class DispatcherCUDA final : public Dispatcher {
   public:
    explicit DispatcherCUDA( Solver& solver );
    ~DispatcherCUDA() override;

    DispatcherCUDA( const DispatcherCUDA& ) = delete;
    DispatcherCUDA& operator=( const DispatcherCUDA& ) = delete;

    // Dispatcher plan verbs.
    void solverSequence( bool with_graph, const SequenceContent& content ) override;
    void invalidate() override;

    // Create a CUDA Buffer (I-5): device allocation + on-demand host side,
    // get()/set() per the H6 persistence flags.
    std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) override;

    // Create the cuFFT backend of the device-FFT abstraction (D-32).
    std::unique_ptr<Compute::Device::FFT> getFFT() override;

    // Create the CUDA RNG backend of the device-RNG abstraction (D-15); engine
    // selection follows system.rng_engine (philox default, curand opt-in).
    std::unique_ptr<Compute::Device::RNG> getRNG() override;

    // Reduction verbs (I-5 / D-33): two-pass block reduction over the buffer's
    // device side (see kernel_reduce.cuh). Element type selected by
    // `element_size` (Type::real vs Type::complex). Implemented in dispatcher.cu.
    Type::real reduceNorm( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset = 0 ) override;
    std::pair<Type::real, Type::real> reduceExtrema( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset = 0 ) override;
    Type::complex reduceSum( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset = 0 ) override;

    // RK step verbs, called from the solverSequence content. Index carries the
    // stage number, Weights... the compile-time Butcher weights.
    template <Type::uint32 Index>
    void calculateK( Type::real w, KInput wf_input, KInput rv_input );

    template <Type::uint32 Index, Type::real... Weights>
    void intermediateSumK();

    template <Type::uint32 Index, Type::real... Weights>
    void finalSumK();

    template <Type::real... Weights>
    void errorK();

    // Standalone halo synchronization on an explicit stream (also used during
    // initialization, outside any recorded plan).
    template <typename T>
    void synchronizeHalos( Type::stream_t stream, T** subgrids );

   private:
    Solver& solver_;

    // CUDA-graph state (moved from Solver, I-4).
    bool             graph_created_ = false;
    cudaGraph_t      graph_         = nullptr;
    cudaGraphExec_t  instance_      = nullptr;
    cudaStream_t     stream_        = nullptr;
    cudaGraphNode_t* nodes_         = nullptr;
    size_t           num_nodes_     = 0;

    // Per-subgrid context, valid only while the sequence content runs.
    Type::uint32             current_subgrid_ = 0;
    Solver::KernelArguments* current_args_    = nullptr;

    void teardown();

    // Reusable device scratch for reduction partials (one Dispatcher per solver
    // thread; reductions are host-serialized). Grown on demand, freed in
    // teardown(). Sizing uses the widest partial type (MinMax == 2 reals).
    void*  reduce_scratch_       = nullptr;
    size_t reduce_scratch_bytes_ = 0;
    void   ensureReduceScratch( size_t bytes );

    // Two-kernel reduction plumbing shared by the reduction verbs.
    template <typename T, typename Acc, typename Map>
    Acc runReduceSum( const void* base, Type::uint32 count );
    template <typename T>
    std::pair<Type::real, Type::real> runReduceExtrema( const void* base, Type::uint32 count );

    CUDAMatrix<Type::complex>& select( KInput in, bool minus );

    // Benchmarking-aware kernel launch: wraps the launch in the thread-local
    // Bench sink when active, launches directly otherwise. Benchmark names are
    // built as prefix + label_index (prefix only when label_index is 0).
    template <typename Kernel, typename... Args>
    void launch( Kernel kernel, const char* prefix, Type::uint32 label_index, dim3 grid, dim3 block, Type::stream_t stream, Args&&... args );

    // Launches one summation kernel for a single matrix pair.
    template <bool use_imag, bool use_stoch, bool use_res, Type::uint32 Index, Type::real... Weights>
    void sumToInput( dim3 grid, dim3 block, Type::uint32 current_halo, Type::complex* in, Type::complex* out, Type::complex* k_vec );

    template <bool use_imag, bool use_stoch, bool use_res, Type::uint32 Index, Type::real... Weights>
    void addToInput( dim3 grid, dim3 block, Type::uint32 current_halo, Type::complex* in_out, Type::complex* k_vec );

    template <bool use_imag, bool reset, Type::real... Weights>
    void sumToError( dim3 grid, dim3 block, Type::uint32 current_halo, Type::complex* k_vec );
};

// ------------------------------------------------------------------------ //
// ---- Templated step verbs (defined here; weights are template args) ---- //
// ------------------------------------------------------------------------ //

template <Type::uint32 Index>
void DispatcherCUDA::calculateK( Type::real w, KInput wf_input, KInput rv_input ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = system.p.halo_size - Index;
    auto [block, grid] = solver_.getLaunchParameters( system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    Solver::InputOutput io{
        select( wf_input, false ).getDevicePtr( subgrid ),
        select( wf_input, true ).getDevicePtr( subgrid ),
        select( rv_input, false ).getDevicePtr( subgrid ),
        select( rv_input, true ).getDevicePtr( subgrid ),
        matrix.k_wavefunction_plus.getDevicePtr( subgrid, Index - 1 ),
        matrix.k_wavefunction_minus.getDevicePtr( subgrid, Index - 1 ),
        matrix.k_reservoir_plus.getDevicePtr( subgrid, Index - 1 ),
        matrix.k_reservoir_minus.getDevicePtr( subgrid, Index - 1 ),
    };

    PHOENIX::Dispatch::dispatch(
        [&]( auto tetm_t, auto res_t, auto pulse_t, auto pump_t, auto pot_t, auto stoch_t ) {
            constexpr bool use_tetm       = decltype( tetm_t )::value;
            constexpr bool use_reservoir  = decltype( res_t )::value;
            constexpr bool use_pulse      = decltype( pulse_t )::value;
            constexpr bool use_pump       = decltype( pump_t )::value;
            constexpr bool use_potential  = decltype( pot_t )::value;
            constexpr bool use_stochastic = decltype( stoch_t )::value;
            launch( PHOENIX::Kernel::Compute::gp_scalar<use_tetm, use_reservoir, use_pulse, use_pump, use_potential, use_stochastic>,
                    "K", Index, grid, block, stream_, w, current_halo, *current_args_, io );
        },
        system.use_twin_mode, system.use_reservoir, system.use_pulses, system.use_pumps, system.use_potentials, system.use_stochastic );
}

template <Type::uint32 Index, Type::real... Weights>
void DispatcherCUDA::intermediateSumK() {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = system.p.halo_size - Index;
    auto [block, grid] = solver_.getLaunchParameters( system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    PHOENIX::Dispatch::dispatch(
        [&]( auto imag_t, auto stoch_t, auto res_t ) {
            constexpr bool use_imag  = decltype( imag_t )::value;
            constexpr bool use_stoch = decltype( stoch_t )::value;
            constexpr bool use_res   = decltype( res_t )::value;

            sumToInput<use_imag, use_stoch, use_res, Index, Weights...>( grid, block, current_halo,
                matrix.wavefunction_plus.getDevicePtr( subgrid ), matrix.buffer_wavefunction_plus.getDevicePtr( subgrid ), matrix.k_wavefunction_plus.getDevicePtr( subgrid ) );
            if constexpr ( use_res )
                sumToInput<use_imag, false, true, Index, Weights...>( grid, block, current_halo,
                    matrix.reservoir_plus.getDevicePtr( subgrid ), matrix.buffer_reservoir_plus.getDevicePtr( subgrid ), matrix.k_reservoir_plus.getDevicePtr( subgrid ) );
            if ( system.use_twin_mode ) {
                sumToInput<use_imag, use_stoch, use_res, Index, Weights...>( grid, block, current_halo,
                    matrix.wavefunction_minus.getDevicePtr( subgrid ), matrix.buffer_wavefunction_minus.getDevicePtr( subgrid ), matrix.k_wavefunction_minus.getDevicePtr( subgrid ) );
                if constexpr ( use_res )
                    sumToInput<use_imag, false, true, Index, Weights...>( grid, block, current_halo,
                        matrix.reservoir_minus.getDevicePtr( subgrid ), matrix.buffer_reservoir_minus.getDevicePtr( subgrid ), matrix.k_reservoir_minus.getDevicePtr( subgrid ) );
            }
        },
        system.imag_time_amplitude != 0.0, system.use_stochastic, system.use_reservoir );
}

template <Type::uint32 Index, Type::real... Weights>
void DispatcherCUDA::finalSumK() {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = system.p.halo_size - Index;
    auto [block, grid] = solver_.getLaunchParameters( system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    PHOENIX::Dispatch::dispatch(
        [&]( auto imag_t, auto stoch_t, auto res_t ) {
            constexpr bool use_imag  = decltype( imag_t )::value;
            constexpr bool use_stoch = decltype( stoch_t )::value;
            constexpr bool use_res   = decltype( res_t )::value;

            addToInput<use_imag, use_stoch, use_res, Index, Weights...>( grid, block, current_halo,
                matrix.wavefunction_plus.getDevicePtr( subgrid ), matrix.k_wavefunction_plus.getDevicePtr( subgrid ) );
            if constexpr ( use_res )
                addToInput<use_imag, false, true, Index, Weights...>( grid, block, current_halo,
                    matrix.reservoir_plus.getDevicePtr( subgrid ), matrix.k_reservoir_plus.getDevicePtr( subgrid ) );
            if ( system.use_twin_mode ) {
                addToInput<use_imag, use_stoch, use_res, Index, Weights...>( grid, block, current_halo,
                    matrix.wavefunction_minus.getDevicePtr( subgrid ), matrix.k_wavefunction_minus.getDevicePtr( subgrid ) );
                if constexpr ( use_res )
                    addToInput<use_imag, false, true, Index, Weights...>( grid, block, current_halo,
                        matrix.reservoir_minus.getDevicePtr( subgrid ), matrix.k_reservoir_minus.getDevicePtr( subgrid ) );
            }
        },
        system.imag_time_amplitude != 0.0, system.use_stochastic, system.use_reservoir );
}

template <Type::real... Weights>
void DispatcherCUDA::errorK() {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = system.p.halo_size;
    auto [block, grid] = solver_.getLaunchParameters( system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    PHOENIX::Dispatch::dispatch(
        [&]( auto imag_t ) {
            constexpr bool use_imag = decltype( imag_t )::value;
            sumToError<use_imag, true, Weights...>( grid, block, current_halo, matrix.k_wavefunction_plus.getDevicePtr( subgrid ) );
            if ( system.use_twin_mode )
                sumToError<use_imag, false, Weights...>( grid, block, current_halo, matrix.k_wavefunction_minus.getDevicePtr( subgrid ) );
        },
        system.imag_time_amplitude != 0.0 );
}

template <typename T>
void DispatcherCUDA::synchronizeHalos( Type::stream_t stream, T** subgrids ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 halo_map_size = matrix.halo_map.size() / 6;
    auto [block, grid] = solver_.getLaunchParameters( halo_map_size * system.p.subgrids_columns * system.p.subgrids_rows );

    launch( Kernel::Halo::synchronize_halos<T>, "Synchronization", 0, grid, block, stream,
            system.p.subgrids_columns, system.p.subgrids_rows, system.p.subgrid_N_c, system.p.subgrid_N_r,
            system.p.halo_size, halo_map_size, system.p.periodic_boundary_x, system.p.periodic_boundary_y,
            GET_RAW_PTR( matrix.halo_map ), subgrids );
}

// ------------------------------------------------------------------------ //
// ---- Launchers --------------------------------------------------------- //
// ------------------------------------------------------------------------ //

template <typename Kernel, typename... Args>
void DispatcherCUDA::launch( Kernel kernel, const char* prefix, Type::uint32 label_index, dim3 grid, dim3 block, Type::stream_t stream, Args&&... args ) {
    if ( PHOENIX::Bench::active() ) {
        std::string name( prefix );
        if ( label_index )
            name += std::to_string( label_index );
        PHOENIX::Bench::current()->begin( name );
        kernel<<<grid, block, 0, stream>>>( 0, std::forward<Args>( args )... );
        PHOENIX::Bench::current()->end();
    } else {
        kernel<<<grid, block, 0, stream>>>( 0, std::forward<Args>( args )... );
    }
}

template <bool use_imag, bool use_stoch, bool use_res, Type::uint32 Index, Type::real... Weights>
void DispatcherCUDA::sumToInput( dim3 grid, dim3 block, Type::uint32 current_halo, Type::complex* in, Type::complex* out, Type::complex* k_vec ) {
    launch( Kernel::Summation::runge_sum_to_input_k<Type::complex, use_imag, use_stoch, use_res, Index, Weights...>,
            "Sum for K", Index, grid, block, stream_, current_halo, *current_args_, in, out, k_vec );
}

template <bool use_imag, bool use_stoch, bool use_res, Type::uint32 Index, Type::real... Weights>
void DispatcherCUDA::addToInput( dim3 grid, dim3 block, Type::uint32 current_halo, Type::complex* in_out, Type::complex* k_vec ) {
    launch( Kernel::Summation::runge_add_to_input_k<Type::complex, use_imag, use_stoch, use_res, Index, Weights...>,
            "Sum for K", Index, grid, block, stream_, current_halo, *current_args_, in_out, k_vec );
}

template <bool use_imag, bool reset, Type::real... Weights>
void DispatcherCUDA::sumToError( dim3 grid, dim3 block, Type::uint32 current_halo, Type::complex* k_vec ) {
    launch( Kernel::Summation::runge_sum_to_error<Type::complex, use_imag, reset, Weights...>,
            "Sum for Error", 0, grid, block, stream_, current_halo, *current_args_, k_vec );
}

} // namespace PHOENIX
