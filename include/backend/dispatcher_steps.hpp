#pragma once

// Definitions of the backend-neutral Dispatcher step verbs.
//
// Split out of include/backend/dispatcher.hpp because these bodies need
// solver/solver.hpp, cuda_matrix.cuh and MatrixContainer (thrust, cuda_fp16.h),
// none of which the HOST compiler can parse — and dispatcher.hpp is included by
// source/backend/kernel_runtime.cpp, which cl.exe/g++ compiles. Include this
// header only from nvcc-side translation units: the iterators and
// backend/cuda/dispatcher_cuda.hpp.
//
// Nothing here is CUDA-specific: the bodies only build matrix bindings, derive a
// LaunchShape and call kernels().launch(...). A Vulkan dispatcher inherits them
// unchanged.

#include <utility>
#include <vector>

#include "backend/dispatcher.hpp"
#include "backend/kernel_runtime.hpp"
#include "cuda/typedef.cuh"
#include "cuda/cuda_macro.cuh"
#include "solver/solver.hpp"

namespace PHOENIX {

template <Type::uint32 Index>
void Dispatcher::calculateK( Type::real w, KInput wf_input, KInput rv_input ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = currentHaloFor( system.p.halo_size, Index, "calculateK" );
    const LaunchShape shape = defaultLaunchShape( system.block_size, system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: gp_scalar DSL kernel, compiled once per
    // (stage -> ch/w, feature flags). Matrix bindings follow the AOT io layout.
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t n_pumps = solver_.dev_pump_oscillation.amp.count();
    const size_t n_pulses = solver_.dev_pulse_oscillation.amp.count();
    const size_t n_potentials = solver_.dev_potential_oscillation.amp.count();
    MatrixContainer::Pointers dp = matrix.pointers( subgrid );

    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::Physics;
    key.stage = Index;
    key.ch = int( current_halo );
    key.w = double( w );
    key.tetm = system.use_twin_mode;
    key.reservoir = system.use_reservoir;
    key.pulse = system.use_pulses;
    key.pump = system.use_pumps;
    key.potential = system.use_potentials;
    key.stochastic = system.use_stochastic;

    KernelRuntime::MatrixBindings m;
    m.emplace( "in_wf_plus", select( wf_input, false ).binding( select( wf_input, false ).getDevicePtr( subgrid ), stage_stride ) );
    m.emplace( "in_wf_minus", select( wf_input, true ).binding( select( wf_input, true ).getDevicePtr( subgrid ), stage_stride ) );
    m.emplace( "in_rv_plus", select( rv_input, false ).binding( select( rv_input, false ).getDevicePtr( subgrid ), stage_stride ) );
    m.emplace( "in_rv_minus", select( rv_input, true ).binding( select( rv_input, true ).getDevicePtr( subgrid ), stage_stride ) );
    m.emplace( "out_wf_plus", matrix.k_wavefunction_plus.binding( matrix.k_wavefunction_plus.getDevicePtr( subgrid, Index - 1 ), stage_stride ) );
    m.emplace( "out_wf_minus", matrix.k_wavefunction_minus.binding( matrix.k_wavefunction_minus.getDevicePtr( subgrid, Index - 1 ), stage_stride ) );
    m.emplace( "out_rv_plus", matrix.k_reservoir_plus.binding( matrix.k_reservoir_plus.getDevicePtr( subgrid, Index - 1 ), stage_stride ) );
    m.emplace( "out_rv_minus", matrix.k_reservoir_minus.binding( matrix.k_reservoir_minus.getDevicePtr( subgrid, Index - 1 ), stage_stride ) );
    m.emplace( "pump_plus", matrix.pump_plus.binding( dp.pump_plus, n_pumps * stage_stride ) );
    m.emplace( "pump_minus", matrix.pump_minus.binding( dp.pump_minus, n_pumps * stage_stride ) );
    m.emplace( "pulse_plus", matrix.pulse_plus.binding( dp.pulse_plus, n_pulses * stage_stride ) );
    m.emplace( "pulse_minus", matrix.pulse_minus.binding( dp.pulse_minus, n_pulses * stage_stride ) );
    m.emplace( "potential_plus", matrix.potential_plus.binding( dp.potential_plus, n_potentials * stage_stride ) );
    m.emplace( "potential_minus", matrix.potential_minus.binding( dp.potential_minus, n_potentials * stage_stride ) );
    m.emplace( "pump_amp", DSL::SlangBuffer{ solver_.dev_pump_oscillation.amp.devicePtr(), n_pumps, solver_.dev_pump_oscillation.amp.elemSize() } );
    m.emplace( "pump_amp_next", DSL::SlangBuffer{ solver_.dev_pump_oscillation.amp_next.devicePtr(), n_pumps, solver_.dev_pump_oscillation.amp_next.elemSize() } );
    m.emplace( "pulse_amp", DSL::SlangBuffer{ solver_.dev_pulse_oscillation.amp.devicePtr(), n_pulses, solver_.dev_pulse_oscillation.amp.elemSize() } );
    m.emplace( "pulse_amp_next", DSL::SlangBuffer{ solver_.dev_pulse_oscillation.amp_next.devicePtr(), n_pulses, solver_.dev_pulse_oscillation.amp_next.elemSize() } );
    m.emplace( "potential_amp", DSL::SlangBuffer{ solver_.dev_potential_oscillation.amp.devicePtr(), n_potentials, solver_.dev_potential_oscillation.amp.elemSize() } );
    m.emplace( "potential_amp_next", DSL::SlangBuffer{ solver_.dev_potential_oscillation.amp_next.devicePtr(), n_potentials, solver_.dev_potential_oscillation.amp_next.elemSize() } );
    m.emplace( "random_number", DSL::SlangBuffer{ dp.random_number, system.p.subgrid_N2_with_halo } );

    kernels_->launch( key, m, subgrid, shape, "K", Index, planStream() );
}

// Butcher weight contract (shared with finalSumK/errorK): the pack is a tableau ROW,
// positional from K1. Weight n multiplies K[n+1], i.e. `k[i + n*stage_stride]`, and the
// `k` buffer is bound at stage 0 with `sizeof...(Weights)` stages in view. To apply a
// single weight to a later stage, pad with leading zeros -- `<3, 0.0, 0.0, 1.0>`, not
// `<3, 1.0>`. (The retired AOT `runge_sum_to_input_k1` special-cased a lone weight to
// mean K[Index-1]; that implicit rule is gone, and getting it wrong silently degrades
// the method's order instead of failing loudly.) Zero weights cost nothing: the DSL
// summation emitter skips them at codegen.
template <Type::uint32 Index, Type::real... Weights>
void Dispatcher::intermediateSumK() {
    static_assert( sizeof...( Weights ) <= Index,
                   "Butcher weight pack exceeds the stage index: weight n multiplies K[n+1], so a stage-Index sum has at most Index weights." );
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = currentHaloFor( system.p.halo_size, Index, "intermediateSumK" );
    const LaunchShape shape = defaultLaunchShape( system.block_size, system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: the DSL SumToInput kernel (out = in + dt*sum).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = size_t( sizeof...( Weights ) ) * stage_stride;
    const std::vector<double> weights = { double( Weights )... };
    const bool use_imag = system.imag_time_amplitude != 0.0;
    MatrixContainer::Pointers dp = matrix.pointers( subgrid );

    auto sum = [&]( KernelRuntime::MatrixBindings m, bool use_stoch, bool use_res ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::SumToInput;
        key.stage = Index;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.stochastic = use_stoch;
        key.reservoir = use_res;
        key.weights = weights;
        if ( use_stoch ) {
            m.emplace( "random_number", DSL::SlangBuffer{ dp.random_number, system.p.subgrid_N2_with_halo } );
            m.emplace( "reservoir_plus", matrix.reservoir_plus.binding( matrix.reservoir_plus.getDevicePtr( subgrid ), stage_stride ) );
        }
        kernels_->launch( key, m, subgrid, shape, "Sum for K", Index, planStream() );
    };

    KernelRuntime::MatrixBindings m_plus;
    m_plus.emplace( "in", matrix.wavefunction_plus.binding( matrix.wavefunction_plus.getDevicePtr( subgrid ), stage_stride ) );
    m_plus.emplace( "out", matrix.buffer_wavefunction_plus.binding( matrix.buffer_wavefunction_plus.getDevicePtr( subgrid ), stage_stride ) );
    m_plus.emplace( "k", matrix.k_wavefunction_plus.binding( matrix.k_wavefunction_plus.getDevicePtr( subgrid ), k_count ) );
    sum( std::move( m_plus ), system.use_stochastic, system.use_reservoir );

    if ( system.use_reservoir ) {
        KernelRuntime::MatrixBindings m_rv;
        m_rv.emplace( "in", matrix.reservoir_plus.binding( matrix.reservoir_plus.getDevicePtr( subgrid ), stage_stride ) );
        m_rv.emplace( "out", matrix.buffer_reservoir_plus.binding( matrix.buffer_reservoir_plus.getDevicePtr( subgrid ), stage_stride ) );
        m_rv.emplace( "k", matrix.k_reservoir_plus.binding( matrix.k_reservoir_plus.getDevicePtr( subgrid ), k_count ) );
        sum( std::move( m_rv ), false, true );
    }
    if ( system.use_twin_mode ) {
        KernelRuntime::MatrixBindings m_minus;
        m_minus.emplace( "in", matrix.wavefunction_minus.binding( matrix.wavefunction_minus.getDevicePtr( subgrid ), stage_stride ) );
        m_minus.emplace( "out", matrix.buffer_wavefunction_minus.binding( matrix.buffer_wavefunction_minus.getDevicePtr( subgrid ), stage_stride ) );
        m_minus.emplace( "k", matrix.k_wavefunction_minus.binding( matrix.k_wavefunction_minus.getDevicePtr( subgrid ), k_count ) );
        sum( std::move( m_minus ), system.use_stochastic, system.use_reservoir );
        if ( system.use_reservoir ) {
            KernelRuntime::MatrixBindings m_rv_minus;
            m_rv_minus.emplace( "in", matrix.reservoir_minus.binding( matrix.reservoir_minus.getDevicePtr( subgrid ), stage_stride ) );
            m_rv_minus.emplace( "out", matrix.buffer_reservoir_minus.binding( matrix.buffer_reservoir_minus.getDevicePtr( subgrid ), stage_stride ) );
            m_rv_minus.emplace( "k", matrix.k_reservoir_minus.binding( matrix.k_reservoir_minus.getDevicePtr( subgrid ), k_count ) );
            sum( std::move( m_rv_minus ), false, true );
        }
    }
}

// Same weight contract as intermediateSumK (see the comment there).
template <Type::uint32 Index, Type::real... Weights>
void Dispatcher::finalSumK() {
    static_assert( sizeof...( Weights ) <= Index,
                   "Butcher weight pack exceeds the stage index: weight n multiplies K[n+1], so a stage-Index sum has at most Index weights." );
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = currentHaloFor( system.p.halo_size, Index, "finalSumK" );
    const LaunchShape shape = defaultLaunchShape( system.block_size, system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: the DSL AddToInput kernel (io += dt*sum).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = size_t( sizeof...( Weights ) ) * stage_stride;
    const std::vector<double> weights = { double( Weights )... };
    const bool use_imag = system.imag_time_amplitude != 0.0;
    MatrixContainer::Pointers dp = matrix.pointers( subgrid );

    auto add = [&]( KernelRuntime::MatrixBindings m, bool use_stoch, bool use_res ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::AddToInput;
        key.stage = Index;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.stochastic = use_stoch;
        key.reservoir = use_res;
        key.weights = weights;
        if ( use_stoch ) {
            m.emplace( "random_number", DSL::SlangBuffer{ dp.random_number, system.p.subgrid_N2_with_halo } );
            m.emplace( "reservoir_plus", matrix.reservoir_plus.binding( matrix.reservoir_plus.getDevicePtr( subgrid ), stage_stride ) );
        }
        kernels_->launch( key, m, subgrid, shape, "Sum for K", Index, planStream() );
    };

    KernelRuntime::MatrixBindings m_plus;
    m_plus.emplace( "io", matrix.wavefunction_plus.binding( matrix.wavefunction_plus.getDevicePtr( subgrid ), stage_stride ) );
    m_plus.emplace( "k", matrix.k_wavefunction_plus.binding( matrix.k_wavefunction_plus.getDevicePtr( subgrid ), k_count ) );
    add( std::move( m_plus ), system.use_stochastic, system.use_reservoir );

    if ( system.use_reservoir ) {
        KernelRuntime::MatrixBindings m_rv;
        m_rv.emplace( "io", matrix.reservoir_plus.binding( matrix.reservoir_plus.getDevicePtr( subgrid ), stage_stride ) );
        m_rv.emplace( "k", matrix.k_reservoir_plus.binding( matrix.k_reservoir_plus.getDevicePtr( subgrid ), k_count ) );
        add( std::move( m_rv ), false, true );
    }
    if ( system.use_twin_mode ) {
        KernelRuntime::MatrixBindings m_minus;
        m_minus.emplace( "io", matrix.wavefunction_minus.binding( matrix.wavefunction_minus.getDevicePtr( subgrid ), stage_stride ) );
        m_minus.emplace( "k", matrix.k_wavefunction_minus.binding( matrix.k_wavefunction_minus.getDevicePtr( subgrid ), k_count ) );
        add( std::move( m_minus ), system.use_stochastic, system.use_reservoir );
        if ( system.use_reservoir ) {
            KernelRuntime::MatrixBindings m_rv_minus;
            m_rv_minus.emplace( "io", matrix.reservoir_minus.binding( matrix.reservoir_minus.getDevicePtr( subgrid ), stage_stride ) );
            m_rv_minus.emplace( "k", matrix.k_reservoir_minus.binding( matrix.k_reservoir_minus.getDevicePtr( subgrid ), k_count ) );
            add( std::move( m_rv_minus ), false, true );
        }
    }
}

template <Type::real... Weights>
void Dispatcher::errorK() {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = system.p.halo_size;
    const LaunchShape shape = defaultLaunchShape( system.block_size, system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: the DSL Error kernel (rk_error += |dt*sum|^2).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = size_t( sizeof...( Weights ) ) * stage_stride;
    const std::vector<double> weights = { double( Weights )... };
    const bool use_imag = system.imag_time_amplitude != 0.0;

    auto error = [&]( KernelRuntime::MatrixBindings m, bool reset ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Error;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.reset = reset;
        key.weights = weights;
        kernels_->launch( key, m, subgrid, shape, "Sum for Error", 0, planStream() );
    };

    KernelRuntime::MatrixBindings m_plus;
    m_plus.emplace( "k", matrix.k_wavefunction_plus.binding( matrix.k_wavefunction_plus.getDevicePtr( subgrid ), k_count ) );
    m_plus.emplace( "rk_error", matrix.rk_error.binding( matrix.rk_error.getDevicePtr( subgrid ), stage_stride ) );
    error( std::move( m_plus ), true );

    if ( system.use_twin_mode ) {
        KernelRuntime::MatrixBindings m_minus;
        m_minus.emplace( "k", matrix.k_wavefunction_minus.binding( matrix.k_wavefunction_minus.getDevicePtr( subgrid ), k_count ) );
        m_minus.emplace( "rk_error", matrix.rk_error.binding( matrix.rk_error.getDevicePtr( subgrid ), stage_stride ) );
        error( std::move( m_minus ), false );
    }
}

inline void Dispatcher::synchronizeHalos( StreamHandle stream, void** subgrids, DSL::VectorType elem ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 halo_map_size = Type::uint32( matrix.halo_map_host.size() ) / 6;
    // Nothing to exchange: an iterator with halo_size 0 (SSFM) builds an empty
    // halo map. Returning here is not just an optimization — the halo_sync
    // kernel bakes the map length and the padded subgrid width into its source,
    // so emitting it with a zero-sized map produces `x / 0` and slangc rejects
    // the kernel outright.
    if ( halo_map_size == 0 ) return;

    const Type::uint32 S = system.p.subgrids_columns * system.p.subgrids_rows;
    const LaunchShape shape = defaultLaunchShape( system.block_size, halo_map_size * S );

    // JIT path: the DSL halo_sync kernel, one launch per matrix.
    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::HaloSync;
    key.elem = ( elem == DSL::VectorType::Complex32 || elem == DSL::VectorType::Complex64 ) ? KernelRuntime::Elem::Complex : KernelRuntime::Elem::Real;

    KernelRuntime::MatrixBindings m;
    m.emplace( "subgrids", DSL::SlangBuffer{ subgrids, S } );
    m.emplace( "halo_map", DSL::SlangBuffer{ matrix.halo_map.devicePtr(), matrix.halo_map_host.size() } );
    kernels_->launch( key, m, 0, shape, "Synchronization", 0, stream );
}

inline CUDAMatrix<Type::complex>& Dispatcher::select( KInput in, bool minus ) {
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
