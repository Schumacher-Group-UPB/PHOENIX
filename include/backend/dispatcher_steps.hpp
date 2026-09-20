#pragma once

// Definitions of the backend-neutral Dispatcher step verbs.
//
// Split out of include/backend/dispatcher.hpp because these bodies need
// solver/solver.hpp, solver/device_matrix.hpp and MatrixContainer. Both are
// host-compiler safe now (nothing in them pulls a CUDA or Vulkan header), so
// this header compiles everywhere; it is included by the iterators under
// source/solver/iterator/ and by backend/cuda/dispatcher_cuda.hpp.
//
// Nothing here is CUDA-specific: the bodies only build matrix bindings, derive a
// LaunchShape and call kernels().launch(...). A Vulkan dispatcher inherits them
// unchanged.

#include <utility>
#include <vector>

#include "backend/dispatcher.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/state_bindings.hpp"
#include "core/types.hpp"
#include "dsl/summation_emitter.hpp"
#include "solver/solver.hpp"
#include "solver/subgrid_geometry.hpp"

namespace PHOENIX {

// Launch shape for the summation families. They process
// kSummationElementsPerThread elements per thread (the vectorized skeleton
// prologue is in effect), so the launch covers ceil(domain/ept) threads. The
// physics kernel is one element per thread and keeps defaultLaunchShape.
inline LaunchShape summationLaunchShape( Type::uint32 block_size, Type::uint32 N_c, Type::uint32 N_r, Type::uint32 ch ) {
    const Type::uint32 domain = ( N_c + 2 * ch ) * ( N_r + 2 * ch );
    const Type::uint32 ept = Type::uint32( DSL::kSummationElementsPerThread );
    return defaultLaunchShape( block_size, ( domain + ept - 1 ) / ept );
}

// Bind the bare (non-accessor) envelope / temporal-amplitude / noise matrices a
// physics or SSFM kernel references by name. Both the GP-scalar (no suffix) and
// GP-TE/TM (plus/minus) spellings are supplied; a kernel declares only the ones
// it uses, so the extras are inert. Shared by the RK step verb and the SSFM
// iterator (subplan 06).
inline void bindEnvelopeInputs( KernelRuntime::MatrixBindings& m, Solver& solver,
                                MatrixContainer& matrix, const MatrixContainer::Pointers& dp,
                                size_t stage_stride, void* random_number, size_t random_count ) {
    // Spatial envelope matrices keep the GP spellings (the built-in kernels
    // reference them by name). Their group counts are the declared temporal
    // slot counts (C1 subplan 08).
    const size_t n_pumps = solver.temporalAmplitudeCount( "pump" );
    const size_t n_pulses = solver.temporalAmplitudeCount( "pulse" );
    const size_t n_potentials = solver.temporalAmplitudeCount( "potential" );
    m.emplace( "pump", matrix.pump_plus.binding( dp.pump_plus, n_pumps * stage_stride ) );
    m.emplace( "pump_plus", matrix.pump_plus.binding( dp.pump_plus, n_pumps * stage_stride ) );
    m.emplace( "pump_minus", matrix.pump_minus.binding( dp.pump_minus, n_pumps * stage_stride ) );
    m.emplace( "pulse", matrix.pulse_plus.binding( dp.pulse_plus, n_pulses * stage_stride ) );
    m.emplace( "pulse_plus", matrix.pulse_plus.binding( dp.pulse_plus, n_pulses * stage_stride ) );
    m.emplace( "pulse_minus", matrix.pulse_minus.binding( dp.pulse_minus, n_pulses * stage_stride ) );
    m.emplace( "potential", matrix.potential_plus.binding( dp.potential_plus, n_potentials * stage_stride ) );
    m.emplace( "potential_plus", matrix.potential_plus.binding( dp.potential_plus, n_potentials * stage_stride ) );
    m.emplace( "potential_minus", matrix.potential_minus.binding( dp.potential_minus, n_potentials * stage_stride ) );
    // C1 subplan 08: every declared temporal slot binds its amplitude vectors as
    // `<slot>_amp` / `<slot>_amp_next`. The built-in slot names reproduce the
    // historical pump_amp/pulse_amp/potential_amp bindings, so the emitted GP
    // kernels are unchanged; an arbitrary temporal slot gets its own binding.
    for ( auto& ta : solver.dev_temporal_amplitudes ) {
        m.emplace( ta.slot + "_amp", DSL::SlangBuffer{ ta.amp.devicePtr(), ta.amp.count(), ta.amp.elemSize() } );
        m.emplace( ta.slot + "_amp_next", DSL::SlangBuffer{ ta.amp_next.devicePtr(), ta.amp_next.count(), ta.amp_next.elemSize() } );
    }
    // C1 subplan 07: the regen noise matrix is `dW` (renamed from the retired
    // hard-coded `random_number`); the SSFM independent kernel and the GP
    // summation hook both read it.
    m.emplace( "dW", DSL::SlangBuffer{ random_number, random_count } );
}

// Bind the extra matrices a summation hook reads: the regenerated noise (`dW`)
// and every declared state component accessed through `in(<name>)`. Supplied as
// a superset (a kernel declares only what its selected hook statements
// reference), so the unused extras are inert. Driven by the declared state list
// (subplan 11), so a hook may read any component generically.
inline void bindSummationHookInputs( KernelRuntime::MatrixBindings& m, Solver& solver,
                                     MatrixContainer& matrix, const MatrixContainer::Pointers& dp,
                                     Type::uint32 subgrid, size_t stage_stride, size_t dW_count ) {
    const auto& system = solver.system;
    if ( system.use_stochastic )
        m.emplace( "dW", DSL::SlangBuffer{ dp.random_number, dW_count } );
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        DeviceMatrix<Type::complex>& cur = *c.current;
        m.emplace( StateBindings::in( c.name ), cur.binding( cur.getDevicePtr( subgrid ), stage_stride ) );
    }
}

template <Type::uint32 Index>
void Dispatcher::calculateK( Type::real w, BufferRole input_role ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = currentHaloFor( system.p.halo_size, Index, "calculateK" );
    const LaunchShape shape = defaultLaunchShape( system.block_size, system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: gp_scalar DSL kernel, compiled once per
    // (stage -> ch/w, feature flags). Matrix bindings follow the AOT io layout.
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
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
    key.components = int( matrix.declaredStateComponents().size() );

    KernelRuntime::MatrixBindings m;
    // State accessors: `in(<component>)` -> current/buffer per the requested
    // role, `out(<component>)` -> the k-stage. Driven by the declared state
    // component list, not by literal GP names (subplan 11 / D-C1-26). Every
    // DECLARED slot is bound — a gated-off component (e.g. the reservoir with
    // its guard inactive) has no storage, but the kernel still declares its
    // accessor, so a null placeholder satisfies the argument list; the guard's
    // `#if` removes every use.
    for ( const std::string& n : matrix.declaredStateComponents() ) {
        const MatrixContainer::StateComponent* c = matrix.component( n );
        if ( c ) {
            DeviceMatrix<Type::complex>& cur = c->matrixFor( input_role );
            m.emplace( StateBindings::in( n ), cur.binding( cur.getDevicePtr( subgrid ), stage_stride ) );
            DeviceMatrix<Type::complex>& k = *c->kstage;
            m.emplace( StateBindings::out( n ), k.binding( k.getDevicePtr( subgrid, Index - 1 ), stage_stride ) );
        } else {
            m.emplace( StateBindings::in( n ), DSL::SlangBuffer{ nullptr, stage_stride } );
            m.emplace( StateBindings::out( n ), DSL::SlangBuffer{ nullptr, stage_stride } );
        }
    }
    // Bare input/auxiliary matrices referenced by name in the body.
    bindEnvelopeInputs( m, solver_, matrix, dp, stage_stride,
                        dp.random_number, system.p.subgrid_N2_with_halo );

    kernels_->launch( key, m, subgrid, shape, "K", Index, planStream() );
}

// Butcher weight contract (shared with finalSumK/errorK): the weights vector is a
// tableau ROW, positional from K1. Weight n multiplies K[n+1], i.e.
// `k[i + n*stage_stride]`, and the `k` buffer is bound at stage 0 with
// `weights.size()` stages in view. To apply a single weight to a later stage, pad
// with leading zeros -- {0.0, 0.0, 1.0}, not {1.0}. (The retired AOT
// `runge_sum_to_input_k1` special-cased a lone weight to mean K[Index-1]; that
// implicit rule is gone, and getting it wrong silently degrades the method's
// order instead of failing loudly.) Zero weights cost nothing: the DSL
// summation emitter skips them at codegen.
template <Type::uint32 Index>
void Dispatcher::intermediateSumK( const std::vector<double>& weights ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = currentHaloFor( system.p.halo_size, Index, "intermediateSumK" );
    const LaunchShape shape = summationLaunchShape( system.block_size, system.p.subgrid_N_c, system.p.subgrid_N_r, current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: the DSL SumToInput kernel (out = in + dt*sum).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = weights.size() * stage_stride;
    const bool use_imag = system.use_imaginary_time && system.imag_time_amplitude != 0.0;
    MatrixContainer::Pointers dp = matrix.pointers( subgrid );

    // One summation kernel per declared state component (subplan 11): `in` is
    // the component's current state, `out` its RK buffer, `k` its k-stage. The
    // system summation hook is selected by the component name; a component the
    // hook does not write gets no hook statements.
    auto sum = [&]( KernelRuntime::MatrixBindings m, const std::string& hook_target ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::SumToInput;
        key.stage = Index;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.stochastic = system.use_stochastic;
        key.reservoir = system.use_reservoir;
        key.weights = weights;
        key.hook_target = hook_target;
        key.components = int( matrix.declaredStateComponents().size() );
        kernels_->launch( key, m, subgrid, shape, "Sum for K", Index, planStream() );
    };

    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        DeviceMatrix<Type::complex>& in = *c.current;
        DeviceMatrix<Type::complex>& out = *c.buffer;
        DeviceMatrix<Type::complex>& k = *c.kstage;
        KernelRuntime::MatrixBindings m;
        m.emplace( "in", in.binding( in.getDevicePtr( subgrid ), stage_stride ) );
        m.emplace( "out", out.binding( out.getDevicePtr( subgrid ), stage_stride ) );
        m.emplace( "k", k.binding( k.getDevicePtr( subgrid ), k_count ) );
        bindSummationHookInputs( m, solver_, matrix, dp, subgrid, stage_stride, system.p.subgrid_N2_with_halo );
        sum( std::move( m ), c.name );
    }
}

// Same weight contract as intermediateSumK (see the comment there).
template <Type::uint32 Index>
void Dispatcher::finalSumK( const std::vector<double>& weights ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = currentHaloFor( system.p.halo_size, Index, "finalSumK" );
    const LaunchShape shape = summationLaunchShape( system.block_size, system.p.subgrid_N_c, system.p.subgrid_N_r, current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: the DSL AddToInput kernel (io += dt*sum).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = weights.size() * stage_stride;
    const bool use_imag = system.use_imaginary_time && system.imag_time_amplitude != 0.0;
    MatrixContainer::Pointers dp = matrix.pointers( subgrid );

    // One summation kernel per declared state component (subplan 11): `io` is
    // the component's current state, `k` its k-stage. The hook is selected by
    // the component name.
    auto add = [&]( KernelRuntime::MatrixBindings m, const std::string& hook_target ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::AddToInput;
        key.stage = Index;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.stochastic = system.use_stochastic;
        key.reservoir = system.use_reservoir;
        key.weights = weights;
        key.hook_target = hook_target;
        key.components = int( matrix.declaredStateComponents().size() );
        kernels_->launch( key, m, subgrid, shape, "Sum for K", Index, planStream() );
    };

    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        DeviceMatrix<Type::complex>& io = *c.current;
        DeviceMatrix<Type::complex>& k = *c.kstage;
        KernelRuntime::MatrixBindings m;
        m.emplace( "io", io.binding( io.getDevicePtr( subgrid ), stage_stride ) );
        m.emplace( "k", k.binding( k.getDevicePtr( subgrid ), k_count ) );
        bindSummationHookInputs( m, solver_, matrix, dp, subgrid, stage_stride, system.p.subgrid_N2_with_halo );
        add( std::move( m ), c.name );
    }
}

inline void Dispatcher::errorK( const std::vector<double>& weights ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = system.p.halo_size;
    const LaunchShape shape = summationLaunchShape( system.block_size, system.p.subgrid_N_c, system.p.subgrid_N_r, current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: the DSL Error kernel (rk_error += |dt*sum|^2).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = weights.size() * stage_stride;
    const bool use_imag = system.use_imaginary_time && system.imag_time_amplitude != 0.0;

    // One error kernel per wavefunction component (reservoir components are not
    // part of the adaptive error norm). `reset` is true for the first component
    // only, so later components accumulate. Driven by the declared state list
    // (subplan 11).
    bool reset = true;
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( c.reservoir ) continue;
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Error;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.reset = reset;
        key.weights = weights;
        key.components = int( matrix.declaredStateComponents().size() );

        KernelRuntime::MatrixBindings m;
        DeviceMatrix<Type::complex>& k = *c.kstage;
        m.emplace( "k", k.binding( k.getDevicePtr( subgrid ), k_count ) );
        m.emplace( "rk_error", matrix.rk_error.binding( matrix.rk_error.getDevicePtr( subgrid ), stage_stride ) );
        kernels_->launch( key, m, subgrid, shape, "Sum for Error", 0, planStream() );
        reset = false;
    }
}

inline void Dispatcher::synchronizeHalos( StreamHandle stream, void** subgrids, DSL::VectorType elem ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 halo_map_size = Type::uint32( matrix.halo_map_host.size() ) / kHaloMapStride;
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

} // namespace PHOENIX
