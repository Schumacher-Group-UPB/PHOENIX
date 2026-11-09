#pragma once

/**
 * @file dispatcher_steps.hpp
 * @brief Definitions of the backend-neutral Dispatcher step verbs.
 *
 * Split out of include/backend/dispatcher.hpp because these bodies need
 * solver/solver.hpp, solver/device_matrix.hpp and MatrixContainer. This header
 * is host-compiler safe (nothing in it pulls a CUDA or Vulkan header), so it
 * compiles everywhere; it is included by the iterators under
 * source/solver/iterator/ and by backend/cuda/dispatcher_cuda.hpp.
 *
 * Nothing here is CUDA-specific: the bodies only build matrix bindings, derive a
 * LaunchShape and call kernels().launch(...). A Vulkan dispatcher inherits them
 * unchanged.
 */

#include <utility>
#include <vector>

#include "backend/dispatcher.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/state_bindings.hpp"
#include "core/types.hpp"
#include "dsl/envelope_emitter.hpp"
#include "dsl/summation_emitter.hpp"
#include "misc/print.hpp"
#include "solver/solver.hpp"
#include "solver/subgrid_geometry.hpp"

namespace PHOENIX {

/**
 * @brief Whether the halo is fixed for the whole step (not evolved by the stages).
 *
 * With a reflecting `zero` boundary the ghost samples must stay zero at every
 * RK stage. The historical implementation let each stage write into the halo
 * band and dropped those values at the next plan head, which drains amplitude
 * through the wall (about 14 % per wall hit). When the layout is a single
 * subgrid and no axis is periodic, the stages are therefore launched over the
 * interior only: the halo filled at plan head stays untouched for the whole
 * step. `zero` fills it with 0 (Dirichlet); `absorber c` fills it with
 * (1 - c) times the adjacent interior value, a Robin/impedance parameter
 * (0 = Neumann mirror, 1 = Dirichlet mirror, intermediate = lossy).
 * Multi-subgrid layouts still exchange interior halos progressively.
 */
inline bool fixedGhostHalos( const SystemParameters& system ) {
    const auto& p = system.p;
    if ( p.subgrids_columns * p.subgrids_rows > 1 ) return false;
    if ( p.boundary_x.isPeriodic() || p.boundary_y.isPeriodic() ) return false;
    return true;
}

/**
 * @brief Whether the ghost halo can never change during a run.
 *
 * With a single subgrid and a `zero` (Dirichlet) boundary on both axes the halo
 * band is identically zero for the whole run: `fixedGhostHalos()` launches every
 * stage over the interior only, so nothing ever writes the ring, and `zero`
 * means the ring's value is a constant. Filling it once at setup is therefore
 * equivalent to re-filling it before every step — and re-filling it was pure
 * overhead: the exchange is a ~O(N) copy with very little parallelism, and on
 * the RTX 3070 Ti it cost 12 us at 128^2, 41 us at 512^2 (x2 launches per step,
 * current + RK buffer) — up to two thirds of a step and ~72 % of a fused step.
 *
 * An `absorber` boundary is NOT static: its ghost is (1-c) times the ADJACENT
 * INTERIOR cell, which the step updates. Periodicity and multi-subgrid layouts
 * move interior data between subgrids and are likewise not static.
 *
 * @param system  the run configuration.
 * @return        true when the halo may be filled once and left alone.
 */
inline bool staticGhostHalos( const SystemParameters& system ) {
    const auto& p = system.p;
    if ( p.subgrids_columns * p.subgrids_rows > 1 ) return false;
    if ( p.boundary_x.isPeriodic() || p.boundary_y.isPeriodic() ) return false;
    if ( p.boundary_x.isAbsorber() || p.boundary_y.isAbsorber() ) return false;
    return p.boundary_x.isZero() && p.boundary_y.isZero();
}

/**
 * @brief Launch shape for the summation families. They process
 * kSummationElementsPerThread elements per thread (the vectorized skeleton
 * prologue is in effect), so the launch covers ceil(domain/ept) threads. The
 * physics kernel is one element per thread and keeps defaultLaunchShape.
 */
inline LaunchShape summationLaunchShape( Type::uint32 block_size, Type::uint32 N_c, Type::uint32 N_r, Type::uint32 ch ) {
    const Type::uint32 domain = ( N_c + 2 * ch ) * ( N_r + 2 * ch );
    const Type::uint32 ept = Type::uint32( DSL::kSummationElementsPerThread );
    return defaultLaunchShape( block_size, ( domain + ept - 1 ) / ept );
}

/**
 * @brief Bind the bare (non-accessor) envelope / temporal-amplitude / noise matrices a
 * physics or SSFM kernel references by name. Every `& envelope` matrix is bound
 * under its own name (the slot name is the matrix name), and every declared
 * temporal slot binds its auto-synthesized `<slot>_amp` / `<slot>_amp_next`
 * pair. Shared by the RK step verb and the SSFM iterator.
 */
inline void bindEnvelopeInputs( KernelRuntime::MatrixBindings& m, Solver& solver,
                                MatrixContainer& matrix, Type::uint32 subgrid, size_t stage_stride ) {
    // Spatial envelope matrices: one binding per declared `& envelope` matrix,
    // resolved once at construct time (no per-launch string lookup). A kernel
    // declares only the ones it references, so the extras are inert.
    for ( const MatrixContainer::EnvelopeBinding& b : matrix.envelopeBindings() ) {
        if ( b.complex_mat ) {
            const size_t groups = b.complex_mat->matrixCount();
            m.emplace( b.name, b.complex_mat->binding( b.complex_mat->getDevicePtr( subgrid ), groups * stage_stride ) );
        } else if ( b.real_mat ) {
            const size_t groups = b.real_mat->matrixCount();
            m.emplace( b.name, b.real_mat->binding( b.real_mat->getDevicePtr( subgrid ), groups * stage_stride ) );
        }
    }
    // Every declared temporal slot binds its amplitude vectors as `<slot>_amp` /
    // `<slot>_amp_next`. The buffers are batch-sliced, so the block being
    // recorded reads its own slice: `batch_index_` is set by the dispatcher
    // around each content() call (0 for the un-batched path).
    for ( auto& ta : solver.dev_temporal_amplitudes ) {
        const size_t off = size_t( solver.batch_index_ ) * ta.group_count;
        m.emplace( ta.slot + "_amp",
                   DSL::SlangBuffer{ ta.amp.devicePtr( off ), ta.group_count, ta.amp.elemSize() } );
        m.emplace( ta.slot + "_amp_next",
                   DSL::SlangBuffer{ ta.amp_next.devicePtr( off ), ta.group_count, ta.amp_next.elemSize() } );
    }
    // The per-subgrid padded-cell origin the generated `phx_env_<slot>` helpers
    // decode into. Inert (ignored) for kernels that do not declare it; the
    // element size is checked only when a binding is actually resolved.
    if ( solver.env_origin.count() > 0 ) {
        m.emplace( DSL::kEnvelopeOriginBinding,
                   DSL::SlangBuffer{ solver.env_origin.devicePtr( size_t( subgrid ) * 2 ), 2,
                                     DSL::vectorTypeSize( DSL::VectorType::Int32 ) } );
    }
    // Regen noise fields are referenced by their declared name (the GP bodies
    // call the field `dW`). Bind every DECLARED regen slot: an inactive field
    // gets a null placeholder so the kernel's declared argument is satisfied
    // while its guard's `#if` removes every use.
    for ( const System::MatrixSlot& slot : matrix.registry().slots() ) {
        if ( !( slot.regen && slot.random ) ) continue;
        const MatrixContainer::RegenField* rf = matrix.regenField( slot.name );
        if ( rf && rf->grid )
            m.emplace( slot.name, rf->grid->binding( rf->grid->getDevicePtr( subgrid ), stage_stride ) );
        else
            m.emplace( slot.name, DSL::SlangBuffer{ nullptr, stage_stride } );
    }
}

/**
 * @brief Bind the extra matrices a summation hook reads: the regenerated noise (`dW`)
 * and every declared state component accessed through `in(<name>)`. Supplied as
 * a superset (a kernel declares only what its selected hook statements
 * reference), so the unused extras are inert. Driven by the declared state
 * list, so a hook may read any component generically.
 */
inline void bindSummationHookInputs( KernelRuntime::MatrixBindings& m, Solver& solver,
                                     MatrixContainer& matrix,
                                     Type::uint32 subgrid, size_t stage_stride ) {
    for ( const System::MatrixSlot& slot : matrix.registry().slots() ) {
        if ( !( slot.regen && slot.random ) ) continue;
        const MatrixContainer::RegenField* rf = matrix.regenField( slot.name );
        if ( rf && rf->grid )
            m.emplace( slot.name, rf->grid->binding( rf->grid->getDevicePtr( subgrid ), stage_stride ) );
        else
            m.emplace( slot.name, DSL::SlangBuffer{ nullptr, stage_stride } );
    }
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        DeviceMatrix<Type::complex>& cur = *c.current;
        m.emplace( StateBindings::in( c.name ), cur.binding( cur.getDevicePtr( subgrid ), stage_stride ) );
    }
}

template <Type::uint32 Index>
void Dispatcher::calculateK( Type::real w, BufferRole input_role ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    // Each stage consumes `stencil_radius` halo rings (radius 1 is the
    // historical one-ring behaviour): stage s launches on halo - s*radius.
    const Type::uint32 current_halo = fixedGhostHalos( system ) ? 0u
        : currentHaloFor( system.p.halo_size, Index * system.stencil_radius, "calculateK" );
    const LaunchShape shape = defaultLaunchShape( system.block_size, system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // The compute DSL kernel, compiled once per (stage -> ch/w, guard defines).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;

    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::Physics;
    key.stage = Index;
    key.ch = int( current_halo );
    key.w = double( w );
    key.components = int( matrix.declaredStateComponents().size() );

    KernelRuntime::MatrixBindings m;
    // State accessors: `in(<component>)` -> current/buffer per the requested
    // role, `out(<component>)` -> the k-stage. Driven by the declared state
    // component list, not by literal GP names. Every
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
    bindEnvelopeInputs( m, solver_, matrix, subgrid, stage_stride );

    kernels_->launch( key, m, subgrid, shape, "K", Index, planStream() );
}

// Butcher weight contract (shared with finalSumK/errorK): the weights vector is a
// tableau ROW, positional from K1. Weight n multiplies K[n+1], i.e.
// `k[i + n*stage_stride]`, and the `k` buffer is bound at stage 0 with
// `weights.size()` stages in view. To apply a single weight to a later stage, pad
// with leading zeros -- {0.0, 0.0, 1.0}, not {1.0}; getting this wrong silently
// degrades the method's order instead of failing loudly. Zero weights cost
// nothing: the DSL summation emitter skips them at codegen.
template <Type::uint32 Index>
void Dispatcher::intermediateSumK( const std::vector<double>& weights ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = fixedGhostHalos( system ) ? 0u
        : currentHaloFor( system.p.halo_size, Index * system.stencil_radius, "intermediateSumK" );
    const LaunchShape shape = summationLaunchShape( system.block_size, system.p.subgrid_N_c, system.p.subgrid_N_r, current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // The DSL SumToInput kernel (out = in + dt*sum).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = weights.size() * stage_stride;
    const bool use_imag = system.use_imaginary_time && system.imag_time_amplitude != 0.0;

    // One summation kernel per declared state component: `in` is
    // the component's current state, `out` its RK buffer, `k` its k-stage. The
    // system summation hook is selected by the component name; a component the
    // hook does not write gets no hook statements.
    auto sum = [&]( KernelRuntime::MatrixBindings m, const std::string& hook_target ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::SumToInput;
        key.stage = Index;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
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
        bindSummationHookInputs( m, solver_, matrix, subgrid, stage_stride );
        sum( std::move( m ), c.name );
    }
}

// Same weight contract as intermediateSumK (see the comment there).
template <Type::uint32 Index>
void Dispatcher::finalSumK( const std::vector<double>& weights ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = fixedGhostHalos( system ) ? 0u
        : currentHaloFor( system.p.halo_size, Index * system.stencil_radius, "finalSumK" );
    const LaunchShape shape = summationLaunchShape( system.block_size, system.p.subgrid_N_c, system.p.subgrid_N_r, current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // The DSL AddToInput kernel (io += dt*sum).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = weights.size() * stage_stride;
    const bool use_imag = system.use_imaginary_time && system.imag_time_amplitude != 0.0;

    // One summation kernel per declared state component: `io` is
    // the component's current state, `k` its k-stage. The hook is selected by
    // the component name.
    auto add = [&]( KernelRuntime::MatrixBindings m, const std::string& hook_target ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::AddToInput;
        key.stage = Index;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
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
        bindSummationHookInputs( m, solver_, matrix, subgrid, stage_stride );
        add( std::move( m ), c.name );
    }
}

inline void Dispatcher::errorK( const std::vector<double>& weights ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = system.p.halo_size;
    const LaunchShape shape = summationLaunchShape( system.block_size, system.p.subgrid_N_c, system.p.subgrid_N_r, current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // The DSL Error kernel (rk_error += |dt*sum|^2).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = weights.size() * stage_stride;
    const bool use_imag = system.use_imaginary_time && system.imag_time_amplitude != 0.0;

    // One error kernel per non-excluded component (`& error_exclude` components
    // such as a reservoir are not part of the adaptive error norm). `reset` is
    // true for the first component only, so later components accumulate.
    // Driven by the declared state list.
    bool reset = true;
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( c.error_exclude ) continue;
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

inline bool Dispatcher::launchFusedRK( const StepPlan& plan ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    // Codegen identity of the fused variant. The tile is filled in by the
    // one-time probe below; every other field (plan, feature flags, component
    // count) is fixed for the run.
    KernelRuntime::Key base;
    base.family = KernelRuntime::Family::FusedRK;
    base.components = int( matrix.declaredStateComponents().size() );
    base.complex_dt = system.use_imaginary_time && system.imag_time_amplitude != 0.0;
    base.fused_plan = plan;

    // Capability/space gate: fixed-step plans only, and only when some tile can
    // be held in groupshared memory. Both are settled once and cached; the
    // caller falls back to the global-intermediate plan when this returns false.
    if ( fused_unavailable_ ) return false;
    if ( plan.adaptive ) {
        fused_unavailable_ = true;
        return false;
    }
    if ( fused_tile_c_ < 0 ) {
        const std::pair<int, int> tile = kernels_->chooseFusedTile( base );
        fused_tile_c_ = tile.first;
        fused_tile_r_ = tile.second;
    }
    if ( fused_tile_c_ < 1 ) {
        fused_unavailable_ = true;
        if ( !fused_no_fit_noted_ ) {
            PHOENIX::print::warn( "Fused execution: no fused tile fits the shared-memory budget for this "
                                  "configuration; using the sequential path." );
            fused_no_fit_noted_ = true;
        }
        return false;
    }

    const Type::uint32 subgrid = current_subgrid_;
    const size_t stage_stride = system.p.subgrid_N2_with_halo;

    // 1. Snapshot the current state into the component step buffers, captured
    //    into the plan BEFORE the fused launch. The fused kernel reads this
    //    stable copy (`in_<c>`) while writing the current state (`out_<c>`);
    //    binding both to the live state would race, because neighbouring tiles
    //    overlap by the halo and a block may overwrite a cell another block has
    //    not loaded yet.
    {
        KernelRuntime::Key copy;
        copy.family = KernelRuntime::Family::BandwidthProbe; // a flat out[i] = in[i]
        copy.elem = KernelRuntime::Elem::Complex;
        copy.n = int( stage_stride );
        const LaunchShape shape = defaultLaunchShape( system.block_size, Type::uint32( stage_stride ) );
        for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
            DeviceMatrix<Type::complex>& cur = *c.current;
            DeviceMatrix<Type::complex>& buf = *c.buffer;
            KernelRuntime::MatrixBindings cm;
            cm.emplace( "in", cur.binding( cur.getDevicePtr( subgrid ), stage_stride ) );
            cm.emplace( "out", buf.binding( buf.getDevicePtr( subgrid ), stage_stride ) );
            kernels_->launch( copy, cm, subgrid, shape, "FusedRK snapshot", 0, planStream() );
        }
    }

    // 2. The fused kernel itself: reads the snapshot, writes the new state.
    KernelRuntime::Key key = base;
    key.fused_tile_c = fused_tile_c_;
    key.fused_tile_r = fused_tile_r_;

    KernelRuntime::MatrixBindings m;
    for ( const std::string& n : matrix.declaredStateComponents() ) {
        const MatrixContainer::StateComponent* c = matrix.component( n );
        if ( c ) {
            DeviceMatrix<Type::complex>& cur = *c->current;
            DeviceMatrix<Type::complex>& buf = *c->buffer;
            m.emplace( StateBindings::in( n ), buf.binding( buf.getDevicePtr( subgrid ), stage_stride ) );
            m.emplace( StateBindings::out( n ), cur.binding( cur.getDevicePtr( subgrid ), stage_stride ) );
        } else {
            m.emplace( StateBindings::in( n ), DSL::SlangBuffer{ nullptr, stage_stride } );
            m.emplace( StateBindings::out( n ), DSL::SlangBuffer{ nullptr, stage_stride } );
        }
    }
    // Envelope / temporal-amplitude / noise inputs the body and hook read.
    bindEnvelopeInputs( m, solver_, matrix, subgrid, stage_stride );

    // One block per tile, `block_size` threads per block: the fused prologue
    // derives its tile from a linear thread id, so the launch must be EXACTLY
    // blocks_c * blocks_r blocks — it has no out-of-range early return.
    const int blocks_c = ( int( system.p.subgrid_N_c ) + fused_tile_c_ - 1 ) / fused_tile_c_;
    const int blocks_r = ( int( system.p.subgrid_N_r ) + fused_tile_r_ - 1 ) / fused_tile_r_;
    LaunchShape shape;
    shape.bx = system.block_size;
    shape.gx = Type::uint32( blocks_c * blocks_r );
    kernels_->launch( key, m, subgrid, shape, "FusedRK", 0, planStream() );
    return true;
}

inline void Dispatcher::synchronizeHalos( StreamHandle stream, void** subgrids, DSL::VectorType elem ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 copy_count = Type::uint32( matrix.halo_map_host.size() ) / kHaloCopyStride;
    // Nothing to exchange: an iterator with halo_size 0 (SSFM) builds an empty
    // copy list. Returning here is not just an optimization — the halo_sync
    // kernel bakes the copy-list length into its source, so emitting it with a
    // zero-sized list produces `x / 0` and slangc rejects the kernel outright.
    //
    // NOTE: this does NOT test staticGhostHalos(). A static `zero` halo is
    // filled once at setup and thereafter skipped at the PLAN HEAD only
    // (dispatcher.cpp); setup/upload/structural-change callers must still run
    // the exchange, because they are what fills those rings in the first place.
    if ( copy_count == 0 ) return;

    const Type::uint32 S = system.p.subgrids_columns * system.p.subgrids_rows;
    // One thread per copied element: the list is already expanded across every
    // subgrid, so the domain is the entry count (not entry count x subgrids).
    const LaunchShape shape = defaultLaunchShape( system.block_size, copy_count );

    // The DSL halo_sync kernel, one launch per matrix.
    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::HaloSync;
    key.elem = ( elem == DSL::VectorType::Complex32 || elem == DSL::VectorType::Complex64 ) ? KernelRuntime::Elem::Complex : KernelRuntime::Elem::Real;

    KernelRuntime::MatrixBindings m;
    m.emplace( "subgrids", DSL::SlangBuffer{ subgrids, S } );
    m.emplace( "halo_map", DSL::SlangBuffer{ matrix.halo_map.devicePtr(), matrix.halo_map_host.size() } );
    kernels_->launch( key, m, 0, shape, "Synchronization", 0, stream );
}

} // namespace PHOENIX


