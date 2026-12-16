#pragma once

/**
 * @file dispatcher_steps.hpp
 * @brief Definitions of the backend-neutral Dispatcher step verbs.
 *
 * Split from dispatcher.hpp because these bodies need the solver, DeviceMatrix and
 * MatrixContainer. Nothing here is backend-specific.
 */

#include <utility>
#include <vector>

#include "backend/dispatcher.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/state_bindings.hpp"
#include "core/types.hpp"
#include "dsl/envelope_emitter.hpp"
#include "dsl/fused_emitter.hpp"
#include "dsl/summation_emitter.hpp"
#include "misc/print.hpp"
#include "solver/solver.hpp"
#include "solver/subgrid_geometry.hpp"

namespace PHOENIX {

/**
 * @brief Whether the halo is fixed for the whole step and must not be rewritten by stages.
 * @param[in] p [const SystemParameters::KernelParameters&] Parameters of the level whose boundary types and subgrid layout are inspected.
 * @return [bool] true when the halo is fixed for the whole step.
 * @note True for a single subgrid with no periodic axis, where every stage launches over the
 * interior only and the halo filled at plan head stays untouched. `zero` fills it with 0
 * (Dirichlet); `absorber c` fills it with (1 - c) times the adjacent interior value
 * (c = 0 mirrors the adjacent cell, c = 1 is a zero wall, between = lossy). A ghost that depends on the interior is
 * refilled from every stage input, see stageGhostsFollowInterior().
 */
inline bool fixedGhostHalos( const SystemParameters::KernelParameters& p ) {
    if ( p.subgrids_columns * p.subgrids_rows > 1 ) return false;
    if ( p.boundary_x.isPeriodic() || p.boundary_y.isPeriodic() ) return false;
    return true;
}

/**
 * @brief Whether the ghost halo can never change during a run, so it is filled once at setup.
 * @param[in] p [const SystemParameters::KernelParameters&] Parameters of the level whose boundary types and subgrid layout are inspected.
 * @return [bool] true when the halo is static.
 * @note Requires a single subgrid and a `zero` boundary on both axes. An `absorber` ghost
 * depends on the adjacent interior cell and is not static, and periodicity or multiple
 * subgrids move interior data between subgrids.
 */
inline bool staticGhostHalos( const SystemParameters::KernelParameters& p ) {
    if ( p.subgrids_columns * p.subgrids_rows > 1 ) return false;
    if ( p.boundary_x.isPeriodic() || p.boundary_y.isPeriodic() ) return false;
    if ( p.boundary_x.isAbsorber() || p.boundary_y.isAbsorber() ) return false;
    return p.boundary_x.isZero() && p.boundary_y.isZero();
}

/**
 * @brief Whether a stage's input state needs its ghost cells rewritten before the stencil reads it.
 * @param[in] p [const SystemParameters::KernelParameters&] Parameters of the level whose boundary types and subgrid layout are inspected.
 * @return [bool] true when every stage input after the first gets a halo refill.
 * @note On the fixed-ghost path (one subgrid, no periodic axis) the refill is needed only for a ghost that depends on
 * the interior: a Neumann ghost is the mirror image of the interior and a lossy absorber ghost is `(1 - c)` times the
 * adjacent interior cell, so a stage input that differs from the state the plan began with needs its own ghosts. A
 * zero ghost is always 0 and a Dirichlet ghost a constant, so those stay as the plan head wrote them. With a periodic
 * axis or several subgrids the stage launches evolve a ring of ghost cells, so any wall axis (zero included) must be
 * rewritten from the new interior, together with the periodic and inter-subgrid ghosts the same sync refreshes.
 */
inline bool stageGhostsFollowInterior( const SystemParameters::KernelParameters& p ) {
    if ( !fixedGhostHalos( p ) )
        return !p.periodic_boundary_x || !p.periodic_boundary_y;
    return p.boundary_x.isNeumann() || p.boundary_y.isNeumann() || p.boundary_x.fusedWallRule() == 2 || p.boundary_y.fusedWallRule() == 2;
}

/**
 * @brief The edges of one subgrid that lie on a physical wall, for the fused kernel's wall fill.
 * @param[in] p [const SystemParameters::KernelParameters&] Parameters of the level whose boundary types and subgrid layout are inspected.
 * @param[in] subgrid [Type::uint32] Subgrid index, row-major over the subgrid layout.
 * @return [int] FusedWallEdge bits: an edge is set when its axis is not periodic and the subgrid is the first or last of the layout along it.
 */
inline int fusedWallEdges( const SystemParameters::KernelParameters& p, Type::uint32 subgrid ) {
    const Type::uint32 column = subgrid % p.subgrids_columns;
    const Type::uint32 row = subgrid / p.subgrids_columns;
    int edges = 0;
    if ( !p.periodic_boundary_x ) {
        if ( column == 0 ) edges |= DSL::FusedEdgeLeft;
        if ( column + 1 == p.subgrids_columns ) edges |= DSL::FusedEdgeRight;
    }
    if ( !p.periodic_boundary_y ) {
        if ( row == 0 ) edges |= DSL::FusedEdgeTop;
        if ( row + 1 == p.subgrids_rows ) edges |= DSL::FusedEdgeBottom;
    }
    return edges;
}

/**
 * @brief Launch shape for the summation families, which process
 * kSummationElementsPerThread elements per thread.
 * @param[in] block_size [Type::uint32] Threads per block.
 * @param[in] N_c [Type::uint32] Domain columns.
 * @param[in] N_r [Type::uint32] Domain rows.
 * @param[in] ch [Type::uint32] Number of components processed by the launch.
 * @return [LaunchShape] Grid and block dimensions.
 */
inline LaunchShape summationLaunchShape( Type::uint32 block_size, Type::uint32 N_c, Type::uint32 N_r, Type::uint32 ch ) {
    const Type::uint32 domain = ( N_c + 2 * ch ) * ( N_r + 2 * ch );
    const Type::uint32 ept = Type::uint32( DSL::kSummationElementsPerThread );
    return defaultLaunchShape( block_size, ( domain + ept - 1 ) / ept );
}

/**
 * @brief Binds the bare envelope, temporal-amplitude and noise matrices a kernel references.
 * Envelope bindings are resolved once at construct time, so there is no per-launch string
 * lookup. Temporal buffers are batch-sliced: `batch_index_` is set around each content()
 * call and is 0 on the un-batched path. A level holds `4^level` slices per folded superstep, laid out in time order.
 * @param[in,out] m [KernelRuntime::MatrixBindings&] Receives the bindings by name.
 * @param[in,out] solver [Solver&] Solver holding the temporal amplitudes and envelope origin.
 * @param[in,out] matrix [MatrixContainer&] Matrix container holding the envelope and regen buffers.
 * @param[in] subgrid [Type::uint32] Subgrid whose device pointers are bound.
 * @param[in] stage_stride [size_t] Elements of one stage's data in the bound buffers; scales the bound extent.
 * @param[in] level [int] Refinement level whose temporal amplitude buffers are bound; 0 for the base grid.
 * @param[in] substep [Type::uint32] Index of the level step within the superstep; a refined level binds the amplitude slice
 * `batch_index_ * 4^level + substep`, i.e. the slice of that step among all the steps of the batched plan.
 * @note Every `& envelope` matrix is bound under its own name, each temporal slot as
 * `<slot>_amp` / `<slot>_amp_next`, and each declared regen slot (null when inactive) so a
 * gated-off argument still resolves. A refined level also binds its cell map as `phx_env_cells`.
 */
inline void bindEnvelopeInputs( KernelRuntime::MatrixBindings& m, Solver& solver,
                                MatrixContainer& matrix, Type::uint32 subgrid, size_t stage_stride, int level = 0,
                                Type::uint32 substep = 0 ) {
    for ( const MatrixContainer::EnvelopeBinding& b : matrix.envelopeBindings() ) {
        if ( b.complex_mat ) {
            const size_t groups = b.complex_mat->matrixCount();
            m.emplace( b.name, b.complex_mat->binding( b.complex_mat->getDevicePtr( subgrid ), groups * stage_stride ) );
        } else if ( b.real_mat ) {
            const size_t groups = b.real_mat->matrixCount();
            m.emplace( b.name, b.real_mat->binding( b.real_mat->getDevicePtr( subgrid ), groups * stage_stride ) );
        }
    }
    for ( auto& ta : solver.dev_temporal_amplitudes ) {
        Solver::TemporalAmplitude::Slices& slices = ta.levels.at( size_t( level ) );
        const size_t slice = level > 0 ? ( size_t( solver.batch_index_ ) << ( 2 * level ) ) + substep : size_t( solver.batch_index_ );
        const size_t off = slice * ta.group_count;
        m.emplace( ta.slot + "_amp",
                   DSL::SlangBuffer{ slices.amp.devicePtr( off ), ta.group_count, slices.amp.elemSize() } );
        m.emplace( ta.slot + "_amp_next",
                   DSL::SlangBuffer{ slices.amp_next.devicePtr( off ), ta.group_count, slices.amp_next.elemSize() } );
    }
    if ( solver.env_origin.count() > 0 ) {
        m.emplace( DSL::kEnvelopeOriginBinding,
                   DSL::SlangBuffer{ solver.env_origin.devicePtr( size_t( subgrid ) * 2 ), 2,
                                     DSL::vectorTypeSize( DSL::VectorType::Int32 ) } );
    }
    if ( level > 0 ) {
        TaggedDeviceBuffer& cells = solver.levelEnvelopeCells( level );
        m.emplace( DSL::kEnvelopeCellsBinding,
                   DSL::SlangBuffer{ cells.devicePtr( 0 ), cells.count(), DSL::vectorTypeSize( DSL::VectorType::Int32 ) } );
    }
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
 * @brief Binds the extra matrices a summation hook may read: regenerated noise and every
 * declared state component via `in(<name>)`.
 * @param[in,out] m [KernelRuntime::MatrixBindings&] Receives the bindings by name.
 * @param[in,out] solver [Solver&] Solver the bindings are read from.
 * @param[in,out] matrix [MatrixContainer&] Matrix container holding the regen buffers.
 * @param[in] subgrid [Type::uint32] Subgrid whose device pointers are bound.
 * @param[in] stage_stride [size_t] Elements of one stage's data in the bound buffers; sets the bound extent.
 * @note Supplied as a superset; a kernel declares only what its selected hook statements
 * reference, so unused extras are inert.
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
/**
 * @brief Launches stage @p Index of the physics kernel over the interior.
 * Each stage consumes @c stencil_radius halo rings, so stage s launches on halo - s*radius.
 * The kernel is compiled once per (stage, halo, w, guard defines).
 * @tparam Index Compile-time stage index, 1-based.
 * @param[in] w [Type::real] Stage abscissa.
 * @param[in] input_role [BufferRole] Selects which state buffer `in` reads.
 * @note Every declared state component is bound. A gated-off component binds a null
 * placeholder: the kernel still declares its accessor and the guard's `#if` drops every use.
 * @note Operates on the state buffers of the level being recorded (`current_level_`), through Solver::levelMatrix().
 */
void Dispatcher::calculateK( Type::real w, BufferRole input_role ) {
    auto& system = solver_.system;
    const auto& lp = solver_.levelParameters( current_level_ );
    auto& matrix = solver_.levelMatrix( current_level_ );

    const Type::uint32 current_halo = fixedGhostHalos( lp ) ? 0u
        : currentHaloFor( lp.halo_size, Index * system.stencil_radius, "calculateK" );
    const LaunchShape shape = defaultLaunchShape( system.block_size, lp.subgrid_N_c + 2 * current_halo, lp.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    const size_t stage_stride = lp.subgrid_N2_with_halo;

    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::Physics;
    key.level = current_level_;
    key.stage = Index;
    key.ch = int( current_halo );
    key.w = double( w );
    key.components = int( matrix.declaredStateComponents().size() );

    KernelRuntime::MatrixBindings m;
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
    bindEnvelopeInputs( m, solver_, matrix, subgrid, stage_stride, current_level_, current_substep_ );

    kernels_->launch( key, m, subgrid, shape, "K", Index, planStream(), nullptr, current_substep_ );
}

template <Type::uint32 Index>
/**
 * @brief Launches the SumToInput kernel for every declared state component.
 * @tparam Index Compile-time stage index, 1-based.
 * @param[in] weights [const std::vector<double>&] Tableau row, positional from K1.
 * With a ghost that follows the interior (stageGhostsFollowInterior()) the ghost cells of the new stage input are then refilled.
 * @p weights is a tableau row, positional from K1: weight n multiplies K[n+1]
 * (`k[i + n*stage_stride]`), and `k` is bound at stage 0 with `weights.size()` stages in
 * view. A single weight for a later stage must be zero-padded ({0, 0, 1}, not {1});
 * getting this wrong silently lowers the method's order. Zero weights cost nothing.
 * @note Operates on the state buffers of the level being recorded (`current_level_`), through Solver::levelMatrix().
 */
void Dispatcher::intermediateSumK( const std::vector<double>& weights ) {
    auto& system = solver_.system;
    const auto& lp = solver_.levelParameters( current_level_ );
    auto& matrix = solver_.levelMatrix( current_level_ );

    const Type::uint32 current_halo = fixedGhostHalos( lp ) ? 0u
        : currentHaloFor( lp.halo_size, Index * system.stencil_radius, "intermediateSumK" );
    const LaunchShape shape = summationLaunchShape( system.block_size, lp.subgrid_N_c, lp.subgrid_N_r, current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    const size_t stage_stride = lp.subgrid_N2_with_halo;
    const size_t k_count = weights.size() * stage_stride;
    const bool use_imag = system.use_imaginary_time && system.imag_time_amplitude != 0.0;

    auto sum = [&]( KernelRuntime::MatrixBindings m, const std::string& hook_target ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::SumToInput;
        key.level = current_level_;
        key.stage = Index;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.weights = weights;
        key.hook_target = hook_target;
        key.components = int( matrix.declaredStateComponents().size() );
        kernels_->launch( key, m, subgrid, shape, "Sum for K", Index, planStream(), nullptr, current_substep_ );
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

    if ( stageGhostsFollowInterior( lp ) )
        for ( const MatrixContainer::StateComponent& c : matrix.components() )
            synchronizeHalos( planStream(), c.buffer->getSubgridDevicePtrs(), c.buffer->deviceElemType(), !fixedGhostHalos( lp ) );
}

template <Type::uint32 Index>
/**
 * @brief Launches the AddToInput kernel for every declared state component.
 * @tparam Index Compile-time stage index, 1-based.
 * @param[in] weights [const std::vector<double>&] Tableau row, positional from K1.
 * @note @p weights follows the same tableau-row contract as intermediateSumK().
 * @note Operates on the state buffers of the level being recorded (`current_level_`), through Solver::levelMatrix().
 */
void Dispatcher::finalSumK( const std::vector<double>& weights ) {
    auto& system = solver_.system;
    const auto& lp = solver_.levelParameters( current_level_ );
    auto& matrix = solver_.levelMatrix( current_level_ );

    const Type::uint32 current_halo = fixedGhostHalos( lp ) ? 0u
        : currentHaloFor( lp.halo_size, Index * system.stencil_radius, "finalSumK" );
    const LaunchShape shape = summationLaunchShape( system.block_size, lp.subgrid_N_c, lp.subgrid_N_r, current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    const size_t stage_stride = lp.subgrid_N2_with_halo;
    const size_t k_count = weights.size() * stage_stride;
    const bool use_imag = system.use_imaginary_time && system.imag_time_amplitude != 0.0;

    auto add = [&]( KernelRuntime::MatrixBindings m, const std::string& hook_target ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::AddToInput;
        key.level = current_level_;
        key.stage = Index;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.weights = weights;
        key.hook_target = hook_target;
        key.components = int( matrix.declaredStateComponents().size() );
        kernels_->launch( key, m, subgrid, shape, "Sum for K", Index, planStream(), nullptr, current_substep_ );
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

/**
 * @brief Launches the error kernel for every non-excluded component.
 * @param[in] weights [const std::vector<double>&] Tableau row applied to the K buffers.
 * @note `reset` is true for the first component only, so later ones accumulate. @p weights
 * follows the same tableau-row contract as intermediateSumK().
 * @note Operates on the state buffers of the level being recorded (`current_level_`), through Solver::levelMatrix().
 */
inline void Dispatcher::errorK( const std::vector<double>& weights ) {
    auto& system = solver_.system;
    const auto& lp = solver_.levelParameters( current_level_ );
    auto& matrix = solver_.levelMatrix( current_level_ );

    const Type::uint32 current_halo = lp.halo_size;
    const LaunchShape shape = summationLaunchShape( system.block_size, lp.subgrid_N_c, lp.subgrid_N_r, current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    const size_t stage_stride = lp.subgrid_N2_with_halo;
    const size_t k_count = weights.size() * stage_stride;
    const bool use_imag = system.use_imaginary_time && system.imag_time_amplitude != 0.0;

    bool reset = true;
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( c.error_exclude ) continue;
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Error;
        key.level = current_level_;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.reset = reset;
        key.weights = weights;
        key.components = int( matrix.declaredStateComponents().size() );

        KernelRuntime::MatrixBindings m;
        DeviceMatrix<Type::complex>& k = *c.kstage;
        m.emplace( "k", k.binding( k.getDevicePtr( subgrid ), k_count ) );
        m.emplace( "rk_error", matrix.rk_error.binding( matrix.rk_error.getDevicePtr( subgrid ), stage_stride ) );
        kernels_->launch( key, m, subgrid, shape, "Sum for Error", 0, planStream(), nullptr, current_substep_ );
        reset = false;
    }
}

inline void Dispatcher::reduceErrorNorms() {
    auto& matrix = solver_.levelMatrix( current_level_ );
    const auto& lp = solver_.levelParameters( current_level_ );
    if ( current_subgrid_ + 1 != lp.subgrids_columns * lp.subgrids_rows ) return;

    error_jobs_.clear();
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( c.error_exclude ) continue;
        error_jobs_.push_back( c.buffer->reduceJob( Reduce::Kind::Norm ) );
    }
    error_jobs_.push_back( matrix.rk_error.reduceJob( Reduce::Kind::Sum ) );
    recordErrorJobs();
}

inline void Dispatcher::commitCandidate() {
    auto& system = solver_.system;
    const auto& lp = solver_.levelParameters( current_level_ );
    auto& matrix = solver_.levelMatrix( current_level_ );

    const size_t total = size_t( lp.subgrid_N2_with_halo ) * lp.subgrids_columns * lp.subgrids_rows;
    KernelRuntime::Key copy;
    copy.family = KernelRuntime::Family::BandwidthProbe;
    copy.elem = KernelRuntime::Elem::Complex;
    copy.n = int( total );
    const LaunchShape shape = defaultLaunchShape( system.block_size, Type::uint32( total ) );
    const auto copyOver = [&]( DeviceMatrix<Type::complex>& from, DeviceMatrix<Type::complex>& to ) {
        KernelRuntime::MatrixBindings cm;
        cm.emplace( "in", from.binding( from.getDevicePtr( 0 ), total ) );
        cm.emplace( "out", to.binding( to.getDevicePtr( 0 ), total ) );
        kernels_->launch( copy, cm, 0, shape, "Commit step", 0, nullptr );
    };

    const bool keep_previous = fixedGhostHalos( lp ) && !staticGhostHalos( lp );
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( keep_previous ) {
            copyOver( *c.current, *c.kstage );
            copyOver( *c.buffer, *c.current );
            copyOver( *c.kstage, *c.buffer );
        } else {
            copyOver( *c.buffer, *c.current );
        }
    }
}

/**
 * @brief Runs one fused step for @p plan, reading and writing distinct buffers.
 * The kernel must not read the buffer it writes, because neighbouring tiles overlap by the halo.
 * An un-batched plan snapshots the state into the component step buffers first and reads that
 * copy while writing the current state. A batched plan (plan_batch_steps_ > 1, which implies one
 * subgrid and halos fixed for the whole plan, so both buffers carry the same halo ring) instead
 * ping-pongs: even-numbered steps read `current` and write `buffer`, odd-numbered steps the
 * reverse, so no copy is needed. The ping-pong run must have even length for the newest state to
 * land in `current`; with an odd batch the first step takes the snapshot path and the rest
 * ping-pong. A refined level (an atlas with a static zero ghost ring in both buffers) always
 * ping-pongs: its `4^level` steps per superstep are one even run indexed by `current_substep_`,
 * and the transfers that act between its steps find the newest state through
 * Dispatcher::newestStateInBuffer(), which this function maintains. The capability gate (fixed-step plans, a tile that fits groupshared memory) is
 * settled once and cached. The tile is re-checked whenever the guard state differs from the one
 * it was chosen or last checked under, since guards decide which state components need
 * groupshared tiles: if it no longer fits, the fit probe picks a new one (never growing it back
 * when components deactivate) and a warning names the change, and when nothing fits the fused
 * path is given up like the initial no-fit case.
 * @param[in] plan [const StepPlan&] Fixed-step plan whose fused tile and counts are launched.
 * @return [bool] false when the fused path is unavailable, so the caller falls back to the
 * global-intermediate plan.
 * @warning The fused prologue derives its tile from a linear thread id and has no
 * out-of-range early return, so the launch must be exactly blocks_c * blocks_r blocks.
 * @note Operates on the state buffers of the level being recorded (`current_level_`), through Solver::levelMatrix().
 * Sets FusedLevelState::state_in_buffer of that level to where the step wrote.
 */
inline bool Dispatcher::launchFusedRK( const StepPlan& plan ) {
    auto& system = solver_.system;
    const auto& lp = solver_.levelParameters( current_level_ );
    auto& matrix = solver_.levelMatrix( current_level_ );
    FusedLevelState& fs = fusedState( current_level_ );

    KernelRuntime::Key base;
    base.family = KernelRuntime::Family::FusedRK;
    base.level = current_level_;
    base.components = int( matrix.declaredStateComponents().size() );
    base.complex_dt = system.use_imaginary_time && system.imag_time_amplitude != 0.0;
    base.fused_plan = plan;

    if ( fs.unavailable ) return false;
    if ( plan.adaptive ) {
        fs.unavailable = true;
        return false;
    }
    if ( fs.tile_c < 0 ) {
        const std::pair<int, int> tile = kernels_->chooseFusedTile( base );
        fs.tile_c = tile.first;
        fs.tile_r = tile.second;
        fs.tile_guards = system.guard_defines;
    } else if ( fs.tile_c > 0 && fs.tile_guards != system.guard_defines ) {
        fs.tile_guards = system.guard_defines;
        if ( !kernels_->fusedTileFits( base, fs.tile_c, fs.tile_r ) ) {
            const std::string old_tile = std::to_string( fs.tile_c ) + "x" + std::to_string( fs.tile_r );
            const bool pinned = current_level_ == 0 && system.fused_tile_explicit && Type::uint32( fs.tile_c ) == system.fused_tile_c
                                && Type::uint32( fs.tile_r ) == system.fused_tile_r;
            const std::pair<int, int> tile = kernels_->chooseFusedTile( base );
            fs.tile_c = tile.first;
            fs.tile_r = tile.second;
            std::string note = std::string( "Fused execution: " ) + ( pinned ? "the pinned --solver tile " : "tile " )
                               + old_tile + " no longer fits the shared-memory budget after a guard change";
            note += fs.tile_c > 0 ? "; using tile " + std::to_string( fs.tile_c ) + "x" + std::to_string( fs.tile_r ) + "."
                                      : std::string( "." );
            PHOENIX::print::warn( note );
        }
    }
    if ( fs.tile_c < 1 ) {
        fs.unavailable = true;
        if ( !fs.no_fit_noted ) {
            PHOENIX::print::warn( "Fused execution: no fused tile fits the shared-memory budget for this "
                                  "configuration; using the sequential path." );
            fs.no_fit_noted = true;
        }
        return false;
    }

    const Type::uint32 subgrid = current_subgrid_;
    const size_t stage_stride = lp.subgrid_N2_with_halo;

    const bool refined = current_level_ > 0;
    const Type::uint32 batch = refined ? Type::uint32( 1 ) << ( 2 * current_level_ ) : plan_batch_steps_;
    const Type::uint32 step_in_batch = refined ? current_substep_ : Type::uint32( solver_.batch_index_ );
    const Type::uint32 first_pingpong = batch & 1u;
    const bool snapshot = batch <= 1 || step_in_batch < first_pingpong;
    const bool write_buffer = !snapshot && ( ( step_in_batch - first_pingpong ) & 1u ) == 0;
    fs.state_in_buffer = write_buffer;

    if ( snapshot ) {
        KernelRuntime::Key copy;
        copy.family = KernelRuntime::Family::BandwidthProbe;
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

    KernelRuntime::Key key = base;
    key.fused_tile_c = fs.tile_c;
    key.fused_tile_r = fs.tile_r;
    key.fused_wall_edges = fusedWallEdges( lp, subgrid );

    KernelRuntime::MatrixBindings m;
    for ( const std::string& n : matrix.declaredStateComponents() ) {
        const MatrixContainer::StateComponent* c = matrix.component( n );
        if ( c ) {
            DeviceMatrix<Type::complex>& cur = *c->current;
            DeviceMatrix<Type::complex>& buf = *c->buffer;
            DeviceMatrix<Type::complex>& src = write_buffer ? cur : buf;
            DeviceMatrix<Type::complex>& dst = write_buffer ? buf : cur;
            m.emplace( StateBindings::in( n ), src.binding( src.getDevicePtr( subgrid ), stage_stride ) );
            m.emplace( StateBindings::out( n ), dst.binding( dst.getDevicePtr( subgrid ), stage_stride ) );
        } else {
            m.emplace( StateBindings::in( n ), DSL::SlangBuffer{ nullptr, stage_stride } );
            m.emplace( StateBindings::out( n ), DSL::SlangBuffer{ nullptr, stage_stride } );
        }
    }
    bindEnvelopeInputs( m, solver_, matrix, subgrid, stage_stride, current_level_, current_substep_ );

    const int blocks_c = ( int( lp.subgrid_N_c ) + fs.tile_c - 1 ) / fs.tile_c;
    const int blocks_r = ( int( lp.subgrid_N_r ) + fs.tile_r - 1 ) / fs.tile_r;
    LaunchShape shape;
    shape.bx = system.block_size;
    shape.gx = Type::uint32( blocks_c * blocks_r );
    kernels_->launch( key, m, subgrid, shape, "FusedRK", 0, planStream(), nullptr, current_substep_ );
    return true;
}

/**
 * @brief Launches the halo_sync kernel for the matrix's copy list.
 * @param[in] stream [StreamHandle] Stream the kernel is launched on.
 * @param[in,out] subgrids [void**] Per-subgrid device pointers of the matrix whose halos are copied.
 * @param[in] elem [DSL::VectorType] Element type of the matrix.
 * @param[in] walls_only [bool] Rewrite only the ghosts of a physical wall edge (the between-stage refill).
 * @note A zero-length copy list returns early: the kernel bakes the list length into its
 * source, so emitting it with none produces `x / 0` and slangc rejects it. This deliberately
 * does not test staticGhostHalos() — setup, upload and structural-change callers are what
 * fill those rings in the first place. The halo map is the one of the level being recorded.
 */
inline void Dispatcher::synchronizeHalos( StreamHandle stream, void** subgrids, DSL::VectorType elem, bool walls_only ) {
    auto& system = solver_.system;
    const auto& lp = solver_.levelParameters( current_level_ );
    auto& matrix = solver_.levelMatrix( current_level_ );

    const Type::uint32 copy_count = Type::uint32( matrix.halo_map_host.size() ) / kHaloCopyStride;
    if ( copy_count == 0 ) return;

    const Type::uint32 S = lp.subgrids_columns * lp.subgrids_rows;
    const LaunchShape shape = defaultLaunchShape( system.block_size, copy_count );

    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::HaloSync;
    key.halo_walls_only = walls_only;
    key.level = current_level_;
    key.elem = ( elem == DSL::VectorType::Complex32 || elem == DSL::VectorType::Complex64 ) ? KernelRuntime::Elem::Complex : KernelRuntime::Elem::Real;

    KernelRuntime::MatrixBindings m;
    m.emplace( "subgrids", DSL::SlangBuffer{ subgrids, S } );
    m.emplace( "halo_map", DSL::SlangBuffer{ matrix.halo_map.devicePtr(), matrix.halo_map_host.size() } );
    kernels_->launch( key, m, 0, shape, "Synchronization", 0, stream );
}

}


