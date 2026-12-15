/**
 * @file solver_initialization.cpp
 * @brief Solver start-up: geometry, autotuning, matrix allocation and envelope upload.
 */

#include <memory>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "solver/solver.hpp"
#include "backend/dispatcher_steps.hpp"
#include "dsl/envelope_emitter.hpp"
#include "solver/subgrid_geometry.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/envelope_compute.hpp"
#include "system/definition/kernel_binding.hpp"
#include "backend/autotuner.hpp"
#include "backend/bandwidth_probe.hpp"
#include "solver/level_transfer.hpp"
#include "system/patch_hierarchy.hpp"
#include "misc/kernel_cost.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "compute/host/rng.hpp"

namespace PHOENIX {

void Solver::initialize() {
    PHOENIX::print::info( "Creating Solver..." );
    PHOENIX::print::trace( "Solver::initialize begin (precision='" + std::string( DSL::precisionCeilingName( system.precision ) ) +
                           "', grid=" + std::to_string( system.p.N_c ) + "x" + std::to_string( system.p.N_r ) + ")" );

    const ExecutionMode mode_before = system.execution_mode;

    fft_cached_t_ = 0.0;
    fft_cached_iter_ = 0;
    fft_cached_wall_ = std::chrono::steady_clock::now();
    fft_wall_initialized_ = false;

    resolveSchemeTimestep();

    initializeTemporalAmplitudes();

    system.p.halo_size = halo_size_;

    if ( halo_size_ < k_max_ )
        throw std::runtime_error( "Solver: halo_size (" + std::to_string( halo_size_ ) +
                                  ") must be >= k_max (" + std::to_string( k_max_ ) + ")." );

    system.stencil_radius = Type::uint32( std::max(
        1, System::requiredStencilRadius( System::activeDocument(), system.hamilton_stencil ) ) );
    if ( halo_size_ > 0 )
        system.p.halo_size = std::max( halo_size_, k_max_ * system.stencil_radius );
    else
        system.p.halo_size = 0;

    {
        std::unique_ptr<Autotuner> autotuner = dispatcher_->makeAutotuner();
        const Type::uint32 block_before = system.block_size;
        if ( autotuner ) autotuner->apply();
        if ( system.block_size != block_before ) {
            rng_ = dispatcher_->getRNG();
            rng_->reseed( system.random_seed );
        }
    }

    PHOENIX::print::debug( "Launch shape: block_size=" + std::to_string( system.block_size )
                         + "  subgrids=" + std::to_string( system.p.subgrids_columns ) + "x" + std::to_string( system.p.subgrids_rows )
                         + "  halo=" + std::to_string( system.p.halo_size )
                         + "  stencil_radius=" + std::to_string( system.stencil_radius )
                         + ( system.hamilton_stencil_explicit ? "  hamilton=" + system.hamilton_stencil : "" ) );

    if ( system.benchmark.enabled || system.benchmark.kernels.enabled ) {
        const bool explicit_peak = system.benchmark.peak_gbs > 0.0;
        const double gbs = explicit_peak ? system.benchmark.peak_gbs
                                         : measureBandwidthGBs( *dispatcher_, system.precision, system.block_size );
        KernelCostStore::setPeakBandwidthGBs( gbs );
        if ( gbs > 0.0 )
            PHOENIX::print::info( std::string( explicit_peak ? "Device bandwidth (given): "
                                                                      : "Measured device bandwidth: " )
                                                + CLIO::to_str( gbs ) + " GB/s" );
    }

    deriveSubgridGeometry( system.p );
    initializeEnvelopeOrigins();

    if ( system.execution_mode == ExecutionMode::Fused || system.execution_mode == ExecutionMode::Auto ) {
        std::unique_ptr<Autotuner> fused_tuner = dispatcher_->makeAutotuner();
        if ( fused_tuner ) fused_tuner->applyExecutionMode();
        if ( system.execution_mode != mode_before )
            execution_strategy_ = makeExecutionStrategy( system.execution_mode, *dispatcher_ );
    }

    PHOENIX::print::info( "Building Solver '" + name_ + ": " + description_ + "'" );
    PHOENIX::print::print( "Butcher Tableau:\n" + butcher_tableau_ );

    initializeMatricesFromSystem();
    initializeZoneLevels();
    initializeStability();
    if ( system.initialOutputEnabled() )
        outputInitialMatrices();

    if ( system.jit.prewarm )
        dispatcher().jit().prewarm();

    PHOENIX::print::trace( "Solver::initialize complete" );
}

namespace {

/**
 * @brief Fills one expressible envelope slot's device matrix with the generated helper.
 * The same generator the inline path uses is reused, which keeps one source of truth for the
 * envelope maths. The adaptive override is applied first: a layer the detector found stationary
 * has become a cached layer and must be filled now. A halo exchange follows the fill on every
 * group, because the neighbouring subgrids read the freshly written interior.
 * @param[in,out] solver [Solver&] Solver whose device matrices and halo exchange are used.
 * @param[in] slot [const System::EnvelopeSlot&] Envelope slot to evaluate on the device.
 * @return [bool] false when the slot is not expressible, or writes a tagged/non-grid target, so the
 * caller falls back to the host evaluator.
 */
bool fillEnvelopeOnDevice( Solver& solver, const System::EnvelopeSlot& slot ) {
    auto& system = solver.system;
    auto& matrix = solver.matrix;
    Envelope* env = slot.envelope;
    if ( !env || env->groupSize() <= 0 ) return false;

    const System::MatrixDecl* m = System::activeDocument().matrix( slot.name );
    if ( !m ) return false;
    DSL::EnvSlotSpec spec;
    if ( !System::envelopeComputeSpec( *env, slot.name, m->types, system.precision, spec ) ) return false;
    {
        const auto& forced = solver.forcedCachedLayers();
        const auto  it     = forced.find( slot.name );
        if ( it != forced.end() )
            for ( std::size_t g = 0; g < spec.layers.size() && g < it->second.size(); ++g )
                if ( it->second[g] ) spec.layers[g].inline_layer = false;
    }

    MatrixContainer::SlotHandle h = matrix.handleFor( slot.name );
    if ( h.tagged ) return false;
    DeviceMatrix<Type::complex>* cm = h.complex_mat;
    DeviceMatrix<Type::real>* rm = h.real_mat;
    if ( !cm && !rm ) return false;

    const Type::uint32 S = system.p.subgrids_columns * system.p.subgrids_rows;
    const size_t stride = system.p.subgrid_N2_with_halo;
    const LaunchShape shape = defaultLaunchShape( system.block_size, system.p.subgrid_N_c, system.p.subgrid_N_r );
    for ( Type::uint32 sg = 0; sg < S; ++sg ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::EnvelopeFill;
        key.env_fill_slot = slot.name;
        KernelRuntime::MatrixBindings bm;
        if ( rm )
            bm.emplace( "env", rm->binding( rm->getDevicePtr( sg ), size_t( rm->matrixCount() ) * stride ) );
        else
            bm.emplace( "env", cm->binding( cm->getDevicePtr( sg ), size_t( cm->matrixCount() ) * stride ) );
        bm.emplace( DSL::kEnvelopeOriginBinding,
                    DSL::SlangBuffer{ solver.env_origin.devicePtr( size_t( sg ) * 2 ), 2,
                                      DSL::vectorTypeSize( DSL::VectorType::Int32 ) } );
        solver.dispatcher().jit().launch( key, bm, sg, shape, "EnvelopeFill", 0, 0 );
    }
    if ( rm ) {
        for ( Type::uint32 g = 0; g < rm->matrixCount(); ++g )
            solver.dispatcher().synchronizeHalos( 0, rm->getSubgridDevicePtrs( g ), rm->deviceElemType() );
    } else {
        for ( Type::uint32 g = 0; g < cm->matrixCount(); ++g )
            solver.dispatcher().synchronizeHalos( 0, cm->getSubgridDevicePtrs( g ), cm->deviceElemType() );
    }
    return true;
}

}

void Solver::initializeEnvelopeOrigins() {
    const Type::uint32 S = system.p.subgrids_columns * system.p.subgrids_rows;
    std::vector<std::int32_t> origins( std::size_t( S ) * 2, 0 );
    for ( Type::uint32 s = 0; s < S; ++s ) {
        const Type::uint32 gr = s / system.p.subgrids_columns;
        const Type::uint32 gc = s % system.p.subgrids_columns;
        origins[std::size_t( s ) * 2 + 0] = std::int32_t( gc * system.p.subgrid_N_c );
        origins[std::size_t( s ) * 2 + 1] = std::int32_t( gr * system.p.subgrid_N_r );
    }
    env_origin.construct( dispatcher(), DSL::VectorType::Int32, origins.size(), "env_origin",
                          BufferPersistence::PersistentDevice );
    env_origin.fromHost( origins.data(), origins.size() * sizeof( std::int32_t ) );
}

bool Solver::materializeEnvelopeMatrix( const std::string& slot_name ) {
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() )
        if ( s.name == slot_name ) {
            const bool filled = fillEnvelopeOnDevice( *this, s );
            fillLevelEnvelopes( slot_name );
            return filled;
        }
    return false;
}

namespace {

/**
 * @brief Allocates every matrix of one refinement level and resolves its envelope bindings.
 * @param[in,out] solver [Solver&] Solver whose system, dispatcher and scheme sizes drive the allocation.
 * @param[out] target [MatrixContainer&] Container that receives the level's matrices.
 * @param[in] lp [const SystemParameters::KernelParameters&] Grid size, subgrid layout and halo of the level.
 * @param[in] use_fft [bool] Allocate the FFT spectrum and mask buffers.
 * @param[in] render_active [bool] Keep host mirrors for the GUI display set.
 * @param[in] refined [bool] A refined level: only the envelope slots that act on the levels (Solver::levelEnvelopeSlot()) get their group count, every other slot zero groups.
 */
void constructLevelMatrices( Solver& solver, MatrixContainer& target, const SystemParameters::KernelParameters& lp,
                             bool use_fft, bool render_active, bool refined = false ) {
    auto& system = solver.system;
    std::map<std::string, int> envelope_groups;
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() )
        envelope_groups[s.name] = ( s.envelope && ( !refined || solver.levelEnvelopeSlot( s ) ) ? s.envelope->groupSize() : 0 );
    target.constructAll( solver.dispatcher(), system.precision, lp.N_c, lp.N_r, use_fft, solver.maximum_k_used(), envelope_groups, lp.subgrids_columns, lp.subgrids_rows, lp.halo_size, render_active, system.guard_defines );
    std::vector<std::string> env_names;
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) env_names.push_back( s.name );
    target.buildEnvelopeBindings( env_names );
}

/**
 * @brief Fills the initial-condition host vectors of a level's state components with `--initRandom` noise.
 * @param[in,out] solver [Solver&] Solver whose system settings and host RNG are used.
 * @param[in,out] target [MatrixContainer&] Container whose state components are filled.
 * @param[in] lp [const SystemParameters::KernelParameters&] Grid size and spacing of the level.
 * @note Every level starts from the same seed, so equal grids draw equal noise.
 */
void randomizeInitialState( Solver& solver, MatrixContainer& target, const SystemParameters::KernelParameters& lp ) {
    auto& system = solver.system;
    Type::uint32 seed = system.random_seed;
    for ( const MatrixContainer::StateComponent& c : target.components() ) {
        if ( system.init_noise_type == "perlin" ) {
            solver.host_rng_.fillCorrelated( c.initial->data(), lp.N_c, lp.N_r,
                                             system.random_system_amplitude, seed,
                                             system.init_noise_correlation_length,
                                             lp.dx, lp.dy );
        } else if ( system.init_noise_type == "gauss" ) {
            solver.host_rng_.fillGaussian( c.initial->data(), c.initial->size(),
                                           system.random_system_amplitude, seed );
        } else {
            solver.host_rng_.fillUniform( c.initial->data(), c.initial->size(),
                                          system.random_system_amplitude, seed );
        }
        ++seed;
    }
}

/**
 * @brief Uploads the initial-condition host vectors of a level into its device state and fills the halos.
 * @param[in,out] solver [Solver&] Solver whose dispatcher launches the halo exchange.
 * @param[in] level [int] Refinement level whose state components are uploaded; 0 is the base grid.
 * @note A static ghost halo is filled once here, in both the current and the step buffer, because the plan never refreshes it.
 */
void uploadInitialState( Solver& solver, int level ) {
    const SystemParameters::KernelParameters& lp = solver.levelParameters( level );
    solver.dispatcher().setRecordingLevel( level );
    for ( const MatrixContainer::StateComponent& c : solver.levelMatrix( level ).components() ) {
        c.current->setTo( *c.initial );
        c.current->hostToDeviceSync();
        solver.dispatcher().synchronizeHalos( 0, c.current->getSubgridDevicePtrs(), c.current->deviceElemType() );
        if ( c.buffer && staticGhostHalos( lp ) ) {
            c.buffer->setTo( *c.initial );
            c.buffer->hostToDeviceSync();
            solver.dispatcher().synchronizeHalos( 0, c.buffer->getSubgridDevicePtrs(), c.buffer->deviceElemType() );
        }
    }
    solver.dispatcher().setRecordingLevel( 0 );
}

}

void Solver::initializeMatricesFromSystem() {
    PHOENIX::print::info( "-------------------- Initializing Host and Device Matrices ------------------------", PHOENIX::print::Style::Bold );

    const bool is_ssfm = system.iterator == "SSFM";
    const bool use_fft = system.fftScheduled() or is_ssfm;
    constructLevelMatrices( *this, matrix, system.p, use_fft, not system.disableRender );
    if ( is_ssfm ) {
        const SpectralGrid grid = spectralGrid( system.p.boundary_x, system.p.boundary_y, system.p.N_c, system.p.N_r );
        if ( grid.extended() ) matrix.constructSpectralScratch( size_t( grid.cols ) * grid.rows );
    }

    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        PHOENIX::print::debug( "State component '" + c.name + "'" + ( c.normalize ? " [normalize]" : "" ) +
                               ( c.has_fft ? " [fft]" : "" ) );
    }

    initializeHaloMap();

    PHOENIX::print::info( "Initializing Host Matrices..." );

    reinitializeEnvelopeMatrices( *this );

    if ( system.randomly_initialize_system )
        randomizeInitialState( *this, matrix, system.p );
    uploadInitialState( *this, 0 );
}

bool Solver::levelEnvelopeSlot( const System::EnvelopeSlot& slot ) const {
    if ( !slot.envelope || slot.envelope->size() == 0 ) return false;
    const System::KernelBlock* compute = System::activeDocument().kernel( System::KernelKind::Compute );
    return compute && std::find( compute->identifiers.begin(), compute->identifiers.end(), slot.name ) != compute->identifiers.end();
}

void Solver::fillLevelEnvelopes( const std::string& slot_name ) {
    if ( !level_transfer_ ) return;
    const Zones::PatchHierarchy& hierarchy = level_transfer_->hierarchy();
    const Envelope::Dimensions grid{ system.p.N_c, system.p.N_r, system.p.L_x, system.p.L_y, system.p.dx, system.p.dy };

    for ( const System::EnvelopeSlot& slot : system.envelope_registry.slots() ) {
        if ( !slot_name.empty() && slot.name != slot_name ) continue;
        if ( !levelEnvelopeSlot( slot ) ) continue;
        for ( int l = 1; std::size_t( l ) < hierarchy.levels().size(); ++l ) {
            const Zones::LevelAtlas& atlas = hierarchy.levels()[std::size_t( l )];
            Envelope::Dimensions dim{ Type::uint32( atlas.width ), Type::uint32( atlas.height ), grid.L_x, grid.L_y, grid.dx, grid.dy };
            dim.cell_gx = atlas.cell_gx.data();
            dim.cell_gy = atlas.cell_gy.data();
            dim.level = l;
            dim.grid_N_c = grid.N_c;
            dim.grid_N_r = grid.N_r;

            MatrixContainer::SlotHandle h = levelMatrix( l ).handleFor( slot.name );
            if ( h.tagged ) continue;
            dispatcher().setRecordingLevel( l );
            const auto upload = [&]( auto& m ) {
                for ( Type::uint32 g = 0; g < m.matrixCount(); ++g ) {
                    slot.envelope->prepareCache( filehandler, grid );
                    slot.envelope->calculate( m.getHostPtr( g ), int( g ), dim, 0.0, true, system.p.t );
                    m.hostToDeviceSync( g );
                    dispatcher().synchronizeHalos( 0, m.getSubgridDevicePtrs( g ), m.deviceElemType() );
                }
            };
            if ( h.real_mat ) upload( *h.real_mat );
            else if ( h.complex_mat ) upload( *h.complex_mat );
            dispatcher().setRecordingLevel( 0 );
        }
    }
}

namespace {

/**
 * @brief Names of the state components whose initial state is the evaluation of envelopes.
 * A component qualifies when at least one envelope slot feeds it (`& init envelope` / `& init copy`), no term of those envelopes is
 * file-loaded (a file is only known on the base grid) and the base state is not seeded with `--initRandom`, which adds noise to the
 * envelope values that exists on the base grid only.
 * @param[in] solver [const Solver&] Solver whose registry, envelopes and run settings are read.
 * @return [std::set<std::string>] Qualifying state component names; every other component keeps the interpolation of the base state.
 */
std::set<std::string> envelopeInitializedComponents( const Solver& solver ) {
    std::set<std::string> names;
    const auto& system = solver.system;
    if ( system.randomly_initialize_system ) return names;
    std::set<std::string> excluded;
    for ( const System::EnvelopeSlot& slot : system.envelope_registry.slots() ) {
        if ( !slot.envelope || slot.envelope->size() == 0 ) continue;
        const bool from_file = std::any_of( slot.envelope->load_path.begin(), slot.envelope->load_path.end(),
                                            []( const std::string& path ) { return !path.empty(); } );
        for ( const MatrixContainer::StateComponent& c : solver.matrix.components() ) {
            const System::MatrixSlot* ms = solver.matrix.registry().slot( c.name );
            if ( !c.initial || !ms ) continue;
            for ( const System::InitLayer& l : ms->init )
                if ( ( l.kind == System::InitKind::Envelope || l.kind == System::InitKind::Copy ) && l.arg == slot.matrix ) {
                    names.insert( c.name );
                    if ( from_file ) excluded.insert( c.name );
                    break;
                }
        }
    }
    for ( const std::string& name : excluded ) names.erase( name );
    return names;
}

/**
 * @brief Evaluates the initial-state envelopes of the given components on every cell of a refined level.
 * The same envelope sums as the base (uploadEnvelopeSlot(): registry order, the first envelope of a component replaces, the following
 * ones add, temporal profiles not applied) are evaluated with the level's cell map, so every used cell, ring included, holds the
 * analytic value at its own position and an unused cell holds zero.
 * @param[in,out] solver [Solver&] Solver whose level container receives the values in its initial-condition host vectors.
 * @param[in] level [int] Refined level `>= 1`.
 * @param[in] atlas [const Zones::LevelAtlas&] Atlas of the level (size and cell map).
 * @param[in] components [const std::set<std::string>&] Components to evaluate, see envelopeInitializedComponents().
 */
void evaluateLevelInitialState( Solver& solver, int level, const Zones::LevelAtlas& atlas, const std::set<std::string>& components ) {
    auto& system = solver.system;
    Envelope::Dimensions dim{ Type::uint32( atlas.width ), Type::uint32( atlas.height ), system.p.L_x, system.p.L_y, system.p.dx, system.p.dy };
    dim.cell_gx = atlas.cell_gx.data();
    dim.cell_gy = atlas.cell_gy.data();
    dim.level = level;
    dim.grid_N_c = system.p.N_c;
    dim.grid_N_r = system.p.N_r;

    std::set<std::string> cleared;
    for ( const System::EnvelopeSlot& slot : system.envelope_registry.slots() ) {
        if ( !slot.envelope || slot.envelope->size() == 0 ) continue;
        for ( const MatrixContainer::StateComponent& c : solver.levelMatrix( level ).components() ) {
            if ( !components.count( c.name ) ) continue;
            const System::MatrixSlot* ms = solver.matrix.registry().slot( c.name );
            if ( !ms ) continue;
            const bool fed = std::any_of( ms->init.begin(), ms->init.end(), [&]( const System::InitLayer& l ) {
                return ( l.kind == System::InitKind::Envelope || l.kind == System::InitKind::Copy ) && l.arg == slot.matrix;
            } );
            if ( !fed ) continue;
            slot.envelope->calculate( system.filehandler, c.initial->data(), Envelope::AllGroups, dim, 0.0,
                                      cleared.insert( c.name ).second, 0.0, false );
        }
    }
}

}

namespace {

/**
 * @brief Rebuilds a validated hierarchy with the halos the solver chose for its matrices.
 * @param[in] solver [const Solver&] Solver whose `system.p.halo_size` is the halo of the base and of every atlas.
 * @param[in] validated [const Zones::PatchHierarchy&] Hierarchy built by Zones::validateZones() (halos 0).
 * @return [std::shared_ptr<const Zones::PatchHierarchy>] Hierarchy whose tables carry the flat indices of the solver's matrices.
 */
std::shared_ptr<const Zones::PatchHierarchy> withSolverHalos( const Solver& solver, const Zones::PatchHierarchy& validated ) {
    Zones::HierarchyConfig config = validated.config();
    config.base_halo = config.atlas_halo = int( solver.system.p.halo_size );
    return std::make_shared<const Zones::PatchHierarchy>( config, validated.zones() );
}

}

void Solver::checkZoneSupport() const {
    const auto refuse = [&]( const std::string& what ) {
        throw std::runtime_error( "--zone: " + what + ". Remove it or the zones." );
    };
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() )
        if ( levelEnvelopeSlot( s ) && s.envelope->chainNeedsHost() )
            refuse( "the envelope '" + s.name + "' is re-evaluated on the host every step (its time dependence does not factor out and a file-loaded or formula component prevents device compute); refined levels do not support that" );
    if ( system.evaluateStochastic() ) refuse( "refined levels do not support stochastic noise" );
    if ( system.use_adaptive_timestep ) refuse( "refined levels do not support adaptive time stepping" );
    if ( system.use_imaginary_time && system.imag_time_amplitude != 0.0 ) refuse( "refined levels do not support imaginary time" );
    if ( system.iterator == "SSFM" ) refuse( "refined levels do not support the SSFM scheme (its global FFT step cannot run on a level atlas)" );
    if ( system.p.subgrids_columns * system.p.subgrids_rows > 1 ) {
        const std::string layout = std::to_string( system.p.subgrids_columns ) + "x" + std::to_string( system.p.subgrids_rows );
        throw std::runtime_error( system.subgrids_explicit
            ? "--zone: the base grid must use a single subgrid (got " + layout + "); drop the explicit subgrid layout."
            : "--zone: the autotuner split the base grid into " + layout + " subgrids; start the run with the zones or add `subgrid 1 1` to `--solver` (for example `--solver rk4 subgrid 1 1`)." );
    }
}

void Solver::createZoneLevels( const std::shared_ptr<const Zones::PatchHierarchy>& hierarchy, const std::set<std::string>& envelope_initialized ) {
    const int levels = int( hierarchy->levels().size() ) - 1;

    refined_levels_.reserve( std::size_t( levels ) );
    for ( int l = 1; l <= levels; ++l ) {
        const Zones::LevelAtlas& atlas = hierarchy->levels()[std::size_t( l )];
        SystemParameters::KernelParameters lp = system.p;
        const Type::real scale = Type::real( Type::uint32( 1 ) << l );
        lp.N_c = Type::uint32( atlas.width );
        lp.N_r = Type::uint32( atlas.height );
        lp.N2 = lp.N_c * lp.N_r;
        lp.subgrids_columns = lp.subgrids_rows = 1;
        lp.dx = system.p.dx / scale;
        lp.dy = system.p.dy / scale;
        lp.dV = lp.dx * lp.dy;
        lp.L_x = lp.dx * Type::real( lp.N_c - 1 );
        lp.L_y = lp.dy * Type::real( lp.N_r - 1 );
        lp.one_over_dx2 = Type::real( 1.0 ) / ( lp.dx * lp.dx );
        lp.one_over_dy2 = Type::real( 1.0 ) / ( lp.dy * lp.dy );
        lp.m2_over_dx2_p_dy2 = Type::real( -2.0 ) * ( lp.one_over_dx2 + lp.one_over_dy2 );
        lp.boundary_x = BoundarySpec{};
        lp.boundary_y = BoundarySpec{};
        lp.periodic_boundary_x = lp.periodic_boundary_y = false;
        deriveSubgridGeometry( lp );
        refined_levels_.push_back( lp );
        refined_matrices_.push_back( std::make_unique<MatrixContainer>() );
    }
    syncRefinedLevelTimes();

    for ( int l = 1; l <= levels; ++l ) {
        constructLevelMatrices( *this, levelMatrix( l ), levelParameters( l ), false, false, true );
        initializeHaloMap( l );
        evaluateLevelInitialState( *this, l, hierarchy->levels()[std::size_t( l )], envelope_initialized );
        uploadInitialState( *this, l );
    }

    const DSL::VectorType osc_type = system.precision == DSL::PrecisionCeiling::FP64
                                         ? DSL::VectorType::Complex64
                                         : DSL::VectorType::Complex32;
    for ( auto& ta : dev_temporal_amplitudes ) {
        ta.levels.resize( std::size_t( levels ) + 1 );
        for ( auto& slices : ta.levels ) {
            slices.amp.setElementType( osc_type );
            slices.amp_next.setElementType( osc_type );
        }
    }

    level_transfer_ = std::make_unique<LevelTransfer>( *this, hierarchy );
    level_env_cells_.clear();
    level_env_cells_.resize( std::size_t( levels ) );
    for ( int l = 1; l <= levels; ++l ) {
        const Zones::LevelAtlas& atlas = hierarchy->levels()[std::size_t( l )];
        const int stride = atlas.width + 2 * atlas.halo;
        std::vector<std::int32_t> cells( std::size_t( stride ) * std::size_t( atlas.height + 2 * atlas.halo ) * 2, -1 );
        for ( int y = 0; y < atlas.height; ++y )
            for ( int x = 0; x < atlas.width; ++x ) {
                const std::size_t flat = std::size_t( atlas.flat( x, y ) ) * 2;
                cells[flat] = atlas.cell_gx[std::size_t( y ) * std::size_t( atlas.width ) + std::size_t( x )];
                cells[flat + 1] = atlas.cell_gy[std::size_t( y ) * std::size_t( atlas.width ) + std::size_t( x )];
            }
        TaggedDeviceBuffer& buffer = level_env_cells_[std::size_t( l - 1 )];
        buffer.construct( dispatcher(), DSL::VectorType::Int32, cells.size(), "env_cells", BufferPersistence::PersistentDevice );
        buffer.fromHost( cells.data(), cells.size() * sizeof( std::int32_t ) );
    }
    fillLevelEnvelopes();
}

void Solver::initializeZoneLevels() {
    refined_levels_.clear();
    refined_matrices_.clear();
    level_display_.clear();
    level_transfer_.reset();
    if ( !system.zone_hierarchy ) return;

    checkZoneSupport();
    const auto hierarchy = withSolverHalos( *this, *system.zone_hierarchy );
    const std::set<std::string> envelope_initialized = envelopeInitializedComponents( *this );
    createZoneLevels( hierarchy, envelope_initialized );
    level_transfer_->initializeFromParent( envelope_initialized );
    initial_zones_ = system.zones;
    initial_level_cores_ = captureLevelCores();
    const int levels = int( hierarchy->levels().size() ) - 1;
    PHOENIX::print::info( "Refinement zones: " + std::to_string( levels ) + " refined level(s), " + std::to_string( system.zones.size() ) +
                          " zone(s); one superstep is " + std::to_string( ( std::size_t( 1 ) << ( 2 * ( levels + 1 ) ) ) / 3 ) + " level steps." );
}

void Solver::setZones( const std::vector<Zones::Zone>& requested ) {
    const std::vector<Zones::Zone> list = SystemParameters::mergeZones( requested, system.zoneGrid() );
    if ( list == system.zones ) return;

    const std::shared_ptr<const Zones::PatchHierarchy> validated = Zones::validateZones( list, system.zoneGrid(), system.zoneRules() );
    if ( validated ) checkZoneSupport();
    const std::shared_ptr<const Zones::PatchHierarchy> hierarchy = validated ? withSolverHalos( *this, *validated ) : nullptr;

    dispatcher().synchronizeDevice();
    dispatcher().resetRefinedLevels();

    auto previous_params = std::move( refined_levels_ );
    auto previous_matrices = std::move( refined_matrices_ );
    auto previous_transfer = std::move( level_transfer_ );
    auto previous_cells = std::move( level_env_cells_ );
    refined_levels_.clear();
    refined_matrices_.clear();
    level_transfer_.reset();
    level_env_cells_.clear();
    const std::size_t previous_amplitude_levels = dev_temporal_amplitudes.empty() ? 1 : dev_temporal_amplitudes.front().levels.size();
    try {
        if ( hierarchy ) {
            createZoneLevels( hierarchy, {} );
            level_transfer_->carryOver( previous_transfer ? &previous_transfer->hierarchy() : nullptr, previous_matrices );
        } else {
            for ( auto& ta : dev_temporal_amplitudes ) ta.levels.resize( 1 );
        }
    } catch ( ... ) {
        refined_levels_ = std::move( previous_params );
        refined_matrices_ = std::move( previous_matrices );
        level_transfer_ = std::move( previous_transfer );
        level_env_cells_ = std::move( previous_cells );
        for ( auto& ta : dev_temporal_amplitudes ) ta.levels.resize( previous_amplitude_levels );
        throw;
    }

    system.zones = list;
    system.zone_hierarchy = validated;
    level_display_.clear();
    DeviceMatrixBase::state_generation.fetch_add( 1, std::memory_order_relaxed );
    dispatcher().jit().invalidate();
    dispatcher().invalidate();
    PHOENIX::print::info( hierarchy ? "Refinement zones changed: " + std::to_string( list.size() ) + " zone(s), " +
                                          std::to_string( hierarchy->levels().size() - 1 ) + " refined level(s)."
                                    : std::string( "Refinement zones removed." ) );
}

void Solver::reinterpolateLevels() {
    if ( !level_transfer_ ) return;
    dispatcher().synchronizeDevice();
    dispatcher().resetRefinedLevels();
    level_transfer_->initializeFromParent();
    level_display_.clear();
    DeviceMatrixBase::state_generation.fetch_add( 1, std::memory_order_relaxed );
}

void Solver::restoreInitialLevels() {
    if ( !level_transfer_ ) return;
    applyLevelCores( initial_level_cores_ );
}

void Solver::dumpLevels() {
    if ( !level_transfer_ ) return;
    const Zones::PatchHierarchy& hierarchy = level_transfer_->hierarchy();
    for ( std::size_t i = 0; i < refined_levels_.size(); ++i ) {
        const SystemParameters::KernelParameters& lp = refined_levels_[i];
        const Zones::LevelAtlas& atlas = hierarchy.levels()[i + 1];
        MatrixContainer& m = *refined_matrices_[i];
        const PHOENIX::FileHandler::Header header( lp.L_x, lp.L_y, lp.dx, lp.dy, system.p.t );
        for ( const MatrixContainer::StateComponent& c : m.components() ) {
            const System::MatrixSlot* slot = m.registry().slot( c.name );
            const std::string name = "level" + std::to_string( i + 1 ) + "_" + ( slot ? slot->output_name : c.name );
            Type::host_vector<Type::complex> buffer = c.current->extractRegion( 0, 0, lp.N_c, lp.N_r, 1, 1, 0 );
            filehandler.outputMatrixToFile( buffer.data(), 0, lp.N_c, 0, lp.N_r, lp.N_c, lp.N_r, 1u, header, name, "npy", -1 );
        }
        std::ofstream blocks( std::filesystem::path( filehandler.outputPath ) / ( "level" + std::to_string( i + 1 ) + "_blocks.txt" ) );
        blocks << "level " << atlas.level << "\natlas_width " << atlas.width << "\natlas_height " << atlas.height << "\nring "
               << hierarchy.config().ring << "\ndx " << atlas.dx << "\ndy " << atlas.dy << "\ncells_x " << atlas.nx << "\ncells_y " << atlas.ny
               << "\n# zone ox oy w h gx0 gy0 (core of block = [ox + ring, ox + ring + w) x [oy + ring, oy + ring + h) in atlas cells)\n";
        for ( const Zones::AtlasBlock& b : atlas.blocks )
            blocks << b.zone << ' ' << b.ox << ' ' << b.oy << ' ' << b.w << ' ' << b.h << ' ' << b.gx0 << ' ' << b.gy0 << '\n';
    }
}

Output::PatchSet Solver::capturePatchSet( const std::string& matrix_name ) {
    Output::PatchSet set;
    if ( !level_transfer_ ) return set;
    const Zones::PatchHierarchy& hierarchy = level_transfer_->hierarchy();
    const int ring = hierarchy.config().ring;
    set.t = system.p.t;
    for ( std::size_t i = 0; i < refined_levels_.size(); ++i ) {
        const SystemParameters::KernelParameters& lp = refined_levels_[i];
        const Zones::LevelAtlas& atlas = hierarchy.levels()[i + 1];
        MatrixContainer& m = *refined_matrices_[i];
        const MatrixContainer::StateComponent* component = nullptr;
        for ( const MatrixContainer::StateComponent& c : m.components() )
            if ( c.name == matrix_name ) component = &c;
        if ( !component ) continue;
        const Type::host_vector<Type::complex> buffer = component->current->extractRegion( 0, 0, lp.N_c, lp.N_r, 1, 1, 0 );
        const double factor = double( 1L << atlas.level );
        for ( const Zones::AtlasBlock& b : atlas.blocks ) {
            const Zones::Zone& zone = hierarchy.zones()[std::size_t( b.zone )];
            Output::PatchBlock block;
            block.level = atlas.level;
            block.zone = b.zone;
            block.bx0 = zone.x0;
            block.by0 = zone.y0;
            block.bx1 = zone.x1;
            block.by1 = zone.y1;
            block.gx0 = b.gx0;
            block.gy0 = b.gy0;
            block.w = std::size_t( b.w );
            block.h = std::size_t( b.h );
            block.dx = atlas.dx;
            block.dy = atlas.dy;
            block.x_origin = -0.5 * system.p.L_x + ( ( double( b.gx0 ) + 0.5 ) / factor - 0.5 ) * system.p.dx;
            block.y_origin = -0.5 * system.p.L_y + ( ( double( b.gy0 ) + 0.5 ) / factor - 0.5 ) * system.p.dy;
            block.data.reserve( block.w * block.h );
            for ( int r = 0; r < b.h; ++r ) {
                const Type::complex* row = buffer.data() + std::size_t( b.oy + ring + r ) * std::size_t( lp.N_c ) + std::size_t( b.ox + ring );
                block.data.insert( block.data.end(), row, row + b.w );
            }
            set.blocks.push_back( std::move( block ) );
        }
    }
    return set;
}

void Solver::queueZonePatches( const std::string& matrix_name, const std::string& file_name, const std::string& format, int precision ) {
    Output::PatchSet set = capturePatchSet( matrix_name );
    if ( set.blocks.empty() ) return;
    filehandler.queuePatches( std::move( set ), file_name, format, precision );
}

std::map<std::string, Output::PatchSet> Solver::captureLevelCores() {
    std::map<std::string, Output::PatchSet> cores;
    if ( refined_matrices_.empty() ) return cores;
    for ( const MatrixContainer::StateComponent& c : refined_matrices_.front()->components() ) {
        Output::PatchSet set = capturePatchSet( c.name );
        if ( !set.blocks.empty() ) cores.emplace( c.name, std::move( set ) );
    }
    return cores;
}

void Solver::applyLevelCores( const std::map<std::string, Output::PatchSet>& cores ) {
    if ( !level_transfer_ ) throw std::runtime_error( "the run has no refinement zones to receive the level cores" );
    const Zones::PatchHierarchy& hierarchy = level_transfer_->hierarchy();
    const int ring = hierarchy.config().ring;

    for ( const auto& [name, set] : cores ) {
        std::size_t next = 0;
        for ( std::size_t level = 1; level < hierarchy.levels().size(); ++level )
            for ( const Zones::AtlasBlock& b : hierarchy.levels()[level].blocks ) {
                const Zones::Zone& zone = hierarchy.zones()[std::size_t( b.zone )];
                const Output::PatchBlock* have = next < set.blocks.size() ? &set.blocks[next] : nullptr;
                ++next;
                if ( !have || have->level != int( level ) || have->zone != b.zone || have->bx0 != zone.x0 || have->by0 != zone.y0 || have->bx1 != zone.x1 ||
                     have->by1 != zone.y1 || have->gx0 != b.gx0 || have->gy0 != b.gy0 || have->w != std::size_t( b.w ) || have->h != std::size_t( b.h ) ||
                     have->data.size() != have->w * have->h )
                    throw std::runtime_error( "the level cores of '" + name + "' were written for other refinement zones than the run's (first difference at level " +
                                              std::to_string( level ) + ", zone " + std::to_string( b.zone ) + ")" );
            }
        if ( next != set.blocks.size() )
            throw std::runtime_error( "the level cores of '" + name + "' hold " + std::to_string( set.blocks.size() ) + " blocks, the run's refinement zones have " + std::to_string( next ) );
    }

    dispatcher().synchronizeDevice();
    dispatcher().resetRefinedLevels();
    for ( std::size_t i = 0; i < refined_levels_.size(); ++i ) {
        const SystemParameters::KernelParameters& lp = refined_levels_[i];
        const Zones::LevelAtlas& atlas = hierarchy.levels()[i + 1];
        for ( const MatrixContainer::StateComponent& c : refined_matrices_[i]->components() ) {
            const auto found = cores.find( c.name );
            if ( found == cores.end() ) continue;
            Type::host_vector<Type::complex> host( std::size_t( lp.N_c ) * std::size_t( lp.N_r ), Type::complex( 0.0, 0.0 ) );
            for ( const Output::PatchBlock& block : found->second.blocks ) {
                if ( block.level != atlas.level ) continue;
                const Zones::AtlasBlock& b = *std::find_if( atlas.blocks.begin(), atlas.blocks.end(), [&]( const Zones::AtlasBlock& a ) { return a.zone == block.zone; } );
                for ( std::size_t r = 0; r < block.h; ++r )
                    std::copy( block.data.begin() + std::ptrdiff_t( r * block.w ), block.data.begin() + std::ptrdiff_t( ( r + 1 ) * block.w ),
                               host.begin() + std::ptrdiff_t( ( std::size_t( b.oy + ring ) + r ) * std::size_t( lp.N_c ) + std::size_t( b.ox + ring ) ) );
            }
            c.current->setFromHost( host );
            if ( c.buffer ) c.buffer->setFromHost( host );
        }
    }
    level_transfer_->fillLevels();
    level_display_.clear();
    DeviceMatrixBase::state_generation.fetch_add( 1, std::memory_order_relaxed );
}

namespace {

/**
 * @brief Uploads one declared envelope slot into whatever target it declares.
 * The slot's target depends on the declaration: an `& envelope` matrix is evaluated per group
 * into that matrix, a state that declares `& init envelope` / `& init copy` receives the values
 * as its initial-condition host vector, and an `fft mask` target is written into its full-grid
 * tagged buffer and shifted. The tagged buffer lives in the runtime element type, so the host
 * fp64 values are converted explicitly; a raw fromHost() would reinterpret doubles as floats and
 * the FFT filter would then multiply garbage every step. The shifted mask is also mirrored into
 * the display matrix, because syncDisplayMatrices() copies the display mask back into the tagged
 * filter buffer and an unset display would clobber it. A device-computed slot is deliberately not
 * materialized: its kernel inlines the envelope, so the matrix is only a display target. A
 * host-refreshed chain (`Envelope::chainNeedsHost()`) is evaluated at the current time with its
 * temporal factors folded in; every other chain takes the ordinary cached or inline path. Initial
 * conditions and FFT masks never apply temporal profiles: a temporal chain is evaluated there with
 * every temporal factor 1, matching the spatial part `S` a separable chain or an add envelope yields.
 * @param[in,out] solver [Solver&] Solver whose matrices and host vectors receive the slot's values.
 * @param[in] slot [const System::EnvelopeSlot&] Envelope slot to evaluate.
 * @param[in,out] cleared [std::set<std::string>&] Names already cleared on this pass; the insert decides whether this write
 * replaces the target or accumulates onto it.
 * @param[in] initial_pass [bool] false on the per-step host chain refresh, where state initial conditions must
 * not be touched again.
 */
void uploadEnvelopeSlot( Solver& solver, const System::EnvelopeSlot& slot,
                         std::set<std::string>& cleared, bool initial_pass = true ) {
    auto& system = solver.system;
    auto& matrix = solver.matrix;
    Envelope* env = slot.envelope;
    if ( !env || env->size() == 0 ) return;

    const Envelope::Dimensions dim{ system.p.N_c, system.p.N_r, system.p.L_x, system.p.L_y, system.p.dx, system.p.dy };

    env->prepareCache( system.filehandler, dim );

    const LaunchShape shift_shape = solver.getLaunchParameters( system.p.N_c, system.p.N_r );
    auto shift = [&]( const char* name, void* data ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::FftShift;
        KernelRuntime::MatrixBindings m;
        m.emplace( "data", DSL::SlangBuffer{ data, size_t( system.p.N_c ) * system.p.N_r } );
        solver.dispatcher().jit().launch( key, m, 0, shift_shape, name, 0, 0 );
    };

    const std::string& n = slot.matrix;

    bool handled_state = false;
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( !initial_pass ) break;
        if ( !c.initial ) continue;
        const System::MatrixSlot* ms = matrix.registry().slot( c.name );
        if ( !ms ) continue;
        bool refs = false;
        for ( const System::InitLayer& l : ms->init )
            if ( ( l.kind == System::InitKind::Envelope || l.kind == System::InitKind::Copy ) && l.arg == n ) {
                refs = true;
                break;
            }
        if ( !refs ) continue;
        env->calculate( system.filehandler, c.initial->data(), Envelope::AllGroups,
                        dim, 0.0, cleared.insert( c.name ).second, 0.0, false );
        handled_state = true;
    }
    if ( handled_state ) return;

    MatrixContainer::SlotHandle h = matrix.handleFor( n );

    if ( h.tagged ) {
        if ( h.tagged->count() == 0 ) return;
        const size_t N = size_t( system.p.N_c ) * system.p.N_r;
        Type::host_vector<Type::real> buffer( N, 1.0 );
        env->calculate( system.filehandler, buffer.data(), Envelope::AllGroups,
                        dim, 1.0,
                        cleared.insert( n ).second, 0.0, false );
        const DSL::VectorType elem = h.tagged->elem();
        std::vector<unsigned char> dev( N * DSL::vectorTypeSize( elem ) );
        switch ( elem ) {
            case DSL::VectorType::Float64:
                std::memcpy( dev.data(), buffer.data(), N * sizeof( double ) );
                break;
            case DSL::VectorType::Float32: {
                auto* out = reinterpret_cast<float*>( dev.data() );
                for ( size_t i = 0; i < N; ++i ) out[i] = static_cast<float>( buffer[i] );
                break;
            }
            case DSL::VectorType::Float16: {
                auto* out = reinterpret_cast<half_t*>( dev.data() );
                for ( size_t i = 0; i < N; ++i ) out[i] = halfFromFloat( static_cast<float>( buffer[i] ) );
                break;
            }
            default:
                break;
        }
        h.tagged->fromHost( dev.data(), dev.size() );
        shift( "FFT Shift", h.tagged->devicePtr() );
        if ( h.real_mat && h.real_mat->getTotalSize() == N ) {
            std::vector<unsigned char> back( N * DSL::vectorTypeSize( elem ) );
            h.tagged->toHost( back.data() );
            Type::real* host = h.real_mat->getHostPtr( 0 );
            for ( size_t i = 0; i < N; ++i ) {
                switch ( elem ) {
                    case DSL::VectorType::Float64:
                        host[i] = reinterpret_cast<const double*>( back.data() )[i];
                        break;
                    case DSL::VectorType::Float32:
                        host[i] = reinterpret_cast<const float*>( back.data() )[i];
                        break;
                    case DSL::VectorType::Float16:
                        host[i] = halfToFloat( reinterpret_cast<const half_t*>( back.data() )[i] );
                        break;
                    default:
                        break;
                }
            }
            h.real_mat->hostToDeviceSync( 0 );
        }
        return;
    }

    if ( env->chainNeedsHost() ) {
        if ( h.real_mat ) {
            env->calculate( system.filehandler, h.real_mat->getHostPtr( 0 ), 0, dim, 0.0, true, system.p.t );
            h.real_mat->hostToDeviceSync( 0 );
            solver.dispatcher().synchronizeHalos( 0, h.real_mat->getSubgridDevicePtrs( 0 ), h.real_mat->deviceElemType() );
        } else if ( h.complex_mat ) {
            env->calculate( system.filehandler, h.complex_mat->getHostPtr( 0 ), 0, dim, 0.0, true, system.p.t );
            h.complex_mat->hostToDeviceSync( 0 );
            solver.dispatcher().synchronizeHalos( 0, h.complex_mat->getSubgridDevicePtrs( 0 ), h.complex_mat->deviceElemType() );
        }
        return;
    }

    if ( env->resolvedComputeMode() == Envelope::ComputeMode::Device ) {
        const System::MatrixDecl* md = System::activeDocument().matrix( slot.name );
        DSL::EnvSlotSpec probe;
        if ( md && System::envelopeComputeSpec( *env, slot.name, md->types, system.precision, probe ) ) {
            bool any_cached = false;
            for ( const DSL::EnvLayerSpec& l : probe.layers )
                if ( !l.inline_layer ) any_cached = true;
            if ( !any_cached ) {
                if ( h.real_mat ) h.real_mat->zeroDevice();
                else if ( h.complex_mat ) h.complex_mat->zeroDevice();
                return;
            }
        }
    }
    if ( fillEnvelopeOnDevice( solver, slot ) ) return;

    const bool clear = cleared.insert( n ).second;
    auto uploadReal = [&]( DeviceMatrix<Type::real>& m ) {
        const Type::uint32 groups = m.matrixCount();
        for ( Type::uint32 g = 0; g < groups; g++ ) {
            env->calculate( system.filehandler, m.getHostPtr( g ), (int)g, dim, 0.0, clear );
            m.hostToDeviceSync( g );
            solver.dispatcher().synchronizeHalos( 0, m.getSubgridDevicePtrs( g ), m.deviceElemType() );
        }
    };
    auto uploadComplex = [&]( DeviceMatrix<Type::complex>& m ) {
        const Type::uint32 groups = m.matrixCount();
        for ( Type::uint32 g = 0; g < groups; g++ ) {
            env->calculate( system.filehandler, m.getHostPtr( g ), (int)g, dim, 0.0, clear );
            m.hostToDeviceSync( g );
            solver.dispatcher().synchronizeHalos( 0, m.getSubgridDevicePtrs( g ), m.deviceElemType() );
        }
    };

    if ( h.real_mat ) { uploadReal( *h.real_mat ); return; }
    if ( h.complex_mat ) { uploadComplex( *h.complex_mat ); return; }
}

}

void reinitializeEnvelopeMatrices( Solver& solver ) {
    auto& system = solver.system;

    std::set<std::string> cleared;
    for ( const System::EnvelopeSlot& slot : system.envelope_registry.slots() ) {
        if ( !slot.envelope || slot.envelope->size() == 0 ) {
            for ( const System::MatrixSlot& ms : solver.matrix.registry().slots() )
                if ( ms.fft_mask && *ms.fft_mask == slot.name )
                    PHOENIX::print::debug( "No fft mask provided for '" + slot.name + "' — filter skipped.", PHOENIX::print::Style::Secondary );
            continue;
        }
        if ( slot.envelope->resolvedComputeMode() == Envelope::ComputeMode::Device ) {
            const System::MatrixDecl* m = System::activeDocument().matrix( slot.name );
            DSL::EnvSlotSpec probe;
            if ( !m || !System::envelopeComputeSpec( *slot.envelope, slot.name, m->types, system.precision, probe ) )
                PHOENIX::print::warn( "Envelope '" + slot.name
                                      + "' requested device compute but uses a file-loaded or formula term; keeping the cached path." );
        }
        if ( slot.envelope->chainNeedsHost() )
            PHOENIX::print::warn( "Envelope '" + slot.name
                                  + "': the operator chain's time dependence does not factor out and a file-loaded "
                                    "or formula component prevents device compute, so it is re-evaluated on the host every step "
                                    "(slow, and step batching is disabled)." );
        uploadEnvelopeSlot( solver, slot, cleared );
    }
}

void Solver::refreshHostEnvelopeChains() {
    for ( const System::EnvelopeSlot& slot : system.envelope_registry.slots() ) {
        if ( !slot.envelope || !slot.envelope->chainNeedsHost() ) continue;
        std::set<std::string> cleared;
        uploadEnvelopeSlot( *this, slot, cleared, false );
    }
}

void Solver::initializeHaloMap( int level ) {
    PHOENIX::print::info( "Initializing Halo Map..." );

    const SystemParameters::KernelParameters& lp = levelParameters( level );
    MatrixContainer& target = levelMatrix( level );
    const std::vector<int> halo_copies = buildHaloCopies( lp.subgrid_N_r, lp.subgrid_N_c,
                                                          lp.halo_size, lp.subgrids_columns,
                                                          lp.subgrids_rows );
    PHOENIX::print::debug( "Designated number of halo copy elements: "
                               + std::to_string( halo_copies.size() / kHaloCopyStride ),
                           PHOENIX::print::Style::Secondary );
    target.halo_map_host = halo_copies;
    target.halo_map.ensure( dispatcher(), DSL::VectorType::Int32, halo_copies.size(), "halo_map" );
    target.halo_map.fromHost( halo_copies.data(), halo_copies.size() * sizeof( int ) );
}

bool Solver::ensureMatrix( const std::string& name, int groups ) {
    if ( !matrix.ensure( name, groups ) )
        return false;

    std::vector<std::string> env_names;
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) env_names.push_back( s.name );
    matrix.buildEnvelopeBindings( env_names );

    parameters_are_dirty.store( true );
    PHOENIX::print::info( "Allocated matrix '" + name + "' on demand" );
    return true;
}

bool Solver::refreshGuardsAndReconcile() {
    const bool guards_changed = system.refreshGuards();

    std::map<std::string, int> envelope_groups;
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() )
        envelope_groups[s.name] = ( s.envelope ? s.envelope->groupSize() : 0 );

    std::vector<std::string> states_before;
    for ( const MatrixContainer::StateComponent& c : matrix.components() )
        states_before.push_back( c.name );
    std::vector<std::string> regen_before;
    for ( const MatrixContainer::RegenField& rf : matrix.regenFields() )
        regen_before.push_back( rf.name );

    bool alloc_changed = matrix.reconcileAllocation( system.guard_defines, envelope_groups );
    if ( system.fftScheduled() && matrix.ensureFft() ) alloc_changed = true;

    if ( !guards_changed && !alloc_changed ) return false;

    if ( alloc_changed ) {
        std::vector<std::string> env_names;
        for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) env_names.push_back( s.name );
        matrix.buildEnvelopeBindings( env_names );
    }

    reinitializeEnvelopeMatrices( *this );

    bool new_state = false;
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( std::find( states_before.begin(), states_before.end(), c.name ) == states_before.end() ) {
            new_state = true;
            break;
        }
    }
    if ( new_state ) {
        for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
            if ( std::find( states_before.begin(), states_before.end(), c.name ) != states_before.end() ) continue;
            if ( !c.initial || !c.current ) continue;
            c.current->setTo( *c.initial );
            c.current->hostToDeviceSync();
            if ( c.buffer ) {
                c.buffer->setTo( *c.initial );
                c.buffer->hostToDeviceSync();
            }
            dispatcher().synchronizeHalos( 0, c.current->getSubgridDevicePtrs(), c.current->deviceElemType() );
        }
    }

    if ( alloc_changed ) {
        for ( const MatrixContainer::RegenField& rf : matrix.regenFields() ) {
            if ( std::find( regen_before.begin(), regen_before.end(), rf.name ) != regen_before.end() ) continue;
            if ( rf.grid ) rf.grid->zeroDevice();
            if ( rf.full ) rf.full->zeroDevice();
        }
    }

    parameters_are_dirty.store( true );
    PHOENIX::print::info( "Structural change applied: re-emitting kernels"
                          + std::string( guards_changed ? " (guards changed)" : "" )
                          + std::string( alloc_changed ? " (matrices allocated)" : "" ) );
    return true;
}

}
