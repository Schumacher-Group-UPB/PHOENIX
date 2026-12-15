/**
 * @file kernel_emit.cpp
 * @brief Emits the DSL kernel for a KernelKey and fingerprints the context the emission depends on.
 *
 * Backend-neutral: the target and the precision ceiling are read from the runtime, never from a
 * backend header.
 */

#include "backend/kernel_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

#include "backend/detail/kernel_emitter.hpp"
#include "backend/dispatcher.hpp"
#include "backend/reduce_types.hpp"
#include "dsl/emitter.hpp"
#include "dsl/envelope_emitter.hpp"
#include "dsl/fused_emitter.hpp"
#include "dsl/hash.hpp"
#include "dsl/summation_emitter.hpp"
#include "solver/solver_access.hpp"
#include "solver/subgrid_geometry.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/envelope_compute.hpp"
#include "system/definition/kernel_binding.hpp"
#include "kernels_gen.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief The numeric map id the reduce_extrema_blocks DSL body branches on.
 * The ids are deliberately not the enum's storage order: they are the DSL body's contract and must
 * stay stable across renumbering here.
 * @param[in] m [KernelReduceMap] The pre-reduction map.
 * @return [int] 0 for |x|^2, 1 for Re, 2 for Im, 3 for |x|.
 */
int dslReduceMapId( KernelReduceMap m ) {
    switch ( m ) {
        case KernelReduceMap::Re:  return 1;
        case KernelReduceMap::Im:  return 2;
        case KernelReduceMap::Abs: return 3;
        case KernelReduceMap::Abs2: break;
        case KernelReduceMap::Sum:  break;
    }
    return 0;
}

/**
 * @brief `$T` expansion for the families that move or reduce elements: the element type itself.
 * @param[in] elem [KernelElem] The element type of the buffer.
 * @return [const char*] The DSL type list for the element type.
 */
const char* elementTypes( KernelElem elem ) {
    return elem == KernelElem::Real ? "float64 | float32 | float16"
                                    : "complex64 | complex32";
}

/**
 * @brief `$P` expansion for the reduce families: the real accumulator type for an element type.
 * @param[in] elem [KernelElem] The element type of the buffer.
 * @return [const char*] The DSL type list for the accumulator.
 */
const char* accumulatorTypes( KernelElem elem ) {
    return elem == KernelElem::Complex ? "float64 | float32"
                                       : "float64 | float32 | float16";
}

/**
 * @brief Bakes the active system's evaluated guard map into a variant as `#define <guard> 0|1`.
 * @param[in,out] defines [std::map<std::string, std::string>&] The define map to extend.
 * @param[in] guards [const std::map<std::string, int>&] The evaluated guard map of the active system.
 * @note A live feature toggle refreshes the map, which re-emits the kernel with the new defines;
 * an existing define is never overwritten.
 */
void mergeGuardDefines( std::map<std::string, std::string>& defines,
                        const std::map<std::string, int>& guards ) {
    for ( const auto& [name, value] : guards )
        if ( defines.find( name ) == defines.end() )
            defines[name] = std::to_string( value );
}

/**
 * @brief Canonical serialisation of the device-inline envelope specs of one variant.
 * Used as both the memo fingerprint component and the variant-group digest, so a cached<->device
 * toggle or a parameter edit can never be served a stale inline kernel as its async fallback.
 * Every spec field the envelope emitter reads is serialised (slot name and element type, per layer
 * the inline flag, per term the numbers, shape, charge, flags, behaviour, move and temporal
 * factors); `complex_family` is derived from the element type and therefore omitted.
 * @param[in] slots [const std::vector<DSL::EnvSlotSpec>&] The inline envelope specs.
 * @return [std::string] A string that differs whenever any field affecting the emitted source differs.
 */
std::string envSpecSignature( const std::vector<DSL::EnvSlotSpec>& slots ) {
    std::string s;
    char buf[48];
    const auto n = [&]( double v ) {
        std::snprintf( buf, sizeof( buf ), ";%.17g", v );
        s += buf;
    };
    for ( const DSL::EnvSlotSpec& slot : slots ) {
        s += slot.slot;
        s += '#';
        s += std::to_string( int( slot.elem ) );
        for ( const DSL::EnvLayerSpec& layer : slot.layers ) {
            s += layer.inline_layer ? "[i" : "[c";
            for ( const DSL::EnvTermSpec& t : layer.terms ) {
                n( t.amp ); n( t.width_x ); n( t.width_y ); n( t.x ); n( t.y );
                n( t.exponent ); n( t.k0_x ); n( t.k0_y );
                s += 's'; s += std::to_string( t.shape );
                s += 'm'; s += std::to_string( t.m );
                s += t.ring ? '1' : '0';
                s += t.normalize ? '1' : '0';
                s += t.outer_exponent ? '1' : '0';
                s += t.local ? '1' : '0';
                s += 'b'; s += std::to_string( t.behavior );
                s += 'v'; s += std::to_string( t.move.kind );
                n( t.move.p1 ); n( t.move.p2 ); n( t.move.p3 ); n( t.move.p4 );
                for ( const double p : t.move.points ) n( p );
                for ( const DSL::EnvTemporalSpec& ts : t.temporals ) {
                    s += 'T'; s += std::to_string( ts.kind );
                    n( ts.t0 ); n( ts.sigma ); n( ts.freq );
                }
                s += ',';
            }
            s += ']';
        }
        s += ';';
    }
    return s;
}

/**
 * @brief Bakes the strided-reduce selectors into @p cfg.
 * @param[in,out] cfg [DSL::EmitConfig&] The emit configuration to extend.
 * @param[in] key [const KernelKey&] The reduce key carrying `reduce_cols` and `reduce_stride`.
 * @note PHOENIX_REDUCE_STRIDED is always defined so the DSL body's `#if` always resolves; the
 * column and stride values are only emitted in the strided case.
 */
void bakeReduceStride( DSL::EmitConfig& cfg, const KernelKey& key ) {
    if ( key.reduce_cols > 0 && key.reduce_stride > 0 ) {
        cfg.flag_defines["PHOENIX_REDUCE_STRIDED"] = "1";
        cfg.flag_defines["PHOENIX_REDUCE_COLS"] = std::to_string( key.reduce_cols );
        cfg.flag_defines["PHOENIX_REDUCE_STRIDE"] = std::to_string( key.reduce_stride );
    } else {
        cfg.flag_defines["PHOENIX_REDUCE_STRIDED"] = "0";
    }
}

/**
 * @brief Bakes the min/max identity sentinels for the extrema and stats finish kernels.
 * Slang lexes an unsuffixed decimal as `float`, so an fp64 sentinel needs the `LF` suffix or it
 * overflows to infinity before the cast. No real value can exceed max() or fall below lowest(), so
 * the sentinel never pollutes a true min/max.
 * @param[in,out] cfg [DSL::EmitConfig&] The emit configuration to extend; its ceiling picks the width.
 */
void bakeRangeSentinels( DSL::EmitConfig& cfg ) {
    const bool wide = cfg.ceiling == DSL::PrecisionCeiling::FP64;
    const std::string lo = kernelLiteral( wide ? std::numeric_limits<double>::max()
                                               : std::numeric_limits<float>::max() );
    const std::string hi = kernelLiteral( wide ? std::numeric_limits<double>::lowest()
                                               : std::numeric_limits<float>::lowest() );
    cfg.bake_set["lo_init"] = wide ? lo + "LF" : lo;
    cfg.bake_set["hi_init"] = wide ? hi + "LF" : hi;
}

/**
 * @brief Builds the DSL source of one kernel block of the active system document.
 * @param[in,out] system [SystemParameters&] The run's parameters, for the Hamilton stencil.
 * @param[in] kind [System::KernelKind] Which kernel block to read.
 * @param[in] what [const char*] The block's name, for the error message.
 * @throws std::runtime_error When the active system has no such block.
 * @return [DSL::DslSource] The block's source with the solver scalar catalog applied.
 */
DSL::DslSource documentSource( SystemParameters& system, System::KernelKind kind, const char* what ) {
    const System::SystemDocument& doc = System::activeDocument();
    const System::KernelBlock* block = doc.kernel( kind );
    if ( !block )
        throw std::runtime_error( std::string( "KernelRuntime: active system '" ) + doc.name
                                  + "' has no " + what + " kernel block" );
    return System::dslSourceFromKernelBlock( doc, *block, System::solverScalarCatalog(),
                                             system.hamilton_stencil );
}

}

KernelEmitter::KernelEmitter( KernelRuntime& runtime, const KernelKey& key, const std::string& kstr )
    : runtime_( runtime ), system_( solverSystem( runtime.solver_ ) ),
      lp_( solverLevelParameters( runtime.solver_, key.level ) ), key_( key ), kstr_( kstr ) {
    cfg_.kernel_name = std::string( kernelFamilyName( key.family ) ) + "_" + DSL::hex64( DSL::fnv1a64( kstr ) );
    cfg_.ceiling = runtime.ceiling();
    cfg_.block_size = int( system_.block_size );
    cfg_.target = runtime.target();
}

EmittedKernel KernelEmitter::emit() {
    return identify( emitFamily() );
}

DSL::DslKernel KernelEmitter::emitFamily() {
    switch ( key_.family ) {
        case KernelFamily::Physics:
            return emitPhysics();
        case KernelFamily::SumToInput:
        case KernelFamily::AddToInput:
        case KernelFamily::Error:
            return emitSummation();
        case KernelFamily::FusedRK:
            return emitFused();
        case KernelFamily::LinearFourier:
        case KernelFamily::Nonlinear:
        case KernelFamily::Independent:
            return emitSsfm();
        case KernelFamily::HaloSync:
        case KernelFamily::HaloToSubgrid:
        case KernelFamily::HaloToFull:
            return emitHalo();
        case KernelFamily::ReduceBlocks:
        case KernelFamily::ReduceFinish:
        case KernelFamily::ReduceExtremaBlocks:
        case KernelFamily::ReduceExtremaFinish:
        case KernelFamily::ReduceStatsBlocks:
        case KernelFamily::ReduceStatsFinish:
            return emitReduce();
        case KernelFamily::FftMask:
        case KernelFamily::FftShift:
        case KernelFamily::BandwidthProbe:
        case KernelFamily::Gather:
        case KernelFamily::SpectralExtend:
        case KernelFamily::LevelTransfer:
        case KernelFamily::RngGaussian:
        case KernelFamily::RngUniform:
        case KernelFamily::NoiseConvolve:
        case KernelFamily::NoiseScale:
            return emitUtility();
        case KernelFamily::EnvelopeFill:
            return emitEnvelopeFill();
    }
    return {};
}

void KernelEmitter::setSubgridGeometry( int ch ) {
    cfg_.geometry = { int( lp_.subgrid_N_c ), int( lp_.subgrid_N_r ),
                      int( lp_.halo_size ), ch, int( lp_.subgrid_row_offset ) };
}

void KernelEmitter::setFullGridGeometry() {
    cfg_.geometry = { int( lp_.N_c ), int( lp_.N_r ), 0, 0, int( lp_.N_c ) };
}

void KernelEmitter::setLinearGeometry() {
    cfg_.geometry = { key_.n, 1, 0, 0, key_.n };
}

DSL::EnvGeometry KernelEmitter::envelopeGeometry() const {
    DSL::EnvGeometry eg;
    const auto& grid = solverLevelParameters( runtime_.solver_, 0 );
    eg.L_x = grid.L_x;
    eg.L_y = grid.L_y;
    eg.dx = grid.dx;
    eg.dy = grid.dy;
    eg.N_c = int( grid.N_c );
    eg.N_r = int( grid.N_r );
    eg.periodic_x = grid.periodic_boundary_x;
    eg.periodic_y = grid.periodic_boundary_y;
    eg.level = key_.level;
    eg.halo = cfg_.geometry.halo;
    eg.row_offset = cfg_.geometry.row_offset;
    eg.stage_stride = cfg_.geometry.row_offset * ( cfg_.geometry.N_r + 2 * cfg_.geometry.halo );
    return eg;
}

void KernelEmitter::applyEnvelopes() {
    cfg_.env_slots = System::inlineEnvelopeSpecs( system_, &solverForcedCachedLayers( runtime_.solver_ ) );
    if ( cfg_.env_slots.empty() ) return;
    cfg_.env_geometry = envelopeGeometry();
}

DSL::DslKernel KernelEmitter::emitPhysics() {
    setSubgridGeometry( key_.ch );
    mergeGuardDefines( cfg_.flag_defines, system_.guard_defines );
    applyEnvelopes();
    cfg_.bake_set["w"] = cfg_.ceiling == DSL::PrecisionCeiling::FP64 ? kernelWideLiteral( key_.w ) : kernelLiteral( key_.w );
    cfg_.stage_time = true;
    const DSL::DslSource src = documentSource( system_, System::KernelKind::Compute, "compute" );
    runtime_.bakeScalars( src, cfg_, key_.level );
    return DSL::emitKernel( src, cfg_ );
}

DSL::DslKernel KernelEmitter::emitSsfm() {
    setFullGridGeometry();
    mergeGuardDefines( cfg_.flag_defines, system_.guard_defines );
    switch ( key_.family ) {
        case KernelFamily::LinearFourier: {
            const SpectralGrid grid = spectralGrid( lp_.boundary_x, lp_.boundary_y, lp_.N_c, lp_.N_r );
            cfg_.geometry = { int( grid.cols ), int( grid.rows ), 0, 0, int( grid.cols ) };
            const DSL::DslSource src = documentSource( system_, System::KernelKind::SsfmLinear, "SSFM linear" );
            runtime_.bakeScalars( src, cfg_, key_.level );
            return DSL::emitKernel( src, cfg_ );
        }
        case KernelFamily::Nonlinear: {
            const DSL::DslSource src = documentSource( system_, System::KernelKind::SsfmNonlinear, "SSFM nonlinear" );
            const System::KernelBlock* nonlinear =
                System::activeDocument().kernel( System::KernelKind::SsfmNonlinear );
            if ( nonlinear && nonlinear->auto_body ) cfg_.bake_set["w"] = kernelLiteral( 0.0 );
            applyEnvelopes();
            runtime_.bakeScalars( src, cfg_, key_.level );
            return DSL::emitKernel( src, cfg_ );
        }
        default: {
            const DSL::DslSource src = documentSource( system_, System::KernelKind::SsfmIndependent, "SSFM independent" );
            applyEnvelopes();
            runtime_.bakeScalars( src, cfg_, key_.level );
            return DSL::emitKernel( src, cfg_ );
        }
    }
}

DSL::DslKernel KernelEmitter::emitSummation() {
    setSubgridGeometry( key_.ch );
    mergeGuardDefines( cfg_.flag_defines, system_.guard_defines );
    DSL::SummationOptions opts;
    opts.weights = key_.weights;
    opts.mode = key_.family == KernelFamily::SumToInput ? DSL::SummationMode::SumToInput
               : key_.family == KernelFamily::AddToInput ? DSL::SummationMode::AddToInput
                                                         : DSL::SummationMode::Error;
    opts.complex_dt = key_.complex_dt;
    opts.reset = key_.reset;
    opts.elements_per_thread = DSL::kSummationElementsPerThread;
    opts.buffer_types = { DSL::VectorType::Complex32, DSL::VectorType::Complex64 };
    std::map<std::string, int> hook_guards = system_.guard_defines;
    System::applySummationHook( System::activeDocument(), System::solverScalarCatalog(),
                                hook_guards, key_.hook_target, opts );
    cfg_.elements_per_thread = opts.elements_per_thread;
    const DSL::SummationSpec spec = DSL::emitSummationSource( opts );
    cfg_.bake_set = spec.baked_weights;
    return DSL::emitKernel( spec.source, cfg_ );
}

DSL::DslKernel KernelEmitter::emitFused() {
    const System::SystemDocument& doc = System::activeDocument();
    setSubgridGeometry( 0 );
    mergeGuardDefines( cfg_.flag_defines, system_.guard_defines );

    std::map<std::string, int> hook_guards = system_.guard_defines;

    DSL::FusedOptions fo;
    fo.physics = documentSource( system_, System::KernelKind::Compute, "compute" );
    fo.plan = key_.fused_plan;
    fo.flags = cfg_.flag_defines;
    fo.subgrid_N_c = int( lp_.subgrid_N_c );
    fo.subgrid_N_r = int( lp_.subgrid_N_r );
    fo.halo = int( lp_.halo_size );
    fo.row_offset = int( lp_.subgrid_row_offset );
    fo.stencil_radius = int( system_.stencil_radius );
    fo.tile_c = key_.fused_tile_c;
    fo.tile_r = key_.fused_tile_r;
    fo.complex_dt = key_.complex_dt;
    const auto wall = [&]( const BoundarySpec& b, double spacing ) {
        DSL::FusedWall w;
        w.rule = b.fusedWallRule();
        if ( b.isDirichlet() ) w.value = (double)b.value;
        if ( b.isAbsorber() ) w.value = (double)b.absorber;
        w.slope = b.isNeumann() ? (double)b.value * spacing : 0.0;
        return w;
    };
    fo.wall_x = wall( lp_.boundary_x, (double)lp_.dx );
    fo.wall_y = wall( lp_.boundary_y, (double)lp_.dy );
    fo.wall_edges = key_.fused_wall_edges;
    fo.ceiling = runtime_.ceiling();
    fo.max_shared_bytes = runtime_.dispatcher_.fusedSharedMemoryBudget();
    for ( int mi : doc.stateMatrices() ) {
        const System::MatrixDecl& m = doc.matrices[(std::size_t)mi];
        DSL::FusedComponent comp;
        comp.name = m.name;
        comp.types = m.types;
        System::applySummationHook( doc, System::solverScalarCatalog(), hook_guards,
                                    m.name, comp.hook );
        fo.components.push_back( std::move( comp ) );
    }
    const DSL::FusedSpec fused = DSL::emitFusedSource( fo );
    applyEnvelopes();
    if ( !fused.geometry.fits )
        throw std::runtime_error( "KernelRuntime: fused_rk tile (" + std::to_string( key_.fused_tile_c )
                                  + "x" + std::to_string( key_.fused_tile_r ) + ", " + std::to_string( fused.geometry.shared_bytes )
                                  + " B) exceeds the static shared-memory budget." );
    cfg_.kind = DSL::SkeletonKind::Fused;
    cfg_.fused_tile_c = fused.geometry.tile_c;
    cfg_.fused_tile_r = fused.geometry.tile_r;
    cfg_.fused_blocks_c = fused.geometry.blocks_c;
    cfg_.fused_blocks_r = fused.geometry.blocks_r;
    cfg_.fused_stages = fused.geometry.stages;
    cfg_.stage_time = true;
    runtime_.bakeScalars( fused.source, cfg_, key_.level );
    return DSL::emitKernel( fused.source, cfg_ );
}

void KernelEmitter::bakeBoundary() {
    const bool dbl = ( runtime_.ceiling() == DSL::PrecisionCeiling::FP64 );
    cfg_.flag_defines = { { "PHOENIX_PERIODIC_X", kernelFlagText( lp_.periodic_boundary_x ) },
                          { "PHOENIX_PERIODIC_Y", kernelFlagText( lp_.periodic_boundary_y ) } };

    const auto exact = [&]( double v ) {
        if ( dbl ) return kernelWideLiteral( v );
        std::string t = kernelLiteral( (double)(float)v );
        if ( t.find_first_of( ".en" ) == std::string::npos ) t += ".0";
        return t + "f";
    };
    const auto bakeWall = [&]( const std::string& axis, const BoundarySpec& b, double spacing ) {
        const std::string p = "PHOENIX_WALL_" + axis;
        cfg_.flag_defines[p] = std::to_string( std::max( 0, b.fusedWallRule() ) );
        cfg_.flag_defines[p + "_VALUE"] = exact( b.isDirichlet() ? (double)b.value : 0.0 );
        cfg_.flag_defines[p + "_SLOPE"] = exact( b.isNeumann() ? (double)b.value * spacing : 0.0 );
        if ( b.isAbsorber() ) cfg_.flag_defines["PHOENIX_KEEP_" + axis] = exact( 1.0 - (double)b.absorber );
    };
    bakeWall( "X", lp_.boundary_x, (double)lp_.dx );
    bakeWall( "Y", lp_.boundary_y, (double)lp_.dy );
}

DSL::DslKernel KernelEmitter::emitHalo() {
    if ( key_.family == KernelFamily::HaloSync ) {
        const int halo_num = int( solverHaloMapSize( runtime_.solver_, key_.level ) / kHaloCopyStride );
        cfg_.geometry = { halo_num, 1, 0, 0, halo_num,
                          int( lp_.subgrid_N_c ), int( lp_.subgrid_N_r ),
                          int( lp_.subgrids_columns ), int( lp_.subgrids_rows ),
                          int( lp_.halo_size ) };
        bakeBoundary();
        if ( key_.halo_walls_only ) cfg_.flag_defines["PHOENIX_HALO_WALLS_ONLY"] = "1";
        cfg_.type_aliases = { { "$T", elementTypes( key_.elem ) } };
        return DSL::emitKernel( kDslSource_halo_sync, cfg_.kernel_name, cfg_ );
    }
    const int f = key_.grid.full_cols;
    cfg_.geometry = { f, int( key_.grid.full_rows ), 0, 0, f,
                      int( key_.grid.subgrid_cols ), int( key_.grid.subgrid_rows ),
                      int( key_.grid.subgrids_columns ), int( key_.grid.subgrids_rows ),
                      int( key_.grid.halo ) };
    const char* src = key_.family == KernelFamily::HaloToSubgrid ? kDslSource_halo_to_subgrid
                                                                  : kDslSource_halo_to_full;
    cfg_.type_aliases = { { "$T", elementTypes( key_.elem ) } };
    return DSL::emitKernel( src, cfg_.kernel_name, cfg_ );
}

DSL::DslKernel KernelEmitter::emitReduce() {
    cfg_.kind = DSL::SkeletonKind::Linear;
    cfg_.block_size = int( Reduce::kBlockSize );
    setLinearGeometry();
    switch ( key_.family ) {
        case KernelFamily::ReduceBlocks: {
            if ( key_.elem == KernelElem::Real ) {
                cfg_.flag_defines["PHOENIX_REDUCE_ABS2"] = kernelFlagText( key_.map == KernelReduceMap::Abs2 );
                cfg_.flag_defines["PHOENIX_REDUCE_ABS"]  = kernelFlagText( key_.map == KernelReduceMap::Abs );
            }
            bakeReduceStride( cfg_, key_ );
            const char* src;
            if ( key_.elem == KernelElem::Complex ) {
                if      ( key_.map == KernelReduceMap::Abs2 ) src = kDslSource_reduce_blocks_abs2_complex;
                else if ( key_.map == KernelReduceMap::Abs )  src = kDslSource_reduce_blocks_abs_complex;
                else                                          src = kDslSource_reduce_blocks_sum_complex;
            } else {
                src = kDslSource_reduce_blocks_real;
            }
            return DSL::emitKernel( src, cfg_.kernel_name, cfg_ );
        }
        case KernelFamily::ReduceFinish:
            return DSL::emitKernel( key_.elem == KernelElem::Complex ? kDslSource_reduce_finish_complex : kDslSource_reduce_finish_real,
                                    cfg_.kernel_name, cfg_ );
        case KernelFamily::ReduceExtremaBlocks:
            cfg_.type_aliases = { { "$T", elementTypes( key_.elem ) }, { "$P", accumulatorTypes( key_.elem ) } };
            cfg_.flag_defines["PHOENIX_REDUCE_MAP"] = std::to_string( dslReduceMapId( key_.map ) );
            bakeReduceStride( cfg_, key_ );
            return DSL::emitKernel( kDslSource_reduce_extrema_blocks, cfg_.kernel_name, cfg_ );
        case KernelFamily::ReduceStatsBlocks:
            cfg_.type_aliases = { { "$T", elementTypes( key_.elem ) }, { "$P", accumulatorTypes( key_.elem ) } };
            bakeReduceStride( cfg_, key_ );
            return DSL::emitKernel( kDslSource_reduce_stats_blocks, cfg_.kernel_name, cfg_ );
        case KernelFamily::ReduceStatsFinish:
            cfg_.type_aliases = { { "$P", accumulatorTypes( key_.elem ) } };
            bakeRangeSentinels( cfg_ );
            return DSL::emitKernel( kDslSource_reduce_stats_finish, cfg_.kernel_name, cfg_ );
        default:
            bakeRangeSentinels( cfg_ );
            return DSL::emitKernel( kDslSource_reduce_extrema_finish, cfg_.kernel_name, cfg_ );
    }
}

DSL::DslKernel KernelEmitter::emitUtility() {
    switch ( key_.family ) {
        case KernelFamily::FftMask:
            setFullGridGeometry();
            return DSL::emitKernel( kDslSource_fft_mask, cfg_.kernel_name, cfg_ );
        case KernelFamily::FftShift:
            setFullGridGeometry();
            return DSL::emitKernel( kDslSource_fft_shift, cfg_.kernel_name, cfg_ );
        case KernelFamily::BandwidthProbe:
            setLinearGeometry();
            return DSL::emitKernel( kDslSource_bandwidth_probe, cfg_.kernel_name, cfg_ );
        case KernelFamily::SpectralExtend: {
            const SpectralGrid grid = spectralGrid( lp_.boundary_x, lp_.boundary_y, lp_.N_c, lp_.N_r );
            cfg_.kind = DSL::SkeletonKind::Linear;
            cfg_.block_size = 256;
            setLinearGeometry();
            cfg_.bake_set["ext_c"]  = std::to_string( grid.cols );
            cfg_.bake_set["n_c"]    = std::to_string( grid.n_c );
            cfg_.bake_set["n_r"]    = std::to_string( grid.n_r );
            cfg_.bake_set["mode_x"] = std::to_string( int( grid.x ) );
            cfg_.bake_set["mode_y"] = std::to_string( int( grid.y ) );
            return DSL::emitKernel( kDslSource_spectral_extend, cfg_.kernel_name, cfg_ );
        }
        case KernelFamily::Gather:
            cfg_.kind = DSL::SkeletonKind::Linear;
            cfg_.block_size = 256;
            setLinearGeometry();
            cfg_.type_aliases = { { "$T", elementTypes( key_.elem ) } };
            cfg_.bake_set["out_w"]  = std::to_string( key_.gather_out_w );
            cfg_.bake_set["full_w"] = std::to_string( key_.gather_full_w );
            cfg_.bake_set["x0"]     = std::to_string( key_.gather_x0 );
            cfg_.bake_set["y0"]     = std::to_string( key_.gather_y0 );
            cfg_.bake_set["sx"]     = std::to_string( key_.gather_sx );
            cfg_.bake_set["sy"]     = std::to_string( key_.gather_sy );
            return DSL::emitKernel( kDslSource_gather_region, cfg_.kernel_name, cfg_ );
        case KernelFamily::LevelTransfer:
            cfg_.kind = DSL::SkeletonKind::Linear;
            cfg_.block_size = 256;
            setLinearGeometry();
            cfg_.flag_defines = { { "PHOENIX_TRANSFER_MODE", std::to_string( int( key_.transfer_mode ) ) },
                                  { "PHOENIX_TRANSFER_TAPS", std::to_string( std::max( key_.transfer_taps, 1 ) ) },
                                  { "PHOENIX_TRANSFER_ZEROS", std::to_string( key_.transfer_zeros ) },
                                  { "PHOENIX_TRANSFER_INTERPS", std::to_string( key_.transfer_interps ) },
                                  { "PHOENIX_TRANSFER_COMPONENTS", std::to_string( std::max( key_.components, 1 ) ) },
                                  { "PHOENIX_TRANSFER_ENTRIES", std::to_string( key_.n / std::max( key_.components, 1 ) ) } };
            return DSL::emitKernel( kDslSource_level_transfer, cfg_.kernel_name, cfg_ );
        default: {
            setLinearGeometry();
            if ( key_.family == KernelFamily::NoiseConvolve )
                cfg_.flag_defines = { { "PHOENIX_CONVOLVE_AXIS", std::to_string( key_.axis ) } };
            const char* src = key_.family == KernelFamily::RngGaussian ? kDslSource_rng_gaussian
                            : key_.family == KernelFamily::RngUniform ? kDslSource_rng_uniform
                            : key_.family == KernelFamily::NoiseConvolve ? kDslSource_noise_convolve
                                                                         : kDslSource_noise_scale;
            return DSL::emitKernel( src, cfg_.kernel_name, cfg_ );
        }
    }
}

DSL::DslKernel KernelEmitter::emitEnvelopeFill() {
    const System::SystemDocument& doc = System::activeDocument();
    const System::MatrixDecl* m = doc.matrix( key_.env_fill_slot );
    const Envelope* env = system_.envelopeSlot( key_.env_fill_slot );
    DSL::EnvSlotSpec spec;
    if ( !m || !env
         || !System::envelopeComputeSpec( *env, key_.env_fill_slot, m->types, runtime_.ceiling(), spec ) )
        throw std::runtime_error( "EnvelopeFill: slot '" + key_.env_fill_slot + "' is not expressible" );
    {
        const auto& forced = solverForcedCachedLayers( runtime_.solver_ );
        const auto  it     = forced.find( key_.env_fill_slot );
        if ( it != forced.end() )
            for ( std::size_t g = 0; g < spec.layers.size() && g < it->second.size(); ++g )
                if ( it->second[g] ) spec.layers[g].inline_layer = false;
    }

    setSubgridGeometry( 0 );
    const DSL::EnvGeometry eg = envelopeGeometry();
    cfg_.env_geometry = eg;
    cfg_.env_prelude = DSL::emitEnvelopeFunction( spec, eg, spec.elem, false,
                                                  DSL::EnvLayerFilter::CachedOnly );

    DSL::DslSource src;
    src.inputs.push_back( { DSL::kEnvelopeOriginBinding, { DSL::VectorType::Int32 }, false } );
    src.scalars.push_back( { "t", { DSL::VectorType::Float64, DSL::VectorType::Float32 } } );
    src.outputs.push_back( { "env", m->types, false } );
    const std::string idx = "i + k * stage_stride";
    std::string body = "for (int k = 0; k < " + std::to_string( spec.layers.size() ) + "; ++k)\n";
    body += "    env[" + idx + "] = " + DSL::envelopeCallExpression( key_.env_fill_slot, idx ) + ";\n";
    src.body = std::move( body );
    return DSL::emitKernel( src, cfg_ );
}

EmittedKernel KernelEmitter::identify( DSL::DslKernel meta ) {
    std::string geo = "|geo";
    geo += std::to_string( cfg_.geometry.N_c ); geo += ',';
    geo += std::to_string( cfg_.geometry.N_r ); geo += ',';
    geo += std::to_string( cfg_.geometry.halo ); geo += ',';
    geo += std::to_string( cfg_.geometry.ch ); geo += ',';
    geo += std::to_string( cfg_.geometry.row_offset ); geo += ',';
    geo += std::to_string( cfg_.geometry.subgrid_N_c ); geo += ',';
    geo += std::to_string( cfg_.geometry.subgrid_N_r ); geo += ',';
    geo += std::to_string( cfg_.geometry.subgrids_columns ); geo += ',';
    geo += std::to_string( cfg_.geometry.subgrids_rows ); geo += ',';
    geo += std::to_string( cfg_.geometry.subgrid_halo );
    geo += "|bs" + std::to_string( cfg_.block_size );
    geo += "|sys" + System::activeDocument().name;
    {
        std::string defs;
        for ( const auto& [name, value] : cfg_.flag_defines ) {
            defs += name; defs += '='; defs += value; defs += ';';
        }
        geo += "|fh" + DSL::hex64( DSL::fnv1a64( defs ) );
    }

    if ( !cfg_.env_slots.empty() )
        geo += "|env" + DSL::hex64( DSL::fnv1a64( envSpecSignature( cfg_.env_slots ) ) );

    const std::string family_geo = kstr_ + geo;
    const std::string full_key = family_geo + "|src" + DSL::hex64( DSL::fnv1a64( meta.source ) );
    return EmittedKernel{ std::move( meta ), full_key, family_geo };
}

EmittedKernel KernelRuntime::emitKernel( const Key& key, const std::string& kstr ) {
    return KernelEmitter( *this, key, kstr ).emit();
}

std::string KernelRuntime::emitContextFingerprint( const Key& key ) const {
    const auto& system = solverSystem( solver_ );
    const auto& p = solverLevelParameters( solver_, key.level );
    std::string fp = "defs";
    for ( const auto& [name, value] : system.guard_defines ) {
        fp += name;
        fp += '=';
        fp += std::to_string( value );
        fp += ';';
    }
    fp += "|bs" + std::to_string( system.block_size );
    fp += "|bk";
    fp += kernelFlagText( system.bake_parameters );
    fp += "|pc" + std::to_string( int( ceiling() ) );
    fp += "|tg" + std::to_string( int( target() ) );
    fp += "|sy" + System::activeDocument().name;
    fp += "|geo" + std::to_string( p.N_c ) + ',' + std::to_string( p.N_r ) + ','
                 + std::to_string( p.subgrid_N_c ) + ',' + std::to_string( p.subgrid_N_r ) + ','
                 + std::to_string( p.halo_size ) + ',' + std::to_string( p.subgrid_row_offset );
    fp += "|pb";
    fp += kernelFlagText( p.periodic_boundary_x );
    fp += kernelFlagText( p.periodic_boundary_y );
    fp += "|ab" + std::to_string( (double)p.boundary_x.absorber ) + ',' + std::to_string( (double)p.boundary_y.absorber );
    fp += "|bc" + std::to_string( int( p.boundary_x.kind ) ) + ',' + std::to_string( int( p.boundary_y.kind ) ) + ','
                + kernelLiteral( (double)p.boundary_x.value ) + ',' + kernelLiteral( (double)p.boundary_y.value ) + ','
                + kernelLiteral( (double)p.dx ) + ',' + kernelLiteral( (double)p.dy );
    fp += "|hm" + std::to_string( solverHaloMapSize( solver_, key.level ) );
    fp += "|env" + envSpecSignature( System::inlineEnvelopeSpecs( system, &solverForcedCachedLayers( solver_ ) ) );
    return fp;
}

std::string KernelRuntime::bakedScalarFingerprint( const DSL::DslKernel& meta, int level ) const {
    if ( !solverSystem( solver_ ).bake_parameters ) return {};

    std::string fp;
    for ( const DSL::Binding& b : meta.bindings ) {
        if ( b.baked_value.empty() ) continue;
        ScalarValue v;
        try {
            v = scalarValue( b.name, level );
        } catch ( const std::exception& ) {
            continue;
        }
        fp += b.name;
        fp += '=';
        fp += kernelLiteral( v.re );
        fp += ',';
        fp += kernelLiteral( v.im );
        fp += ';';
    }
    return fp;
}

}
