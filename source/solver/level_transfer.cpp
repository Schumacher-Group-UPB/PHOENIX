/**
 * @file level_transfer.cpp
 * @brief Device tables and launches of the refinement-zone transfers.
 */

#include "solver/level_transfer.hpp"

#include <string>

#include "backend/dispatcher_steps.hpp"
#include "solver/solver.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Weights of a transfer converted to the run's real precision and uploaded.
 * @param[in,out] solver [Solver&] Solver whose dispatcher allocates the buffer and whose precision selects the element type.
 * @param[out] buffer [TaggedDeviceBuffer&] Receives the weights.
 * @param[in] weights [const std::vector<double>&] Weights in double precision.
 * @param[in] name [const std::string&] Buffer name.
 */
void uploadWeights( Solver& solver, TaggedDeviceBuffer& buffer, const std::vector<double>& weights, const std::string& name ) {
    const bool wide = solver.system.precision == DSL::PrecisionCeiling::FP64;
    buffer.construct( solver.dispatcher(), wide ? DSL::VectorType::Float64 : DSL::VectorType::Float32, weights.size(), name,
                      BufferPersistence::PersistentDevice );
    if ( wide ) {
        buffer.fromHost( weights.data(), weights.size() * sizeof( double ) );
    } else {
        std::vector<float> narrow( weights.begin(), weights.end() );
        buffer.fromHost( narrow.data(), narrow.size() * sizeof( float ) );
    }
}

}

LevelTransfer::LevelTransfer( Solver& solver, std::shared_ptr<const Zones::PatchHierarchy> hierarchy )
    : solver_( solver ), hierarchy_( std::move( hierarchy ) ) {
    const Zones::PatchHierarchy& h = *hierarchy_;
    restriction_taps_ = int( h.restrictionOffsets().size() ) * int( h.restrictionOffsets().size() );

    std::vector<double> interpolation;
    for ( const auto& set : h.interpolationWeights() ) interpolation.insert( interpolation.end(), set.begin(), set.end() );
    uploadWeights( solver_, interpolation_weights_, interpolation, "transfer_interp_weights" );
    uploadWeights( solver_, restriction_weights_, h.restrictionWeights(), "transfer_restrict_weights" );

    levels_.resize( h.levels().size() - 1 );
    for ( std::size_t l = 1; l < h.levels().size(); ++l ) {
        const Zones::LevelAtlas& lev = h.levels()[l];
        const std::string tag = "transfer_l" + std::to_string( l ) + "_";
        LevelTables& t = levels_[l - 1];
        upload( t.zero, lev.zero_dst, {}, {}, tag + "zero" );
        upload( t.copy, lev.copy_dst, lev.copy_src, {}, tag + "copy" );
        upload( t.interpolate, lev.interp_dst, lev.interp_src, lev.interp_type, tag + "interp" );
        upload( t.restriction, lev.restrict_dst, lev.restrict_src, {}, tag + "restrict" );
    }
}

void LevelTransfer::upload( Table& table, const std::vector<int32_t>& dst, const std::vector<int32_t>& src,
                            const std::vector<uint8_t>& type, const std::string& name ) {
    table.count = dst.size();
    if ( dst.empty() ) return;
    Dispatcher& dispatcher = solver_.dispatcher();
    const auto put = [&]( TaggedDeviceBuffer& buffer, const std::vector<int32_t>& values, const std::string& suffix ) {
        buffer.construct( dispatcher, DSL::VectorType::Int32, values.size(), name + suffix, BufferPersistence::PersistentDevice );
        buffer.fromHost( values.data(), values.size() * sizeof( int32_t ) );
    };
    put( table.dst, dst, "_dst" );
    if ( !src.empty() ) put( table.src, src, "_src" );
    if ( !type.empty() ) put( table.type, std::vector<int32_t>( type.begin(), type.end() ), "_type" );
}

void LevelTransfer::launch( TransferMode mode, int taps, Table& table, TaggedDeviceBuffer& weights, DeviceMatrix<Type::complex>& src,
                            int src_level, DeviceMatrix<Type::complex>& dst, int dst_level, const char* label ) {
    if ( table.count == 0 ) return;

    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::LevelTransfer;
    key.n = int( table.count );
    key.transfer_mode = mode;
    key.transfer_taps = taps;

    const size_t src_cells = solver_.levelParameters( src_level ).subgrid_N2_with_halo;
    const size_t dst_cells = solver_.levelParameters( dst_level ).subgrid_N2_with_halo;
    const size_t index_bytes = DSL::vectorTypeSize( DSL::VectorType::Int32 );
    const auto index = [&]( TaggedDeviceBuffer& buffer, size_t count ) {
        return DSL::SlangBuffer{ buffer.devicePtr(), count, index_bytes };
    };

    KernelRuntime::MatrixBindings m;
    m.emplace( "dst", dst.binding( dst.getDevicePtr( 0 ), dst_cells ) );
    m.emplace( "src", src.binding( src.getDevicePtr( 0 ), mode == TransferMode::Interpolate || mode == TransferMode::Restrict ? src_cells : dst_cells ) );
    m.emplace( "dst_idx", index( table.dst, table.count ) );
    m.emplace( "src_idx", index( table.src.count() > 0 ? table.src : table.dst, std::max<size_t>( table.src.count(), table.count ) ) );
    m.emplace( "type_idx", index( table.type.count() > 0 ? table.type : table.dst, table.count ) );
    m.emplace( "weights", DSL::SlangBuffer{ weights.devicePtr(), weights.count(), weights.elemSize() } );

    solver_.dispatcher().launchInPlan( key, m, 0, defaultLaunchShape( Type::uint32( 256 ), Type::uint32( table.count ) ), label );
}

void LevelTransfer::fill( int level ) {
    LevelTables& t = levels_.at( std::size_t( level ) - 1 );
    for ( const MatrixContainer::StateComponent& c : solver_.levelMatrix( level ).components() ) {
        const MatrixContainer::StateComponent* parent = solver_.levelMatrix( level - 1 ).component( c.name );
        if ( !parent ) continue;
        launch( TransferMode::Zero, 0, t.zero, interpolation_weights_, *c.current, level, *c.current, level, "Level zero" );
        launch( TransferMode::Interpolate, 16, t.interpolate, interpolation_weights_, *parent->current, level - 1, *c.current, level,
                "Level interpolate" );
        launch( TransferMode::Copy, 0, t.copy, interpolation_weights_, *c.current, level, *c.current, level, "Level copy" );
    }
}

void LevelTransfer::restrictToParent( int level ) {
    LevelTables& t = levels_.at( std::size_t( level ) - 1 );
    for ( const MatrixContainer::StateComponent& c : solver_.levelMatrix( level ).components() ) {
        const MatrixContainer::StateComponent* parent = solver_.levelMatrix( level - 1 ).component( c.name );
        if ( !parent ) continue;
        launch( TransferMode::Restrict, restriction_taps_, t.restriction, restriction_weights_, *c.current, level, *parent->current, level - 1,
                "Level restrict" );
    }
}

void LevelTransfer::initializeFromParent() {
    Dispatcher& dispatcher = solver_.dispatcher();
    for ( int level = 1; level < int( hierarchy_->levels().size() ); ++level ) {
        const Zones::InterpolationTable core = hierarchy_->coreInterpolation( level );
        Table table;
        upload( table, core.dst, core.src, core.type, "transfer_l" + std::to_string( level ) + "_core" );
        for ( const MatrixContainer::StateComponent& c : solver_.levelMatrix( level ).components() ) {
            const MatrixContainer::StateComponent* parent = solver_.levelMatrix( level - 1 ).component( c.name );
            if ( !parent ) continue;
            launch( TransferMode::Interpolate, 16, table, interpolation_weights_, *parent->current, level - 1, *c.current, level,
                    "Level core init" );
        }
        dispatcher.synchronizeDevice();
    }
    for ( int level = 1; level < int( hierarchy_->levels().size() ); ++level ) fill( level );
    dispatcher.synchronizeDevice();
}

}
