/**
 * @file level_transfer.cpp
 * @brief Device tables and launches of the refinement-zone transfers.
 */

#include "solver/level_transfer.hpp"

#include <algorithm>
#include <string>
#include <utility>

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


/**
 * @brief The buffer of a state component that holds the newest state of its level at this point of the plan being recorded.
 * @param[in,out] solver [Solver&] Solver whose dispatcher tracks the ping-pong of the fused steps.
 * @param[in] component [const MatrixContainer::StateComponent&] State component of the level.
 * @param[in] level [int] Refinement level of @p component.
 * @return [DeviceMatrix<Type::complex>&] The step buffer after a fused step that wrote it, otherwise the current state.
 */
DeviceMatrix<Type::complex>& newest( Solver& solver, const MatrixContainer::StateComponent& component, int level ) {
    return solver.dispatcher().newestStateInBuffer( level ) ? *component.buffer : *component.current;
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
        uploadFill( t.fill, lev.zero_dst, lev.interp_dst, lev.interp_src, lev.interp_type, lev.copy_dst, lev.copy_src, tag + "fill" );
        upload( t.restriction, lev.restrict_dst, lev.restrict_src, {}, tag + "restrict" );
    }
}

void LevelTransfer::uploadFill( Table& table, const std::vector<int32_t>& zero_dst, const std::vector<int32_t>& interp_dst,
                                const std::vector<int32_t>& interp_src, const std::vector<uint8_t>& interp_type, const std::vector<int32_t>& copy_dst,
                                const std::vector<int32_t>& copy_src, const std::string& name ) {
    std::vector<int32_t> dst( zero_dst );
    dst.insert( dst.end(), interp_dst.begin(), interp_dst.end() );
    dst.insert( dst.end(), copy_dst.begin(), copy_dst.end() );
    std::vector<int32_t> src( interp_src );
    src.insert( src.end(), copy_src.begin(), copy_src.end() );
    upload( table, dst, src, interp_type, name );
    table.zeros = zero_dst.size();
    table.interps = interp_dst.size();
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

void LevelTransfer::launch( TransferMode mode, Table& table, TaggedDeviceBuffer& weights, const std::vector<ComponentPair>& components,
                            int src_level, int dst_level, const char* label, std::size_t src_cells ) {
    if ( table.count == 0 || components.empty() ) return;

    if ( src_cells == 0 ) src_cells = solver_.levelParameters( src_level ).subgrid_N2_with_halo;
    const size_t dst_cells = solver_.levelParameters( dst_level ).subgrid_N2_with_halo;
    const size_t index_bytes = DSL::vectorTypeSize( DSL::VectorType::Int32 );
    const auto index = [&]( TaggedDeviceBuffer& buffer, size_t count ) {
        return DSL::SlangBuffer{ buffer.devicePtr(), count, index_bytes };
    };

    for ( size_t first = 0; first < components.size(); first += kMaxTransferComponents ) {
        const size_t chunk = std::min( kMaxTransferComponents, components.size() - first );

        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::LevelTransfer;
        key.n = int( table.count * chunk );
        key.transfer_mode = mode;
        key.transfer_taps = mode == TransferMode::Fill ? kInterpolationTaps : mode == TransferMode::Restrict ? restriction_taps_ : 1;
        key.transfer_zeros = int( table.zeros );
        key.transfer_interps = int( table.interps );
        key.components = int( chunk );

        KernelRuntime::MatrixBindings m;
        for ( size_t k = 0; k < kMaxTransferComponents; ++k ) {
            const ComponentPair& pair = components[first + std::min( k, chunk - 1 )];
            m.emplace( "src" + std::to_string( k ), pair.src->binding( pair.src->getDevicePtr( 0 ), src_cells ) );
            m.emplace( "dst" + std::to_string( k ), pair.dst->binding( pair.dst->getDevicePtr( 0 ), dst_cells ) );
        }
        m.emplace( "dst_idx", index( table.dst, table.count ) );
        m.emplace( "src_idx", index( table.src.count() > 0 ? table.src : table.dst, std::max<size_t>( table.src.count(), table.count ) ) );
        m.emplace( "type_idx", index( table.type.count() > 0 ? table.type : table.dst, table.count ) );
        m.emplace( "weights", DSL::SlangBuffer{ weights.devicePtr(), weights.count(), weights.elemSize() } );

        solver_.dispatcher().launchInPlan( key, m, 0, defaultLaunchShape( Type::uint32( 256 ), Type::uint32( key.n ) ), label );
    }
}

void LevelTransfer::fill( int level, const std::set<std::string>& skip_components ) {
    std::vector<ComponentPair> components;
    for ( const MatrixContainer::StateComponent& c : solver_.levelMatrix( level ).components() ) {
        const MatrixContainer::StateComponent* parent = solver_.levelMatrix( level - 1 ).component( c.name );
        if ( parent && !skip_components.count( c.name ) ) components.push_back( { &newest( solver_, *parent, level - 1 ), &newest( solver_, c, level ) } );
    }
    launch( TransferMode::Fill, levels_.at( std::size_t( level ) - 1 ).fill, interpolation_weights_, components, level - 1, level, "Level fill" );
}

void LevelTransfer::restrictToParent( int level ) {
    std::vector<ComponentPair> components;
    for ( const MatrixContainer::StateComponent& c : solver_.levelMatrix( level ).components() ) {
        const MatrixContainer::StateComponent* parent = solver_.levelMatrix( level - 1 ).component( c.name );
        if ( parent ) components.push_back( { &newest( solver_, c, level ), &newest( solver_, *parent, level - 1 ) } );
    }
    launch( TransferMode::Restrict, levels_.at( std::size_t( level ) - 1 ).restriction, restriction_weights_, components, level, level - 1,
            "Level restrict" );
}

void LevelTransfer::initializeFromParent( const std::set<std::string>& skip_components ) {
    Dispatcher& dispatcher = solver_.dispatcher();
    for ( int level = 1; level < int( hierarchy_->levels().size() ); ++level ) {
        std::vector<ComponentPair> components;
        for ( const MatrixContainer::StateComponent& c : solver_.levelMatrix( level ).components() ) {
            const MatrixContainer::StateComponent* parent = solver_.levelMatrix( level - 1 ).component( c.name );
            if ( parent && !skip_components.count( c.name ) ) components.push_back( { &*parent->current, &*c.current } );
        }
        if ( components.empty() ) continue;
        const Zones::InterpolationTable core = hierarchy_->coreInterpolation( level );
        Table table;
        uploadFill( table, {}, core.dst, core.src, core.type, {}, {}, "transfer_l" + std::to_string( level ) + "_core" );
        launch( TransferMode::Fill, table, interpolation_weights_, components, level - 1, level, "Level core init" );
        dispatcher.synchronizeDevice();
    }
    for ( int level = 1; level < int( hierarchy_->levels().size() ); ++level ) fill( level, skip_components );
    dispatcher.synchronizeDevice();
}

void LevelTransfer::carryOver( const Zones::PatchHierarchy* previous, const std::vector<std::unique_ptr<MatrixContainer>>& previous_levels ) {
    Dispatcher& dispatcher = solver_.dispatcher();
    for ( int level = 1; level < int( hierarchy_->levels().size() ); ++level ) {
        const bool had_level = previous && level < int( previous->levels().size() );
        const Zones::CoreTransfer split = hierarchy_->coreTransfer( level, previous );
        const std::string tag = "transfer_l" + std::to_string( level ) + "_carry";

        std::vector<ComponentPair> interpolated, copied;
        for ( const MatrixContainer::StateComponent& c : solver_.levelMatrix( level ).components() ) {
            const MatrixContainer::StateComponent* parent = solver_.levelMatrix( level - 1 ).component( c.name );
            if ( parent ) interpolated.push_back( { &*parent->current, &*c.current } );
            const MatrixContainer::StateComponent* before = had_level ? previous_levels.at( std::size_t( level ) - 1 )->component( c.name ) : nullptr;
            if ( before ) copied.push_back( { &*before->current, &*c.current } );
        }

        Table fresh, kept;
        uploadFill( fresh, {}, split.interpolate.dst, split.interpolate.src, split.interpolate.type, {}, {}, tag + "_new" );
        upload( kept, split.copy_dst, split.copy_src, {}, tag + "_kept" );
        launch( TransferMode::Fill, fresh, interpolation_weights_, interpolated, level - 1, level, "Zone change interpolate" );
        launch( TransferMode::Copy, kept, interpolation_weights_, copied, level, level, "Zone change copy",
                had_level ? std::size_t( previous->levels()[std::size_t( level )].allocatedCells() ) : 0 );
        dispatcher.synchronizeDevice();
    }
    fillLevels();
    for ( int level = int( hierarchy_->levels().size() ) - 1; level >= 1; --level ) restrictToParent( level );
    dispatcher.synchronizeDevice();
}

void LevelTransfer::fillLevels() {
    for ( int level = 1; level < int( hierarchy_->levels().size() ); ++level ) fill( level );
    solver_.dispatcher().synchronizeDevice();
}

void LevelTransfer::ensureCorrectionTables() {
    if ( !corrections_.empty() ) return;
    corrections_.resize( levels_.size() );
    for ( int level = 1; level < int( hierarchy_->levels().size() ); ++level ) {
        const Zones::LevelAtlas& lev = hierarchy_->levels()[std::size_t( level )];
        Zones::InterpolationTable cells = hierarchy_->coreInterpolation( level );
        cells.dst.insert( cells.dst.end(), lev.interp_dst.begin(), lev.interp_dst.end() );
        cells.src.insert( cells.src.end(), lev.interp_src.begin(), lev.interp_src.end() );
        cells.type.insert( cells.type.end(), lev.interp_type.begin(), lev.interp_type.end() );
        const std::string tag = "transfer_l" + std::to_string( level ) + "_correct";
        CorrectionTables& t = corrections_[std::size_t( level ) - 1];
        uploadFill( t.cells, {}, cells.dst, cells.src, cells.type, {}, {}, tag );
        uploadFill( t.copies, {}, {}, {}, {}, lev.copy_dst, lev.copy_src, tag + "_copies" );
        if ( level == 1 ) {
            std::sort( cells.src.begin(), cells.src.end() );
            cells.src.erase( std::unique( cells.src.begin(), cells.src.end() ), cells.src.end() );
            upload( base_cells_, cells.src, {}, {}, "transfer_base_cells" );
        }
    }
}

void LevelTransfer::snapshotBase( const std::vector<std::string>& components ) {
    const MatrixContainer& base = solver_.levelMatrix( 0 );
    const size_t cells = solver_.levelParameters( 0 ).subgrid_N2_with_halo;
    KernelRuntime::Key copy;
    copy.family = KernelRuntime::Family::BandwidthProbe;
    copy.elem = KernelRuntime::Elem::Complex;
    copy.n = int( cells );
    for ( const std::string& name : components ) {
        const MatrixContainer::StateComponent* c = base.component( name );
        if ( !c ) continue;
        KernelRuntime::MatrixBindings m;
        m.emplace( "in", c->current->binding( c->current->getDevicePtr( 0 ), cells ) );
        m.emplace( "out", c->buffer->binding( c->buffer->getDevicePtr( 0 ), cells ) );
        solver_.dispatcher().launchInPlan( copy, m, 0, defaultLaunchShape( solver_.system.block_size, Type::uint32( cells ) ), "FFT snapshot" );
    }
    solver_.dispatcher().synchronizeDevice();
}

void LevelTransfer::propagateBaseChange( const std::vector<std::string>& components ) {
    ensureCorrectionTables();
    const auto pairs = [&]( int src_level, bool src_buffer, int dst_level, bool dst_buffer ) {
        std::vector<ComponentPair> out;
        for ( const std::string& name : components ) {
            const MatrixContainer::StateComponent* s = solver_.levelMatrix( src_level ).component( name );
            const MatrixContainer::StateComponent* d = solver_.levelMatrix( dst_level ).component( name );
            if ( s && d ) out.push_back( { src_buffer ? s->buffer : s->current, dst_buffer ? d->buffer : d->current } );
        }
        return out;
    };

    launch( TransferMode::Diff, base_cells_, interpolation_weights_, pairs( 0, false, 0, true ), 0, 0, "FFT base change" );
    for ( int level = 1; level < int( hierarchy_->levels().size() ); ++level ) {
        CorrectionTables& t = corrections_[std::size_t( level ) - 1];
        launch( TransferMode::Fill, t.cells, interpolation_weights_, pairs( level - 1, true, level, true ), level - 1, level, "FFT level change" );
        launch( TransferMode::Add, t.cells, interpolation_weights_, pairs( level, true, level, false ), level, level, "FFT level add" );
        launch( TransferMode::Fill, t.copies, interpolation_weights_, pairs( level, false, level, false ), level, level, "FFT level copies" );
    }
    solver_.dispatcher().synchronizeDevice();
}

}
