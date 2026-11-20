/**
 * @file dispatcher.cpp
 * @brief Backend-neutral Dispatcher: the step sequence, parameter verbs and reductions.
 *
 * Every backend-specific step goes through the plan primitives, so a Vulkan dispatcher reuses
 * this file unchanged.
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backend/dispatcher_steps.hpp"
#include "backend/kernel_timing.hpp"
#include "backend/reduce_plan.hpp"
#include "misc/print.hpp"

namespace PHOENIX {

KernelTiming::Sample Dispatcher::timeBatched( const std::function<void( StreamHandle )>& record,
                                              const KernelTiming::Options& options ) {
    KernelTiming::Sample sample;
    const int batch = std::max( 1, options.batch );
    const int reps = std::max( 1, options.reps );
    const int warmup = std::max( 0, options.warmup );

    teardownPlan();

    kernels_->beginPrepare();
    record( nullptr );
    kernels_->endPrepare();

    for ( int i = 0; i < warmup; ++i )
        record( nullptr );
    synchronizeDevice();

    {
        struct QuietGuard {
            bool& flag;
            explicit QuietGuard( bool& f ) : flag( f ) {
                flag = true;
            }
            ~QuietGuard() {
                flag = false;
            }
        } quiet( plan_record_quiet_ );

        beginPlanRecord();
        for ( int i = 0; i < batch; ++i )
            record( planStream() );
        endPlanRecord();
    }

    std::vector<double> per_launch_us;
    per_launch_us.reserve( reps );
    for ( int i = 0; i < reps; ++i ) {
        const auto t0 = std::chrono::steady_clock::now();
        replayPlan();
        synchronizeDevice();
        const auto t1 = std::chrono::steady_clock::now();
        per_launch_us.push_back( std::chrono::duration<double, std::micro>( t1 - t0 ).count() / double( batch ) );
    }

    teardownPlan();

    const auto minmax = std::minmax_element( per_launch_us.begin(), per_launch_us.end() );
    sample.min_us = *minmax.first;
    sample.max_us = *minmax.second;
    sample.median_us = KernelTiming::medianOf( std::move( per_launch_us ) );
    sample.launches = batch * reps;
    return sample;
}

void Dispatcher::solverSequence( bool with_graph, const SequenceContent& content ) {
    auto& system = solver_.system;
    const bool eff_with_graph = with_graph;

    kernels_->installReadyKernels();

    if ( not planRecorded() or not eff_with_graph or solver_.parameters_are_dirty.load() ) {
        kernels_->clearPlanKernels();
        if ( planRecorded() and solver_.parameters_are_dirty.load() )
            teardownPlan();

        const Type::uint32 num_subgrids = system.p.subgrids_columns * system.p.subgrids_rows;

        auto runContent = [&]() {
            for ( Type::uint32 subgrid = 0; subgrid < num_subgrids; subgrid++ ) {
                current_subgrid_ = subgrid;
                for ( Type::uint32 b = 0; b < plan_batch_steps_; ++b ) {
                    solver_.batch_index_ = int( b );
                    content();
                }
            }
        };

        if ( eff_with_graph ) {
            kernels_->beginPrepare();
            kernels_->beginPrefetch();
            for ( Type::uint32 subgrid = 0; subgrid < num_subgrids; subgrid++ ) {
                current_subgrid_ = subgrid;
                content();
            }
            kernels_->endPrefetch();
            kernels_->endPrepare();
            kernels_->waitAllCompiles();

            kernels_->beginPrepare();
            runContent();
            kernels_->endPrepare();
        }

        if ( eff_with_graph )
            beginPlanRecord();

        if ( system.benchmarkingActive() )
            resetTimestamps();

        const bool fixed_ghosts = fixedGhostHalos( system );
        if ( !staticGhostHalos( system ) ) {
            for ( const MatrixContainer::StateComponent& c : solver_.matrix.components() ) {
                synchronizeHalos( planStream(), c.current->getSubgridDevicePtrs(), c.current->deviceElemType() );
                if ( fixed_ghosts )
                    synchronizeHalos( planStream(), c.buffer->getSubgridDevicePtrs(), c.buffer->deviceElemType() );
            }
        }

        runContent();

        if ( eff_with_graph )
            endPlanRecord();
    }
    if ( eff_with_graph ) {
        kernels_->syncPlanKernelScalars();
        replayPlan();
    }
}

DeviceArguments& Dispatcher::parameters() {
    if ( !params_ )
        params_ = std::make_unique<DeviceArguments>(
            [this]( size_t bytes, BufferPersistence flags, const std::string& name ) {
                return getBuffer( bytes, flags, name );
            } );
    return *params_;
}

DeviceArguments::Index Dispatcher::createParameter( const std::string& name, DSL::VectorType type, double value ) {
    return parameters().createParameter( name, type, value );
}

void Dispatcher::setParameter( const std::string& name, double value ) {
    parameters().setParameter( name, value );
}

double Dispatcher::getParameter( const std::string& name ) const {
    if ( !params_ )
        throw std::out_of_range( "Dispatcher::getParameter: no parameters created yet ('" + name + "')" );
    return params_->getParameter( name );
}

void Dispatcher::launchHaloGridTransfer( KernelRuntime::Family family, void* full_grid, void* subgrid_ptrs,
                                             DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream ) {
    const LaunchShape shape =
        defaultLaunchShape( solver_.system.block_size, geometry.full_cols, geometry.full_rows );

    KernelRuntime::Key key;
    key.family = family;
    key.elem = Reduce::elemFamily( elem );
    key.grid = geometry;

    KernelRuntime::MatrixBindings m;
    m.emplace( "full_grid", DSL::SlangBuffer{ full_grid, size_t( geometry.full_cols ) * geometry.full_rows } );
    m.emplace( "subgrids", DSL::SlangBuffer{ subgrid_ptrs,
                                             size_t( geometry.subgrids_columns ) * geometry.subgrids_rows } );
    kernels_->launch( key, m, 0, shape,
                      family == KernelRuntime::Family::HaloToFull ? "halo_to_full" : "full_to_halo", 0, stream );
}

void Dispatcher::ensureReduceScratch( size_t bytes ) {
    if ( reduce_scratch_ && reduce_scratch_bytes_ >= bytes ) return;
    reduce_scratch_ = getBuffer( bytes, BufferPersistence::PersistentDevice, "reduce_scratch" );
    reduce_scratch_bytes_ = bytes;
}

void Dispatcher::runReducePasses( const Reduce::Plan& plan, void* base, Type::uint32 count,
                                  Type::uint32 regions, std::uint64_t region_bytes ) {
    const size_t slice = Reduce::scratchBytes( count );
    ensureReduceScratch( slice * regions );
    const std::uint64_t scratch = reduce_scratch_->deviceAddress();

    for ( Type::uint32 r = 0; r < regions; ++r ) {
        void* region = reinterpret_cast<void*>( reinterpret_cast<std::uint64_t>( base ) + r * region_bytes );
        void* partials = reinterpret_cast<void*>( scratch + r * slice );

        KernelRuntime::MatrixBindings mb;
        mb.emplace( "data", DSL::SlangBuffer{ region, count } );
        mb.emplace( "partials", DSL::SlangBuffer{ partials, plan.partial_count } );
        kernels_->launch( plan.blocks, mb, 0, plan.pass1, "reduce", 0, nullptr );

        KernelRuntime::MatrixBindings fm;
        fm.emplace( "partials", DSL::SlangBuffer{ partials, plan.partial_count } );
        fm.emplace( "out", DSL::SlangBuffer{ partials, plan.partial_count } );
        kernels_->launch( plan.finish, fm, 0, plan.pass2, "reduce", 0, nullptr );
    }
}

std::vector<std::uint8_t> Dispatcher::readReduceRegions( Type::uint32 count, Type::uint32 regions, size_t result_bytes ) {
    std::vector<std::uint8_t> bytes( size_t( regions - 1 ) * Reduce::scratchBytes( count ) + result_bytes );
    reduce_scratch_->copyOut( 0, bytes.size(), bytes.data() );
    return bytes;
}

Type::real Dispatcher::reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset,
                                   Type::uint32 cols, Type::uint32 row_stride, Type::uint32 regions, Type::uint32 region_stride ) {
    if ( count == 0 || regions == 0 ) return Type::real( 0 );
    const size_t elem_size = DSL::vectorTypeSize( elem );
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() + static_cast<std::uint64_t>( offset ) * elem_size );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Norm, cols, row_stride ), base, count,
                     regions, std::uint64_t( region_stride ) * elem_size );

    const DSL::VectorType acc = Reduce::realOf( elem );
    const std::vector<std::uint8_t> bytes = readReduceRegions( count, regions, DSL::vectorTypeSize( acc ) );
    Type::real total = Type::real( 0 );
    for ( Type::uint32 r = 0; r < regions; ++r )
        total += Type::real( Reduce::decodeReal( bytes.data() + r * Reduce::scratchBytes( count ), acc ) );
    return total;
}

std::pair<Type::real, Type::real> Dispatcher::reduceExtrema( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset,
                                                             Type::uint32 cols, Type::uint32 row_stride, KernelRuntime::ReduceMap map,
                                                             Type::uint32 regions, Type::uint32 region_stride ) {
    if ( count == 0 || regions == 0 )
        return { std::numeric_limits<Type::real>::max(), std::numeric_limits<Type::real>::lowest() };
    if ( map == KernelRuntime::ReduceMap::Sum ) map = KernelRuntime::ReduceMap::Abs2;
    const size_t elem_size = DSL::vectorTypeSize( elem );
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() + static_cast<std::uint64_t>( offset ) * elem_size );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Extrema, cols, row_stride, map ), base, count,
                     regions, std::uint64_t( region_stride ) * elem_size );

    const DSL::VectorType acc = Reduce::realOf( elem );
    const size_t sz = DSL::vectorTypeSize( acc );
    const std::vector<std::uint8_t> bytes = readReduceRegions( count, regions, 2 * sz );
    Type::real lo = std::numeric_limits<Type::real>::max();
    Type::real hi = std::numeric_limits<Type::real>::lowest();
    for ( Type::uint32 r = 0; r < regions; ++r ) {
        const std::uint8_t* region = bytes.data() + r * Reduce::scratchBytes( count );
        lo = Math::min( lo, Type::real( Reduce::decodeReal( region, acc ) ) );
        hi = Math::max( hi, Type::real( Reduce::decodeReal( region + sz, acc ) ) );
    }
    return { lo, hi };
}

Type::real Dispatcher::reduceAbs( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset,
                                  Type::uint32 cols, Type::uint32 row_stride, Type::uint32 regions, Type::uint32 region_stride ) {
    if ( count == 0 || regions == 0 ) return Type::real( 0 );
    const size_t elem_size = DSL::vectorTypeSize( elem );
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() + static_cast<std::uint64_t>( offset ) * elem_size );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Abs, cols, row_stride ), base, count,
                     regions, std::uint64_t( region_stride ) * elem_size );

    const DSL::VectorType acc = Reduce::realOf( elem );
    const std::vector<std::uint8_t> bytes = readReduceRegions( count, regions, DSL::vectorTypeSize( acc ) );
    Type::real total = Type::real( 0 );
    for ( Type::uint32 r = 0; r < regions; ++r )
        total += Type::real( Reduce::decodeReal( bytes.data() + r * Reduce::scratchBytes( count ), acc ) );
    return total;
}

Reduce::Stats Dispatcher::reduceStats( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset,
                                       Type::uint32 cols, Type::uint32 row_stride, Type::uint32 regions, Type::uint32 region_stride ) {
    Reduce::Stats stats;
    if ( count == 0 || regions == 0 ) return stats;
    const size_t elem_size = DSL::vectorTypeSize( elem );
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() + static_cast<std::uint64_t>( offset ) * elem_size );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Stats, cols, row_stride ), base, count,
                     regions, std::uint64_t( region_stride ) * elem_size );

    const DSL::VectorType acc = Reduce::realOf( elem );
    const size_t sz = DSL::vectorTypeSize( acc );
    const std::vector<std::uint8_t> bytes = readReduceRegions( count, regions, Reduce::kStatsChannelCount * sz );
    for ( Type::uint32 r = 0; r < regions; ++r ) {
        const std::uint8_t* region = bytes.data() + r * Reduce::scratchBytes( count );
        Reduce::Stats part;
        part.abs2_min = Reduce::decodeReal( region + 0 * sz, acc );
        part.abs2_max = Reduce::decodeReal( region + 1 * sz, acc );
        part.re_min   = Reduce::decodeReal( region + 2 * sz, acc );
        part.re_max   = Reduce::decodeReal( region + 3 * sz, acc );
        part.im_min   = Reduce::decodeReal( region + 4 * sz, acc );
        part.im_max   = Reduce::decodeReal( region + 5 * sz, acc );
        part.abs_sum  = Reduce::decodeReal( region + 6 * sz, acc );
        stats.merge( part );
    }
    return stats;
}

void Dispatcher::gatherRegion( void* src_full, void* dst, DSL::VectorType elem,
                               Type::uint32 full_w, Type::uint32 full_h,
                               Type::uint32 out_w, Type::uint32 out_h,
                               Type::uint32 x0, Type::uint32 y0,
                               Type::uint32 sx, Type::uint32 sy,
                               StreamHandle stream ) {
    if ( out_w == 0 || out_h == 0 || !src_full || !dst ) return;
    const Type::uint32 out_count = out_w * out_h;
    const Type::uint32 block     = Reduce::kBlockSize;
    const LaunchShape shape{ ( out_count + block - 1 ) / block, 1, 1, block, 1, 1 };

    KernelRuntime::Key key;
    key.family       = KernelRuntime::Family::Gather;
    key.elem         = Reduce::elemFamily( elem );
    key.n            = int( out_count );
    key.gather_x0    = int( x0 );
    key.gather_y0    = int( y0 );
    key.gather_sx    = int( sx );
    key.gather_sy    = int( sy );
    key.gather_out_w  = int( out_w );
    key.gather_full_w = int( full_w );

    KernelRuntime::MatrixBindings m;
    m.emplace( "data", DSL::SlangBuffer{ src_full, size_t( full_w ) * size_t( full_h ) } );
    m.emplace( "out", DSL::SlangBuffer{ dst, size_t( out_count ) } );
    kernels_->launch( key, m, 0, shape, "gather", 0, stream );
}

void Dispatcher::ensureGatherStaging( size_t bytes ) {
    if ( gather_staging_ && gather_staging_bytes_ >= bytes ) return;
    gather_staging_ = getBuffer( bytes, BufferPersistence::PersistentDevice, "gather_staging" );
    gather_staging_bytes_ = bytes;
}

void Dispatcher::gatherSamples( std::vector<GatherRequest>& requests, std::vector<std::uint8_t>& out_bytes ) {
    out_bytes.clear();
    if ( requests.empty() ) return;

    const size_t total = packGatherRequests( requests );
    if ( total == 0 ) return;

    ensureGatherStaging( total );
    auto* staging = reinterpret_cast<unsigned char*>( gather_staging_->deviceAddress() );
    for ( const GatherRequest& r : requests )
        gatherRegion( r.src_full, staging + r.dst_offset, r.elem, r.full_w, r.full_h,
                      r.region.w, r.region.h, r.region.x0, r.region.y0, r.region.sx, r.region.sy, nullptr );

    out_bytes.resize( total );
    gather_staging_->copyOut( 0, total, out_bytes.data() );

    if ( !gather_logged_ ) {
        gather_logged_ = true;
        PHOENIX::print::info( "Sample gather: batched point/cut/window reads on backend '" + solver_.system.backend + "' (one readback per matrix)" );
    }
}

Type::complex Dispatcher::reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset,
                                     Type::uint32 cols, Type::uint32 row_stride, Type::uint32 regions, Type::uint32 region_stride ) {
    if ( count == 0 || regions == 0 ) return Type::complex( 0, 0 );
    const size_t elem_size = DSL::vectorTypeSize( elem );
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() + static_cast<std::uint64_t>( offset ) * elem_size );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Sum, cols, row_stride ), base, count,
                     regions, std::uint64_t( region_stride ) * elem_size );

    const bool is_complex = Reduce::elemFamily( elem ) == KernelRuntime::Elem::Complex;
    const DSL::VectorType acc = Reduce::realOf( elem );
    const size_t sz = DSL::vectorTypeSize( acc );
    const std::vector<std::uint8_t> bytes = readReduceRegions( count, regions, ( is_complex ? 2 : 1 ) * sz );
    Type::complex total( 0, 0 );
    for ( Type::uint32 r = 0; r < regions; ++r ) {
        const std::uint8_t* region = bytes.data() + r * Reduce::scratchBytes( count );
        const double re = Reduce::decodeReal( region, acc );
        const double im = is_complex ? Reduce::decodeReal( region + sz, acc ) : 0.0;
        total += Type::complex( Type::real( re ), Type::real( im ) );
    }
    return total;
}

}
