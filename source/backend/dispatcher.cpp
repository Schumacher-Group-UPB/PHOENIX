// Backend-neutral Dispatcher implementation: the solverSequence template method
// and the named-parameter verbs. Host-compiled; every backend-specific step goes
// through the plan primitives, so a Vulkan dispatcher reuses this file as-is.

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

// Lives here, next to solverSequence, because it drives the same protected plan
// verbs and for the same reason: this is the second consumer of the recording
// protocol, not a backend concern.

KernelTiming::Sample Dispatcher::timeBatched( const std::function<void( StreamHandle )>& record,
                                              const KernelTiming::Options& options ) {
    KernelTiming::Sample sample;
    const int batch = std::max( 1, options.batch );
    const int reps = std::max( 1, options.reps );
    const int warmup = std::max( 0, options.warmup );

    // 0. Drop any plan already recorded. beginPlanRecord() below allocates the
    //    recording's resources unconditionally — on CUDA a fresh stream, graph
    //    and graph-exec — so entering it with the SOLVER's plan still live would
    //    overwrite those handles and leak the originals. A caller that has
    //    stepped the solver before measuring (the isolated kernel benchmark
    //    takes one step to learn its launch list) hits exactly that.
    //
    //    Safe when nothing is recorded: teardownPlan() null-checks everything it
    //    releases. This makes the entry condition match the exit one.
    teardownPlan();

    // 1. Prepare OUTSIDE any recording. launch() compiles the kernel, fills its
    //    scalar buffers and builds its argument list here; every one of those
    //    does a device allocation or an H2D copy, which is illegal inside a CUDA
    //    stream capture. Exactly the same reason solverSequence prepares before
    //    it records.
    kernels_->beginPrepare();
    record( nullptr );
    kernels_->endPrepare();

    // 2. Warm up. Not just cache priming: the first launch of a variant pays its
    //    module load (CUDA) or pipeline + descriptor-set creation (Vulkan), and
    //    the clocks need a moment to reach their boost state. Timing that would
    //    rank a kernel by its compile cost rather than its speed.
    for ( int i = 0; i < warmup; ++i )
        record( nullptr );
    synchronizeDevice();

    // 3. Record ONE plan holding `batch` copies. This is what turns the
    //    per-launch submit cost into a per-BATCH cost.
    //
    //    Quiet: this recording is an implementation detail of a measurement, not
    //    the solver's plan, and a sweep makes hundreds of them. Scoped through a
    //    guard so a throwing `record` cannot leave the solver's own later
    //    recording silent.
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

    // 4. Replay it, timing each replay on the host. The synchronize is INSIDE
    //    the timed region because a CUDA graph launch is asynchronous: without
    //    it this would time the launch call rather than the work. Its cost is
    //    one sync per `batch` launches, which is the point of the batch.
    std::vector<double> per_launch_us;
    per_launch_us.reserve( reps );
    for ( int i = 0; i < reps; ++i ) {
        const auto t0 = std::chrono::steady_clock::now();
        replayPlan();
        synchronizeDevice();
        const auto t1 = std::chrono::steady_clock::now();
        per_launch_us.push_back( std::chrono::duration<double, std::micro>( t1 - t0 ).count() / double( batch ) );
    }

    // 5. Drop the batch. The caller gets a dispatcher with no recorded plan,
    //    which the next solverSequence will simply record afresh.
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
    // The timestamps are recorded INTO the plan (Dispatcher::recordTimestamp on
    // planStream()), so a captured graph re-timestamps itself on every replay.
    const bool eff_with_graph = with_graph;

    // Install any finished async compiles and (via the dirty flag set there)
    // re-record with them. Runs before the record/replay decision — outside any
    // stream capture — so the arglist purge it performs is safe.
    kernels_->installReadyKernels();

    if ( not planRecorded() or not eff_with_graph or solver_.parameters_are_dirty.load() ) {
        kernels_->clearPlanKernels();
        if ( planRecorded() and solver_.parameters_are_dirty.load() )
            teardownPlan();

        const Type::uint32 num_subgrids = system.p.subgrids_columns * system.p.subgrids_rows;

        // One content() per subgrid, repeated for each batched step so the plan
        // folds `plan_batch_steps_` steps into one submission. `batch_index_`
        // selects the matching temporal-amplitude slice for each block.
        auto runContent = [&]() {
            for ( Type::uint32 subgrid = 0; subgrid < num_subgrids; subgrid++ ) {
                current_subgrid_ = subgrid;
                for ( Type::uint32 b = 0; b < plan_batch_steps_; ++b ) {
                    solver_.batch_index_ = int( b );
                    content();
                }
            }
        };

        // JIT compile warm-up: run the verb sequence once in prepare mode BEFORE
        // the plan recording so every DSL kernel is
        // compiled and its scalar buffers + argument lists allocated outside
        // the recording (a cudaMalloc / cudaMemcpy inside stream capture is
        // illegal). Prepare mode performs no GPU work. In non-graph mode
        // (adaptive/benchmarking) there is no recording, so the real run below
        // compiles on the fly.
        if ( eff_with_graph ) {
            // Prefetch sweep: emit + enqueue every first-use variant, then block
            // once so the --jit worker pool compiles them concurrently. Without
            // this the prepare pass below compiles each miss INLINE on this
            // thread, one after another — the cold-start cost was N × (slangc +
            // NVRTC) serial. Results are staged by waitAllCompiles and installed
            // lazily by the prepare pass (no dirty flag, so no extra re-record).
            kernels_->beginPrepare();
            kernels_->beginPrefetch();
            for ( Type::uint32 subgrid = 0; subgrid < num_subgrids; subgrid++ ) {
                current_subgrid_ = subgrid;
                content();
            }
            kernels_->endPrefetch();
            kernels_->endPrepare();
            kernels_->waitAllCompiles();

            // Real prepare pass: every variant is now compiled or failed, so this
            // only allocates scalar buffers and builds arglists outside the capture.
            kernels_->beginPrepare();
            runContent();
            kernels_->endPrepare();
        }

        if ( eff_with_graph )
            beginPlanRecord();

        // Vulkan query pools must be reset from a command buffer before they are
        // written; doing it here means once per re-record, not once per submit.
        if ( system.benchmarkingActive() )
            resetTimestamps();

        // Plan-head halo exchange for every active state component (any number).
        // Fixed-ghost boundaries (reflecting `zero`) also need the RK buffer's
        // halo zeroed: the stages no longer write it, so a stale ring from an
        // earlier step would otherwise be read as the ghost sample.
        //
        // A STATIC halo (single subgrid + `zero` on both axes) is skipped here:
        // it is filled once by Solver::initialize and nothing in a step can write
        // it, so re-exchanging it every plan is pure overhead — it was the single
        // most expensive kernel in the step for those runs. See staticGhostHalos().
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
    // A freshly recorded plan has not been executed by the recording itself, so
    // replay it here to apply THIS step. Without this the recording iterate
    // advances t while applying no step (and a K-block plan would skip K).
    // Non-graph mode already ran its launches immediately in the branch above.
    if ( eff_with_graph ) {
        // A replayed plan skips launch(), so refresh the plan kernels' scalar
        // buffers first: a per-step change (dt clamp) must reach the GPU.
        kernels_->syncPlanKernelScalars();
        replayPlan();
    }
}

// The param Buffers are created lazily on first use (e.g.
// Solver::updateKernelTime) — never inside a recorded CUDA-graph capture
// (cudaMalloc is illegal there).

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
    key.grid = geometry; // the matrix's own layout -> baked into the kernel

    KernelRuntime::MatrixBindings m;
    m.emplace( "full_grid", DSL::SlangBuffer{ full_grid, size_t( geometry.full_cols ) * geometry.full_rows } );
    m.emplace( "subgrids", DSL::SlangBuffer{ subgrid_ptrs,
                                             size_t( geometry.subgrids_columns ) * geometry.subgrids_rows } );
    kernels_->launch( key, m, 0, shape,
                      family == KernelRuntime::Family::HaloToFull ? "halo_to_full" : "full_to_halo", 0, stream );
}

// The whole reduction — plan, both launches and the host readback — is
// backend-neutral, so there is nothing left for a backend to override.

void Dispatcher::ensureReduceScratch( size_t bytes ) {
    if ( reduce_scratch_ && reduce_scratch_bytes_ >= bytes ) return;
    reduce_scratch_ = getBuffer( bytes, BufferPersistence::PersistentDevice, "reduce_scratch" );
    reduce_scratch_bytes_ = bytes;
}

void Dispatcher::runReducePasses( const Reduce::Plan& plan, void* base, Type::uint32 count ) {
    ensureReduceScratch( Reduce::scratchBytes( count ) );
    void* partials = reinterpret_cast<void*>( reduce_scratch_->deviceAddress() );

    // Pass 1: per-block partials. The DSL source depends on the element family
    // (complex vs real) and the map (|.|^2 vs identity), both baked into
    // plan.blocks by Reduce::makePlan.
    KernelRuntime::MatrixBindings mb;
    mb.emplace( "data", DSL::SlangBuffer{ base, count } );
    mb.emplace( "partials", DSL::SlangBuffer{ partials, plan.partial_count } );
    kernels_->launch( plan.blocks, mb, 0, plan.pass1, "reduce", 0, nullptr );

    // Pass 2: single block folds the partials in place (out aliases partials).
    KernelRuntime::MatrixBindings fm;
    fm.emplace( "partials", DSL::SlangBuffer{ partials, plan.partial_count } );
    fm.emplace( "out", DSL::SlangBuffer{ partials, plan.partial_count } );
    kernels_->launch( plan.finish, fm, 0, plan.pass2, "reduce", 0, nullptr );
}

Type::real Dispatcher::reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset,
                                   Type::uint32 cols, Type::uint32 row_stride ) {
    if ( count == 0 ) return Type::real( 0 );
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() + static_cast<std::uint64_t>( offset ) * DSL::vectorTypeSize( elem ) );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Norm, cols, row_stride ), base, count );

    const DSL::VectorType acc = Reduce::realOf( elem ); // |x|^2 partials are always real
    std::vector<std::uint8_t> bytes( DSL::vectorTypeSize( acc ) );
    reduce_scratch_->copyOut( 0, bytes.size(), bytes.data() );
    return Type::real( Reduce::decodeReal( bytes.data(), acc ) );
}

std::pair<Type::real, Type::real> Dispatcher::reduceExtrema( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset,
                                                             Type::uint32 cols, Type::uint32 row_stride, KernelRuntime::ReduceMap map ) {
    if ( count == 0 )
        return { std::numeric_limits<Type::real>::max(), std::numeric_limits<Type::real>::lowest() };
    // min/max of a plain sum is not meaningful; fall back to the magnitude map.
    if ( map == KernelRuntime::ReduceMap::Sum ) map = KernelRuntime::ReduceMap::Abs2;
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() + static_cast<std::uint64_t>( offset ) * DSL::vectorTypeSize( elem ) );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Extrema, cols, row_stride, map ), base, count );

    // MinMax is a flat pair of consecutive reals (partials[0] = lo, [1] = hi).
    const DSL::VectorType acc = Reduce::realOf( elem );
    const size_t sz = DSL::vectorTypeSize( acc );
    std::vector<std::uint8_t> bytes( 2 * sz );
    reduce_scratch_->copyOut( 0, bytes.size(), bytes.data() );
    return { Type::real( Reduce::decodeReal( bytes.data(), acc ) ), Type::real( Reduce::decodeReal( bytes.data() + sz, acc ) ) };
}

Type::real Dispatcher::reduceAbs( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset,
                                  Type::uint32 cols, Type::uint32 row_stride ) {
    if ( count == 0 ) return Type::real( 0 );
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() + static_cast<std::uint64_t>( offset ) * DSL::vectorTypeSize( elem ) );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Abs, cols, row_stride ), base, count );

    const DSL::VectorType acc = Reduce::realOf( elem ); // |x| partials are always real
    std::vector<std::uint8_t> bytes( DSL::vectorTypeSize( acc ) );
    reduce_scratch_->copyOut( 0, bytes.size(), bytes.data() );
    return Type::real( Reduce::decodeReal( bytes.data(), acc ) );
}

Reduce::Stats Dispatcher::reduceStats( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset,
                                       Type::uint32 cols, Type::uint32 row_stride ) {
    Reduce::Stats stats;
    if ( count == 0 ) return stats;
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() + static_cast<std::uint64_t>( offset ) * DSL::vectorTypeSize( elem ) );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Stats, cols, row_stride ), base, count );

    // The 7 pass-2 outputs are consecutive reals in Reduce::kStatsChannelCount
    // order; one readback decodes them all.
    const DSL::VectorType acc = Reduce::realOf( elem );
    const size_t sz = DSL::vectorTypeSize( acc );
    std::vector<std::uint8_t> bytes( Reduce::kStatsChannelCount * sz );
    reduce_scratch_->copyOut( 0, bytes.size(), bytes.data() );
    stats.abs2_min = Reduce::decodeReal( bytes.data() + 0 * sz, acc );
    stats.abs2_max = Reduce::decodeReal( bytes.data() + 1 * sz, acc );
    stats.re_min   = Reduce::decodeReal( bytes.data() + 2 * sz, acc );
    stats.re_max   = Reduce::decodeReal( bytes.data() + 3 * sz, acc );
    stats.im_min   = Reduce::decodeReal( bytes.data() + 4 * sz, acc );
    stats.im_max   = Reduce::decodeReal( bytes.data() + 5 * sz, acc );
    stats.abs_sum  = Reduce::decodeReal( bytes.data() + 6 * sz, acc );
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

    // Re-plan rather than trusting caller-supplied offsets: a batch is only
    // meaningful when every region is valid, and dropping it whole (rather than
    // reading out of bounds) is the safe answer to a bad GUI coordinate.
    const size_t total = packGatherRequests( requests );
    if ( total == 0 ) return;

    ensureGatherStaging( total );
    auto* staging = reinterpret_cast<unsigned char*>( gather_staging_->deviceAddress() );
    for ( const GatherRequest& r : requests )
        gatherRegion( r.src_full, staging + r.dst_offset, r.elem, r.full_w, r.full_h,
                      r.region.w, r.region.h, r.region.x0, r.region.y0, r.region.sx, r.region.sy, nullptr );

    // One readback for the whole batch. The blocking copyOut is ordered after
    // every gather launched above (both share the backend's default context),
    // so it is a single wait, not one per region.
    out_bytes.resize( total );
    gather_staging_->copyOut( 0, total, out_bytes.data() );

    if ( !gather_logged_ ) {
        gather_logged_ = true;
        PHOENIX::print::info( "Sample gather: batched point/cut/window reads on backend '" + solver_.system.backend + "' (one readback per matrix)" );
    }
}

Type::complex Dispatcher::reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset,
                                     Type::uint32 cols, Type::uint32 row_stride ) {
    if ( count == 0 ) return Type::complex( 0, 0 );
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() + static_cast<std::uint64_t>( offset ) * DSL::vectorTypeSize( elem ) );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Sum, cols, row_stride ), base, count );

    const bool is_complex = Reduce::elemFamily( elem ) == KernelRuntime::Elem::Complex;
    const DSL::VectorType acc = Reduce::realOf( elem );
    const size_t sz = DSL::vectorTypeSize( acc );
    std::vector<std::uint8_t> bytes( ( is_complex ? 2 : 1 ) * sz );
    reduce_scratch_->copyOut( 0, bytes.size(), bytes.data() );
    const double re = Reduce::decodeReal( bytes.data(), acc );
    const double im = is_complex ? Reduce::decodeReal( bytes.data() + sz, acc ) : 0.0;
    return Type::complex( Type::real( re ), Type::real( im ) );
}

} // namespace PHOENIX
