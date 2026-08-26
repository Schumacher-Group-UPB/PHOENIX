// Backend-neutral Dispatcher implementation: the solverSequence template method
// and the named-parameter verbs.
//
// Compiled by nvcc rather than the host compiler for one reason only: the
// twin/reservoir halo-sync block reaches into MatrixContainer (DeviceMatrix,
// thrust). There is nothing CUDA-specific in the LOGIC — every backend-specific
// step goes through the plan primitives (beginPlanRecord / endPlanRecord /
// replayPlan / teardownPlan / planStream), so a Vulkan dispatcher reuses this
// file as-is.

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <vector>

#include "backend/dispatcher_steps.hpp"
#include "backend/kernel_timing.hpp"
#include "backend/reduce_plan.hpp"

namespace PHOENIX {

// ------------------------------------------------------------------------ //
// ---- Batched kernel timing (see backend/kernel_timing.hpp) ------------- //
// ------------------------------------------------------------------------ //
// Lives here, next to solverSequence, because it drives the same protected plan
// verbs and for the same reason: this is the second consumer of the recording
// protocol, not a backend concern. Nothing below is CUDA-specific.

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
    // Benchmarking no longer forces the graph off. The timestamps are recorded
    // INTO the plan (Dispatcher::recordTimestamp on planStream()), so a captured
    // graph re-timestamps itself on every replay. Bypassing the graph used to
    // cost ~13x and, worse, starved the GPU so the event windows measured idle
    // time rather than kernel time.
    const bool eff_with_graph = with_graph;

    // Install any finished async compiles and (via the dirty flag set there)
    // re-record with them. Runs before the record/replay decision — outside any
    // stream capture — so the arglist purge it performs is safe.
    kernels_->installReadyKernels();

    // Record when: first call, benchmarking bypass (run kernels directly), or
    // runtime parameter changes. Otherwise replay the recorded plan.
    if ( not planRecorded() or not eff_with_graph or solver_.parameters_are_dirty.load() ) {
        if ( planRecorded() and solver_.parameters_are_dirty.load() )
            teardownPlan();

        const Type::uint32 num_subgrids = system.p.subgrids_columns * system.p.subgrids_rows;

        // JIT compile warm-up: run the verb sequence once in prepare mode BEFORE
        // the plan recording so every DSL kernel is
        // compiled and its scalar buffers + argument lists allocated outside
        // the recording (a cudaMalloc / cudaMemcpy inside stream capture is
        // illegal). Prepare mode performs no GPU work. In non-graph mode
        // (adaptive/benchmarking) there is no recording, so the real run below
        // compiles on the fly.
        if ( eff_with_graph ) {
            kernels_->beginPrepare();
            for ( Type::uint32 subgrid = 0; subgrid < num_subgrids; subgrid++ ) {
                current_subgrid_ = subgrid;
                content();
            }
            kernels_->endPrepare();
        }

        if ( eff_with_graph )
            beginPlanRecord();

        // Vulkan query pools must be reset from a command buffer before they are
        // written; doing it here means once per re-record, not once per submit.
        if ( system.benchmarkingActive() )
            resetTimestamps();

        if ( system.use_twin_mode ) {
            synchronizeHalos( planStream(), solver_.matrix.wavefunction_plus.getSubgridDevicePtrs(), solver_.matrix.wavefunction_plus.deviceElemType() );
            synchronizeHalos( planStream(), solver_.matrix.wavefunction_minus.getSubgridDevicePtrs(), solver_.matrix.wavefunction_minus.deviceElemType() );
            if ( system.use_reservoir ) {
                synchronizeHalos( planStream(), solver_.matrix.reservoir_plus.getSubgridDevicePtrs(), solver_.matrix.reservoir_plus.deviceElemType() );
                synchronizeHalos( planStream(), solver_.matrix.reservoir_minus.getSubgridDevicePtrs(), solver_.matrix.reservoir_minus.deviceElemType() );
            }
        } else {
            synchronizeHalos( planStream(), solver_.matrix.wavefunction_plus.getSubgridDevicePtrs(), solver_.matrix.wavefunction_plus.deviceElemType() );
            if ( system.use_reservoir )
                synchronizeHalos( planStream(), solver_.matrix.reservoir_plus.getSubgridDevicePtrs(), solver_.matrix.reservoir_plus.deviceElemType() );
        }

        for ( Type::uint32 subgrid = 0; subgrid < num_subgrids; subgrid++ ) {
            current_subgrid_ = subgrid;
            content();
        }

        if ( eff_with_graph )
            endPlanRecord();
    } else {
        replayPlan();
    }
}

// ------------------------------------------------------------------------ //
// ---- Named-parameter verbs --------------------------------------------- //
// ------------------------------------------------------------------------ //
// Backend-neutral (DeviceArguments is Buffer-based); the param Buffers are
// created through the backend's getBuffer (PersistentDevice). Created lazily on
// first use (e.g. Solver::updateKernelTime) — never inside a recorded CUDA-graph
// capture (cudaMalloc is illegal there).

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

} // namespace PHOENIX
