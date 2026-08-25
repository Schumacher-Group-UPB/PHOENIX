// Backend-neutral Dispatcher implementation: the solverSequence template method
// and the named-parameter verbs.
//
// Compiled by nvcc rather than the host compiler for one reason only: the
// twin/reservoir halo-sync block reaches into MatrixContainer (DeviceMatrix,
// thrust). There is nothing CUDA-specific in the LOGIC — every backend-specific
// step goes through the plan primitives (beginPlanRecord / endPlanRecord /
// replayPlan / teardownPlan / planStream), so a Vulkan dispatcher reuses this
// file as-is.

#include <stdexcept>

#include "backend/dispatcher_steps.hpp"
#include "backend/reduce_plan.hpp"

namespace PHOENIX {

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
