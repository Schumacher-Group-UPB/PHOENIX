/**
 * @file solver_finalize.cpp
 * @brief End-of-run tear-down: drain pending I/O, write the final matrices, flush the cache.
 */

#include "solver/solver.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"

void PHOENIX::Solver::finalize() {
    bench_plan_labels_.clear();
    bench_extra_labels_.clear();
    PHOENIX::print::trace( "Solver::finalize begin" );
    if ( dt_before_nonlinear_ )
        PHOENIX::print::info( "Default dt lowered from " + CLIO::to_str( *dt_before_nonlinear_ ) + " to "
                              + CLIO::to_str( system.base_dt ) + " during the run: the nonlinear term reached omega = "
                              + CLIO::to_str( nonlinear_omega_ ) + " (stability_omega)." );
    PHOENIX::print::info( "Outputting asynchronously... " );
    filehandler.waitForCompletion();
    if ( system.finalOutputEnabled() )
        outputMatrices( 0, system.p.N_c, 0, system.p.N_r, 1u, 1u,
                        "", "", &system.finalOutputKeys(), &system.output_plan.final_rule );
    dumpDebugLevels();
    PHOENIX::print::debug( "Plan: " + std::to_string( dispatcher().jit().planLaunchCount() ) + " launches per replay (last recording)." );
    PHOENIX::print::debug( "Batching: " + std::to_string( batch_plan_changes_ ) + " plan re-record(s), "
                           + std::to_string( forced_single_steps_ ) + " forced single step(s) over "
                           + std::to_string( system.iteration ) + " iteration(s)." );
    if ( system.use_adaptive_timestep && is_adaptive_ )
        PHOENIX::print::info( "Adaptive stepping rejected " + std::to_string( adaptive_rejected_steps_ ) + " step(s)." );
    PHOENIX::print::info( "Caching to Files... " );
    cacheToFiles();
    filehandler.waitForCompletion();
    PHOENIX::print::trace( "Solver::finalize complete" );
}
