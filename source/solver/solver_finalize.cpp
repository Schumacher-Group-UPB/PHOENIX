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
    PHOENIX::print::info( "Outputting asynchronously... " );
    filehandler.waitForCompletion();
    if ( system.finalOutputEnabled() )
        outputMatrices( 0, system.p.N_c, 0, system.p.N_r, 1u, 1u,
                        "", "", &system.finalOutputKeys(), &system.output_plan.final_rule );
    if ( system.use_adaptive_timestep && is_adaptive_ )
        PHOENIX::print::info( "Adaptive stepping rejected " + std::to_string( adaptive_rejected_steps_ ) + " step(s)." );
    PHOENIX::print::info( "Caching to Files... " );
    cacheToFiles();
    filehandler.waitForCompletion();
    PHOENIX::print::trace( "Solver::finalize complete" );
}
