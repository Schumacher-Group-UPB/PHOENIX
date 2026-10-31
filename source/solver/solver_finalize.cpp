#include "solver/solver.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"

void PHOENIX::Solver::finalize() {
    // The timestamp objects live in the Dispatcher's execution plan; the Solver
    // only held the labels.
    bench_plan_labels_.clear();
    bench_extra_labels_.clear();
    PHOENIX::print::trace( "Solver::finalize begin" );
    PHOENIX::print::info( "Outputting asynchronously... " );
    filehandler.waitForCompletion();
    if ( system.finalOutputEnabled() )
        outputMatrices( 0 /*start*/, system.p.N_c /*end*/, 0 /*start*/, system.p.N_r /*end*/, 1u, 1u,
                        "", "", &system.finalOutputKeys(), &system.output_plan.final_rule );
    PHOENIX::print::info( "Caching to Files... " );
    cacheToFiles();
    // The matrix dump above is queued; wait for it so the run's files (and any
    // write failure the caller must see) are final when finalize() returns.
    filehandler.waitForCompletion();
    PHOENIX::print::trace( "Solver::finalize complete" );
}