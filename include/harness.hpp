#pragma once

// Standard simulation harness: the regular HEADLESS run (solver setup, worker
// thread, benchmark auto-export, final summaries). The interactive counterpart
// is PHOENIX::GuiMode::run (include/gui_mode.hpp). main() only parses the
// command line and dispatches between these and the benchmark harnesses.
//
// The implementation lives in source/harness.cpp; it drives Solver
// (solver.hpp is host-compiler safe).

namespace PHOENIX {
class SystemParameters;
struct LoadDirective;

namespace Harness {

// Runs the simulation to completion and performs the end-of-run
// exports/summaries. Returns a process exit code. `load` is the parsed `--load`
// directive (a default-constructed LoadDirective when there is none); it
// restores a .phoenix project after the solver is initialized (D-A2-7/D-A2-9).
int runSimulation( SystemParameters& system, const LoadDirective& load );

} // namespace Harness
} // namespace PHOENIX
