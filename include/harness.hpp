#pragma once

// Standard simulation harness: the regular HEADLESS run (solver setup, worker
// thread, benchmark auto-export, final summaries). The interactive counterpart
// is PHOENIX::GuiMode::run (include/gui_mode.hpp). main() only parses the
// command line and dispatches between these and the benchmark harnesses.
//
// The implementation lives in source/harness.cu (nvcc) because it drives Solver
// (solver.hpp is not host-compiler-safe).

namespace PHOENIX {
class SystemParameters;

namespace Harness {

// Runs the simulation to completion and performs the end-of-run
// exports/summaries. Returns a process exit code.
int runSimulation( SystemParameters& system );

} // namespace Harness
} // namespace PHOENIX
