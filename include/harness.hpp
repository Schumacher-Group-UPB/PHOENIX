#pragma once

// Standard simulation harness: the regular headless/GUI run loop (solver setup,
// main loop, benchmark auto-export, final summaries). main() only parses the
// command line and dispatches between this and the benchmark harness.
//
// The implementation lives in source/harness.cu (nvcc) because it drives Solver
// (solver.hpp is not host-compiler-safe).

namespace PHOENIX {
class SystemParameters;

namespace Harness {

// Runs the simulation to completion (or until the GUI is closed) and performs
// the end-of-run exports/summaries. Returns a process exit code.
int runSimulation( SystemParameters& system );

} // namespace Harness
} // namespace PHOENIX
