#pragma once

// GUI run mode: the interactive run (solver setup, GUI window, frame loop,
// benchmark auto-export, final summaries). main() only parses the command line
// and dispatches between this, the headless harness and the benchmark modes.
//
// The implementation lives in source/gui_mode.cu (nvcc) because it drives Solver
// through SimulationSession (solver.hpp is not host-compiler-safe).

namespace PHOENIX {
class SystemParameters;

namespace GuiMode {

// Runs the simulation with the GUI attached, until the run reaches t_max or the
// window is closed, then performs the end-of-run exports/summaries. Returns a
// process exit code. In a build without SFML this forwards to
// Harness::runSimulation so the binary still links and still runs.
int run( SystemParameters& system );

} // namespace GuiMode
} // namespace PHOENIX
