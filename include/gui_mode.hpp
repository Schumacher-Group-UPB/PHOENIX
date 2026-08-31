#pragma once

#include <string>
#include <vector>

#include "system/phoenix_cli.hpp"

// GUI run mode: the interactive run (solver setup, GUI window, frame loop,
// benchmark auto-export, final summaries). main() only parses the command line
// and dispatches between this, the headless harness and the benchmark modes.
//
// The implementation lives in source/gui_mode.cpp; it drives Solver
// through SimulationSession (solver.hpp is host-compiler safe).

namespace PHOENIX {
class SystemParameters;

namespace GuiMode {

// Runs the simulation with the GUI attached, until the run reaches t_max or the
// window is closed, then performs the end-of-run exports/summaries. Returns a
// process exit code. In a build without SFML this forwards to
// Harness::runSimulation so the binary still links and still runs.
// `project` is the parsed `--project` directive (a GUI boot `--project export`
// seeds the Setup's "Export at end"); `boot_tokens` are the original CLI tokens
// used to overlay CLI>project precedence on a later Setup import.
int run( SystemParameters& system, const ProjectDirective& project = {},
         const std::vector<std::string>& boot_tokens = {} );

} // namespace GuiMode
} // namespace PHOENIX
